"""Qwen3.5-0.8B Hybrid TPR Push/Branch/Pop equivalence on Ascend.

This test runs the native materialized P+S1 / P+S2 reference, the current
production SegmentExecutor, and a connected split reference. It checks the
4-layer (3 GDN + 1 Full Attention) and 24-layer (18 GDN + 6 Full Attention)
models, parameter gradients, and the external KV / Conv / Recurrent boundary
VJPs. All three pairwise diagnostics are reported before failing the test.

Run from the verl repository root with the shared MindSpeed-first pytest
bootstrap (one process, CP=1)::

    torchrun --master_addr=127.0.0.1 --master_port=29563 --nproc_per_node=1 \
      -m pytest -s -v tests/models/mcore/tpr/linear/test_qwen35_hybrid_push_branch_pop_npu.py
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import sys

import pytest
import torch
import torch.nn.functional as F

from verl.utils.device import is_torch_npu_available

from ._gdn_npu_test_utils import (
    AllToAllProbe,
    VOCAB_SIZE,
    assert_attention_pattern,
    assert_hybrid_architecture,
    gradient_map_diagnostics,
    make_qwen35_model,
)


if not is_torch_npu_available(check_device=True):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)


@dataclass(frozen=True)
class _HybridPlan:
    segment_plan: object
    loss_terms: dict
    total_loss_weight: float


def _seed_model_parallel(seed: int):
    """Reset both the default generator and Megatron model-parallel RNG tracker."""
    torch.manual_seed(seed)
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(seed)


def _plan(length: int = 64) -> _HybridPlan:
    from verl.workers.engine.megatron.tpr.tree import SegmentPlan, SegmentSpec

    prefix, suffix_a, suffix_b = (
        (torch.arange(length, dtype=torch.long) * step + start) % VOCAB_SIZE
        for step, start in ((17, 23), (19, 101), (23, 307))
    )
    root_terms = [(i, int(prefix[i + 1]), 2.0) for i in range(length - 1)]
    root_terms.extend(((length - 1, int(suffix_a[0]), 1.0), (length - 1, int(suffix_b[0]), 1.0)))
    terms = {
        0: tuple(root_terms),
        1: tuple((i, int(suffix_a[i + 1]), 1.0) for i in range(length - 1)),
        2: tuple((i, int(suffix_b[i + 1]), 1.0) for i in range(length - 1)),
    }
    segments = (
        SegmentSpec(0, None, prefix, 0, 0),
        SegmentSpec(1, 0, suffix_a, length, length),
        SegmentSpec(2, 0, suffix_b, length, length),
    )
    total_weight = float(sum(weight for rows in terms.values() for _, _, weight in rows))
    assert total_weight == float(2 * (2 * length - 1))
    return _HybridPlan(SegmentPlan(segments, root_id=0), terms, total_weight)


def _term_logprobs(logits: torch.Tensor, segment, plan: _HybridPlan) -> torch.Tensor:
    terms = plan.loss_terms[segment.segment_id]
    if not terms:
        return logits.new_empty((0,), dtype=torch.float32)
    offsets = torch.tensor([term[0] for term in terms], device=logits.device)
    targets = torch.tensor([term[1] for term in terms], device=logits.device)
    return -F.cross_entropy(logits[0].index_select(0, offsets).float(), targets, reduction="none")


def _loss_callback(plan: _HybridPlan):
    def callback(segment, logits):
        terms = plan.loss_terms[segment.segment_id]
        offsets = torch.tensor([term[0] for term in terms], device=logits.device)
        targets = torch.tensor([term[1] for term in terms], device=logits.device)
        weights = torch.tensor([term[2] for term in terms], device=logits.device)
        token_losses = F.cross_entropy(
            logits[0].index_select(0, offsets).float(), targets, reduction="none"
        )
        return (token_losses * weights).sum() / plan.total_loss_weight, {}

    return callback


def _parameter_grads(model) -> dict[str, torch.Tensor]:
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, f"missing parameter gradient: {name}"
            assert torch.isfinite(parameter.grad).all().item(), f"non-finite parameter gradient: {name}"
            result[name] = parameter.grad.detach().cpu().clone()
    return result


def _boundary_tensors(gdn, kv):
    result = {}
    for layer, state in gdn.items():
        result[f"gdn.{layer}.conv"] = state.conv_state
        result[f"gdn.{layer}.recurrent"] = state.recurrent_state
    for layer, (key, value) in kv.items():
        result[f"fa.{layer}.key"] = key
        result[f"fa.{layer}.value"] = value
    return result


@contextmanager
def _no_cp_probe(monkeypatch):
    import mindspeed.core.ssm.gated_delta_net as gdn
    import mindspeed.core.context_parallel.dot_product_attention as dpa

    ring_calls = []
    targets = [dpa]
    legacy = sys.modules.get("mindspeed.core.transformer.dot_product_attention")
    if legacy is not None and legacy is not dpa:
        targets.append(legacy)

    with monkeypatch.context() as patch, AllToAllProbe(gdn) as a2a:
        for module in targets:
            original = module.ringattn_context_parallel

            def traced(*args, _original=original, **kwargs):
                ring_calls.append(True)
                return _original(*args, **kwargs)

            patch.setattr(module, "ringattn_context_parallel", traced)
        yield
    assert not a2a.calls and not ring_calls, f"CP1 entered A2A/Ring: {a2a.calls}/{ring_calls}"


def _make_executor(model, plan: _HybridPlan, executor_cls=None):
    from verl.workers.engine.megatron.tpr.executor import SegmentExecutor, prepare_replay_model

    prepared = prepare_replay_model(model)
    cls = SegmentExecutor if executor_cls is None else executor_cls
    counts = {segment_id: len(rows) for segment_id, rows in plan.loss_terms.items()}
    return cls(
        model,
        plan.segment_plan,
        expected_layer_numbers=prepared.layer_numbers,
        prepared_model=prepared,
        segment_loss_fn=_loss_callback(plan),
        segment_loss_term_counts=counts,
    )


def _native_reference(
    model,
    plan: _HybridPlan,
    device,
    *,
    layer_trace=None,
    trace_prefix="native",
):
    model.zero_grad(set_to_none=True)
    prefix_length = plan.segment_plan.get(0).length
    losses = []
    logprobs = {}
    for leaf_id in (1, 2):
        prefix = plan.segment_plan.get(0).token_ids
        suffix = plan.segment_plan.get(leaf_id).token_ids
        tokens = torch.cat((prefix, suffix)).to(device)
        positions = torch.arange(tokens.numel(), device=device).unsqueeze(0)
        trace_scope = (
            layer_trace.capture(f"{trace_prefix}_leaf{leaf_id}")
            if layer_trace is not None else nullcontext()
        )
        with trace_scope:
            logits = model(tokens.unsqueeze(0), positions, attention_mask=None)
        assert logits.shape == (1, tokens.numel(), VOCAB_SIZE)
        loss = F.cross_entropy(
            logits[0, :-1].float(), tokens[1:], reduction="sum"
        ) / plan.total_loss_weight
        losses.append(loss.detach().cpu())
        logprobs[leaf_id] = {
            0: _term_logprobs(logits[:, :prefix_length], plan.segment_plan.get(0), plan).detach().cpu(),
            leaf_id: _term_logprobs(
                logits[:, prefix_length:], plan.segment_plan.get(leaf_id), plan
            ).detach().cpu(),
        }
        loss.backward()
        del logits, loss
    root_logprobs = logprobs[1][0].clone()
    root_logprobs[-1] = logprobs[2][0][-1]
    return sum(losses), {0: root_logprobs, 1: logprobs[1][1], 2: logprobs[2][2]}, _parameter_grads(model)


def _run_tpr_executor(model, plan: _HybridPlan):
    from verl.workers.engine.megatron.tpr.executor import SegmentExecutor

    instances = []

    class ObservedExecutor(SegmentExecutor):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.forwards = []
            self.loss_calls = Counter()
            self.logprobs = {}
            self.boundary_gradients = {}
            self.saved_state = None
            instances.append(self)

        def _forward(self, segment, **kwargs):
            context, logits = super()._forward(segment, **kwargs)
            self._assert_collected_layers(context)
            self.forwards.append((segment.segment_id, kwargs["no_grad"]))
            return context, logits

        def _compute_loss(self, segment, logits):
            self.loss_calls[segment.segment_id] += 1
            self.logprobs[segment.segment_id] = _term_logprobs(logits, segment, plan).detach().cpu()
            return super()._compute_loss(segment, logits)

        def push(self, segment_id):
            result = super().push(segment_id)
            self.saved_state = self.gdn_states[segment_id]
            for tensor in _boundary_tensors(
                self.saved_state.layer_states, self.kv_stack.top().kv.key_values
            ).values():
                assert not tensor.requires_grad and tensor.grad_fn is None
            return result

        def pop(self, segment_id):
            tensors = _boundary_tensors(
                self.gdn_states[segment_id].gradients, self.kv_stack.top().gradients
            )
            self.boundary_gradients = {
                name: tensor.detach().cpu().clone() for name, tensor in tensors.items()
            }
            return super().pop(segment_id)

    model.zero_grad(set_to_none=True)
    executor = _make_executor(model, plan, ObservedExecutor)
    loss = executor.run()
    assert len(instances) == 1
    executor = instances[0]
    assert executor.forwards == [(0, True), (1, False), (2, False), (0, False)]
    assert executor.loss_calls == Counter({0: 1, 1: 1, 2: 1})
    assert len(executor.boundary_gradients) == model.config.num_layers * 2
    assert executor.saved_state.released
    assert not executor.gdn_states
    executor.kv_stack.assert_empty()
    return loss.detach().cpu(), executor.logprobs, _parameter_grads(model), executor.boundary_gradients


def _connected_split_reference(model, plan: _HybridPlan):
    from verl.experimental.tpr.gdn.prefix_state import GDNLayerState

    model.zero_grad(set_to_none=True)
    executor = _make_executor(model, plan)
    root_context, logits = executor._forward(
        plan.segment_plan.get(0), past_key_values={}, no_grad=False
    )
    loss = executor._compute_loss(plan.segment_plan.get(0), logits)
    logprobs = {
        0: _term_logprobs(logits, plan.segment_plan.get(0), plan).detach().cpu()
    }

    gdn_states = {
        layer: GDNLayerState(state.conv_state.clone(), state.recurrent_state.clone())
        for layer, state in root_context.new_gdn_states.items()
    }
    kv_states = {
        layer: (key.clone(), value.clone())
        for layer, (key, value) in root_context.new_key_values.items()
    }
    boundaries = _boundary_tensors(gdn_states, kv_states)
    for tensor in boundaries.values():
        tensor.retain_grad()

    for leaf_id in (1, 2):
        segment = plan.segment_plan.get(leaf_id)
        _, leaf_logits = executor._forward(
            segment,
            past_key_values=kv_states,
            initial_gdn_states=gdn_states,
            no_grad=False,
        )
        logprobs[leaf_id] = _term_logprobs(leaf_logits, segment, plan).detach().cpu()
        loss = loss + executor._compute_loss(segment, leaf_logits)

    loss.backward()
    boundary_gradients = {}
    for name, tensor in boundaries.items():
        assert tensor.grad is not None, f"missing connected boundary gradient: {name}"
        boundary_gradients[name] = tensor.grad.detach().cpu().clone()
    return _parameter_grads(model), boundary_gradients, loss.detach().cpu(), logprobs


def _connected_forward_segment(
    model,
    segment,
    *,
    past_key_values,
    initial_gdn_states,
    layer_trace=None,
    trace_tag=None,
):
    """Run one differentiable segment with TPR Stateful wrappers but no DFS executor.

    This is deliberately an A/B reference only: it keeps the parent states
    connected to autograd and supports pure-GDN models, which the production
    Hybrid SegmentExecutor currently rejects because it has no FA KV layers.
    """
    from verl.experimental.tpr.gdn.context import GDNTPRAttentionContext
    from verl.models.mcore.tpr.context import TPRAttentionContext, use_tpr_attention_context
    from verl.workers.engine.megatron.tpr.executor import build_suffix_rotary_pos_emb

    has_gdn = any(
        getattr(module, "tpr_state_kind", None) == "gdn" for module in model.modules()
    )
    device = next(model.parameters()).device
    input_ids = segment.token_ids.to(device=device).unsqueeze(0)
    position_ids = (
        torch.arange(segment.length, device=device, dtype=torch.long)
        .add(segment.position_start)
        .unsqueeze(0)
    )
    context_kwargs = dict(
        prefix_length=segment.prefix_length,
        suffix_length=segment.length,
        batch_size=1,
        past_key_values=past_key_values,
        suffix_rotary_pos_emb=build_suffix_rotary_pos_emb(
            model.rotary_pos_emb,
            prefix_length=segment.position_start,
            suffix_length=segment.length,
        ),
        compact_new_kv=False,
    )
    if has_gdn:
        context = GDNTPRAttentionContext(
            **context_kwargs,
            initial_gdn_states=initial_gdn_states,
            capture_gdn_final_state=True,
        )
    else:
        context = TPRAttentionContext(**context_kwargs)

    trace_scope = (
        layer_trace.capture(trace_tag)
        if layer_trace is not None and trace_tag is not None else nullcontext()
    )
    with trace_scope, torch.set_grad_enabled(True), use_tpr_attention_context(context):
        logits = model(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise AssertionError(f"expected logits [batch, sequence, vocab], got {type(logits).__name__}")
    if tuple(logits.shape[:2]) != (1, segment.length):
        raise AssertionError(f"unexpected segment logits shape: {tuple(logits.shape)}")
    return context, logits


def _connected_split_reference_direct(
    model,
    plan: _HybridPlan,
    *,
    layer_trace=None,
    trace_prefix="connected",
):
    """Materialized-parent/connected-child reference without SegmentExecutor."""
    model.zero_grad(set_to_none=True)
    loss_fn = _loss_callback(plan)
    root = plan.segment_plan.get(0)
    root_context, root_logits = _connected_forward_segment(
        model,
        root,
        past_key_values={},
        initial_gdn_states={},
        layer_trace=layer_trace,
        trace_tag=f"{trace_prefix}_root",
    )
    loss, _ = loss_fn(root, root_logits)
    logprobs = {0: _term_logprobs(root_logits, root, plan).detach().cpu()}

    # Keep the actual graph-connected final states: unlike TPR Push, this
    # reference must propagate child VJPs directly through the parent forward.
    gdn_states = dict(getattr(root_context, "new_gdn_states", {}))
    kv_states = dict(root_context.new_key_values)

    for leaf_id in (1, 2):
        segment = plan.segment_plan.get(leaf_id)
        _, leaf_logits = _connected_forward_segment(
            model,
            segment,
            past_key_values=kv_states,
            initial_gdn_states=gdn_states,
            layer_trace=layer_trace,
            trace_tag=f"{trace_prefix}_leaf{leaf_id}",
        )
        logprobs[leaf_id] = _term_logprobs(leaf_logits, segment, plan).detach().cpu()
        leaf_loss, _ = loss_fn(segment, leaf_logits)
        loss = loss + leaf_loss

    loss.backward()
    return _parameter_grads(model), loss.detach().cpu(), logprobs


def _assert_matching_boundary_keys(reference, actual):
    assert reference.keys() == actual.keys(), (
        f"boundary keys differ: missing={reference.keys() - actual.keys()}, "
        f"unexpected={actual.keys() - reference.keys()}"
    )


@pytest.mark.parametrize("num_layers", (4, 24), ids=("hybrid4", "hybrid24"))
def test_full_qwen35_hybrid_push_branch_pop_matches_materialized_paths(runtime, monkeypatch, num_layers):
    from verl.models.mcore.tpr.attention import TPRSelfAttention
    from verl.experimental.tpr.gdn.model import TPRGatedDeltaNet

    torch.manual_seed(353301)
    reference_model = make_qwen35_model(runtime, cp_size=1, tpr=False, num_layers=num_layers)
    torch.manual_seed(353302)
    tpr_model = make_qwen35_model(runtime, cp_size=1, tpr=True, num_layers=num_layers)
    tpr_model.load_state_dict(reference_model.state_dict(), strict=True)

    gdn_layers, fa_layers = assert_hybrid_architecture(tpr_model)
    assert len(gdn_layers) == 3 * num_layers // 4 and len(fa_layers) == num_layers // 4
    assert tuple(layer.layer_number for layer in fa_layers) == tuple(range(4, num_layers + 1, 4))
    assert all(isinstance(layer.self_attention, TPRGatedDeltaNet) for layer in gdn_layers)
    assert all(isinstance(layer.self_attention, TPRSelfAttention) for layer in fa_layers)
    assert tpr_model.config.attention_dropout == tpr_model.config.hidden_dropout == 0

    plan = _plan(64)
    reference_loss, reference_logprobs, reference_grads = _native_reference(
        reference_model, plan, runtime.device
    )

    with _no_cp_probe(monkeypatch):
        tpr_loss, tpr_logprobs, tpr_grads, tpr_boundary = _run_tpr_executor(tpr_model, plan)

    connected_model = make_qwen35_model(runtime, cp_size=1, tpr=True, num_layers=num_layers)
    connected_model.load_state_dict(reference_model.state_dict(), strict=True)
    with _no_cp_probe(monkeypatch):
        connected_grads, connected_boundary, connected_loss, connected_logprobs = (
            _connected_split_reference(connected_model, plan)
        )

    # Do not stop on the first logprob mismatch: the state and parameter
    # gradients have already been collected, and identify a different seam.
    # Preserve all original acceptance thresholds.
    failures = []

    def check(label, fn):
        try:
            fn()
        except AssertionError as exc:
            failures.append(f"{label}: {exc}")
            print(f"GATE FAIL {label}: {exc}", flush=True)
        else:
            print(f"GATE PASS {label}", flush=True)

    def report_gradient(label, ref, actual, *, rtol=None, cosine_min=None):
        diagnostic = gradient_map_diagnostics(ref, actual)
        metrics = diagnostic.aggregate
        print(
            f"{label}: ref_norm={metrics.reference_norm:.9e}, "
            f"actual_norm={metrics.actual_norm:.9e}, norm_ratio={metrics.norm_ratio:.9f}, "
            f"absolute_l2={metrics.absolute_l2:.9e}, relative_l2={metrics.relative_l2:.9e}, "
            f"cosine={metrics.cosine:.9f}, "
            f"worst={diagnostic.worst_name}:{diagnostic.worst.relative_l2:.9e}",
            flush=True,
        )
        if rtol is not None and cosine_min is not None:
            if metrics.relative_l2 > rtol or metrics.cosine < cosine_min:
                message = (
                    f"{label}: relative_l2={metrics.relative_l2:.9e} (limit {rtol:.9e}), "
                    f"cosine={metrics.cosine:.9f} (minimum {cosine_min:.9f})"
                )
                failures.append(message)
                print(f"GATE FAIL {message}", flush=True)
            else:
                print(f"GATE PASS {label}", flush=True)

    print(f"\n===== HYBRID CP1 layers={num_layers} GDN={len(gdn_layers)} FA={len(fa_layers)} =====", flush=True)
    print("===== LOSS =====", flush=True)
    print(f"Native:    {reference_loss.item():.9f}", flush=True)
    print(f"Connected: {connected_loss.item():.9f}", flush=True)
    print(f"TPR:       {tpr_loss.item():.9f}", flush=True)
    check(
        "Native vs TPR/loss",
        lambda: torch.testing.assert_close(tpr_loss, reference_loss, atol=2e-2, rtol=2e-2),
    )

    pairs = (
        ("Native vs Connected", reference_logprobs, connected_logprobs, reference_grads, connected_grads),
        ("Connected vs TPR", connected_logprobs, tpr_logprobs, connected_grads, tpr_grads),
        ("Native vs TPR", reference_logprobs, tpr_logprobs, reference_grads, tpr_grads),
    )
    print("===== LOGPROB DIAGNOSTICS =====", flush=True)
    for segment_id in (0, 1, 2):
        for label, ref_logprobs, actual_logprobs, _, _ in pairs:
            ref = ref_logprobs[segment_id].detach().float()
            actual = actual_logprobs[segment_id].detach().float()
            diff = (actual - ref).abs()
            relative_l2 = (diff.norm() / ref.norm().clamp_min(1e-12)).item()
            mismatch = ~torch.isclose(actual, ref, atol=8e-2, rtol=2e-2)
            print(
                f"seg={segment_id} {label}: max_abs={diff.max().item():.8f}, "
                f"rel_l2={relative_l2:.8f}, mismatch={mismatch.sum().item()}/{ref.numel()}",
                flush=True,
            )
            if label != "Native vs Connected":
                check(
                    f"{label}/logprob/seg={segment_id}",
                    lambda: torch.testing.assert_close(actual, ref, atol=8e-2, rtol=2e-2),
                )

    print("===== PARAMETER GRADIENTS =====", flush=True)
    for label, _, _, ref_grads, actual_grads in pairs:
        # Native/Connected is a diagnostic, not an additional acceptance gate.
        thresholds = {
            "Native vs TPR": (0.10, 0.995),
            "Connected vs TPR": (0.02, 0.999),
        }
        rtol, cosine_min = thresholds.get(label, (None, None))
        report_gradient(f"{label}/parameters", ref_grads, actual_grads, rtol=rtol, cosine_min=cosine_min)

    # Native vs Connected is the current numerical-difference investigation.
    # Aggregate all parameter tensors belonging to each decoder layer so the
    # first layer where the discrepancy grows is visible without changing any
    # correctness threshold.
    print("===== NATIVE vs CONNECTED: PER-LAYER PARAMETER GRADIENTS =====", flush=True)
    fa_layer_numbers = {layer.layer_number for layer in fa_layers}
    covered_parameter_names = set()
    for layer_index in range(num_layers):
        layer_prefix = f"decoder.layers.{layer_index}."
        layer_reference = {
            name: tensor for name, tensor in reference_grads.items()
            if name.startswith(layer_prefix)
        }
        layer_connected = {
            name: tensor for name, tensor in connected_grads.items()
            if name.startswith(layer_prefix)
        }
        if not layer_reference:
            print(
                f"layer={layer_index + 1:02d} "
                f"type={'FA' if layer_index + 1 in fa_layer_numbers else 'GDN'} "
                "NO_PARAMETER_GRADIENTS",
                flush=True,
            )
            continue

        covered_parameter_names.update(layer_reference)
        layer_diagnostic = gradient_map_diagnostics(layer_reference, layer_connected)
        layer_metrics = layer_diagnostic.aggregate
        layer_type = "FA" if layer_index + 1 in fa_layer_numbers else "GDN"
        print(
            f"layer={layer_index + 1:02d} type={layer_type} "
            f"tensors={len(layer_reference)} "
            f"ref_norm={layer_metrics.reference_norm:.9e} "
            f"connected_norm={layer_metrics.actual_norm:.9e} "
            f"norm_ratio={layer_metrics.norm_ratio:.9f} "
            f"absolute_l2={layer_metrics.absolute_l2:.9e} "
            f"relative_l2={layer_metrics.relative_l2:.9e} "
            f"cosine={layer_metrics.cosine:.9f} "
            f"worst={layer_diagnostic.worst_name}:"
            f"{layer_diagnostic.worst.relative_l2:.9e}",
            flush=True,
        )

    # Embedding / output parameters are outside decoder.layers.*. Print them
    # separately so the per-layer breakdown can be reconciled with the
    # all-parameter aggregate above.
    non_layer_reference = {
        name: tensor for name, tensor in reference_grads.items()
        if name not in covered_parameter_names
    }
    non_layer_connected = {
        name: tensor for name, tensor in connected_grads.items()
        if name not in covered_parameter_names
    }
    if non_layer_reference:
        non_layer_diagnostic = gradient_map_diagnostics(
            non_layer_reference, non_layer_connected
        )
        non_layer_metrics = non_layer_diagnostic.aggregate
        print(
            f"non_decoder_parameters tensors={len(non_layer_reference)} "
            f"ref_norm={non_layer_metrics.reference_norm:.9e} "
            f"connected_norm={non_layer_metrics.actual_norm:.9e} "
            f"norm_ratio={non_layer_metrics.norm_ratio:.9f} "
            f"absolute_l2={non_layer_metrics.absolute_l2:.9e} "
            f"relative_l2={non_layer_metrics.relative_l2:.9e} "
            f"cosine={non_layer_metrics.cosine:.9f} "
            f"worst={non_layer_diagnostic.worst_name}:"
            f"{non_layer_diagnostic.worst.relative_l2:.9e}",
            flush=True,
        )

    print("===== STATE GRADIENTS (Connected vs TPR) =====", flush=True)
    check("boundary keys", lambda: _assert_matching_boundary_keys(connected_boundary, tpr_boundary))
    if tpr_boundary.keys() == connected_boundary.keys():
        for kind in ("gdn.", "fa."):
            names = tuple(name for name in tpr_boundary if name.startswith(kind))
            if names:
                report_gradient(
                    f"Connected vs TPR/{kind[:-1]}-states",
                    {name: connected_boundary[name] for name in names},
                    {name: tpr_boundary[name] for name in names},
                )
        for name in tpr_boundary:
            report_gradient(
                name,
                {name: connected_boundary[name]},
                {name: tpr_boundary[name]},
                rtol=0.02,
                cosine_min=0.999,
            )

    if failures:
        pytest.fail("Hybrid correctness gates failed (all gates evaluated):\n" + "\n".join(failures))

    print(
        "QWEN35_HYBRID_TPR_CP1_PASS "
        f"layers={len(tpr_model.decoder.layers)} GDN={len(gdn_layers)} FA={len(fa_layers)} "
        f"boundary_gradients={len(tpr_boundary)} loss={tpr_loss.item():.8f}",
        flush=True,
    )



@pytest.mark.parametrize(
    ("case_name", "attention_pattern"),
    (
        pytest.param("pure_gdn", (1, 1, 1, 1), id="gdn4"),
        pytest.param("pure_fa", (0, 0, 0, 0), id="fa4"),
        pytest.param("hybrid", (1, 1, 1, 0), id="hybrid4_ablation"),
    ),
)
def test_four_layer_native_vs_connected_attention_patterns(
    runtime, monkeypatch, case_name, attention_pattern
):
    """Isolate Native Full vs Connected Split for pure GDN, pure FA and Hybrid.

    Pattern convention: 1=GDN, 0=Full Attention. No TPR DFS is run here;
    Connected Split uses the TPR Stateful wrappers with graph-connected parent
    states, so this test isolates the Native/Connected numerical seam.
    """
    _seed_model_parallel(354001)
    native_model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=False,
        num_layers=4,
        attention_pattern=attention_pattern,
    )
    _seed_model_parallel(354002)
    connected_model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=True,
        num_layers=4,
        attention_pattern=attention_pattern,
    )
    connected_model.load_state_dict(native_model.state_dict(), strict=True)

    expected_gdn, expected_fa = assert_attention_pattern(native_model, attention_pattern)
    connected_gdn, connected_fa = assert_attention_pattern(connected_model, attention_pattern)
    assert len(expected_gdn) == len(connected_gdn)
    assert len(expected_fa) == len(connected_fa)

    plan = _plan(64)
    with _no_cp_probe(monkeypatch):
        native_loss, native_logprobs, native_grads = _native_reference(
            native_model, plan, runtime.device
        )
        connected_grads, connected_loss, connected_logprobs = (
            _connected_split_reference_direct(connected_model, plan)
        )

    failures = []

    def check(label, fn):
        try:
            fn()
        except AssertionError as exc:
            failures.append(f"{label}: {exc}")
            print(f"GATE FAIL {label}: {exc}", flush=True)
        else:
            print(f"GATE PASS {label}", flush=True)

    print(
        f"\n===== FOUR-LAYER {case_name.upper()} NATIVE vs CONNECTED "
        f"pattern={''.join('G' if value else 'F' for value in attention_pattern)} "
        f"GDN={len(expected_gdn)} FA={len(expected_fa)} =====",
        flush=True,
    )
    print(
        f"LOSS native={native_loss.item():.9f} connected={connected_loss.item():.9f} "
        f"abs_diff={abs((native_loss - connected_loss).item()):.9e}",
        flush=True,
    )
    check(
        "Native vs Connected/loss",
        lambda: torch.testing.assert_close(connected_loss, native_loss, atol=2e-2, rtol=2e-2),
    )

    print("===== LOGPROB DIAGNOSTICS =====", flush=True)
    for segment_id in (0, 1, 2):
        reference = native_logprobs[segment_id].detach().float()
        actual = connected_logprobs[segment_id].detach().float()
        difference = (actual - reference).abs()
        relative_l2 = (difference.norm() / reference.norm().clamp_min(1e-12)).item()
        mismatch = ~torch.isclose(actual, reference, atol=8e-2, rtol=2e-2)
        print(
            f"seg={segment_id} max_abs={difference.max().item():.8f} "
            f"rel_l2={relative_l2:.8f} mismatch={mismatch.sum().item()}/{reference.numel()}",
            flush=True,
        )
        check(
            f"Native vs Connected/logprob/seg={segment_id}",
            lambda actual=actual, reference=reference: torch.testing.assert_close(
                actual, reference, atol=8e-2, rtol=2e-2
            ),
        )

    print("===== PARAMETER GRADIENTS =====", flush=True)
    diagnostic = gradient_map_diagnostics(native_grads, connected_grads)
    metrics = diagnostic.aggregate
    print(
        f"Native vs Connected/parameters: ref_norm={metrics.reference_norm:.9e} "
        f"connected_norm={metrics.actual_norm:.9e} norm_ratio={metrics.norm_ratio:.9f} "
        f"absolute_l2={metrics.absolute_l2:.9e} relative_l2={metrics.relative_l2:.9e} "
        f"cosine={metrics.cosine:.9f} "
        f"worst={diagnostic.worst_name}:{diagnostic.worst.relative_l2:.9e}",
        flush=True,
    )
    check(
        "Native vs Connected/parameters",
        lambda: _assert_gradient_diagnostic_close(diagnostic, rtol=0.10, cosine_min=0.995),
    )

    print("===== PER-LAYER PARAMETER GRADIENTS =====", flush=True)
    fa_layer_numbers = {layer.layer_number for layer in expected_fa}
    for layer_index in range(4):
        prefix = f"decoder.layers.{layer_index}."
        native_layer = {
            name: grad for name, grad in native_grads.items() if name.startswith(prefix)
        }
        connected_layer = {
            name: grad for name, grad in connected_grads.items() if name.startswith(prefix)
        }
        layer_diagnostic = gradient_map_diagnostics(native_layer, connected_layer)
        layer_metrics = layer_diagnostic.aggregate
        layer_type = "FA" if layer_index + 1 in fa_layer_numbers else "GDN"
        print(
            f"layer={layer_index + 1} type={layer_type} "
            f"relative_l2={layer_metrics.relative_l2:.9e} "
            f"cosine={layer_metrics.cosine:.9f} "
            f"norm_ratio={layer_metrics.norm_ratio:.9f} "
            f"worst={layer_diagnostic.worst_name}:"
            f"{layer_diagnostic.worst.relative_l2:.9e}",
            flush=True,
        )

    if failures:
        pytest.fail(
            f"{case_name} Native vs Connected gates failed (all gates evaluated):\n"
            + "\n".join(failures)
        )
    print(
        f"FOUR_LAYER_NATIVE_CONNECTED_PASS case={case_name} "
        f"GDN={len(expected_gdn)} FA={len(expected_fa)} "
        f"grad_rel_l2={metrics.relative_l2:.8f} cosine={metrics.cosine:.9f}",
        flush=True,
    )


def _assert_gradient_diagnostic_close(diagnostic, *, rtol: float, cosine_min: float):
    metrics = diagnostic.aggregate
    if metrics.relative_l2 > rtol or metrics.cosine < cosine_min:
        raise AssertionError(
            f"gradient mismatch: relative_l2={metrics.relative_l2:.9e} "
            f"(limit {rtol:.9e}), cosine={metrics.cosine:.9f} "
            f"(minimum {cosine_min:.9f}), "
            f"worst={diagnostic.worst_name}:{diagnostic.worst.relative_l2:.9e}"
        )



class _SingleBlockTrace:
    """Trace GDN, FFN and whole TransformerLayer input/output VJPs."""

    def __init__(self, model):
        self.records = {}
        self.active_tag = None
        self.handles = []
        layer = model.decoder.layers[0]
        modules = {
            "block": layer,
            "gdn": layer.self_attention,
            "ffn": layer.mlp,
        }
        for component, module in modules.items():
            self.handles.append(
                module.register_forward_hook(
                    self._make_hook(component),
                    with_kwargs=True,
                )
            )

    @classmethod
    def _first_tensor(cls, value):
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, dict):
            for item in value.values():
                tensor = cls._first_tensor(item)
                if tensor is not None:
                    return tensor
        if isinstance(value, (tuple, list)):
            for item in value:
                tensor = cls._first_tensor(item)
                if tensor is not None:
                    return tensor
        return None

    def _make_hook(self, component):
        def hook(module, inputs, kwargs, output):
            if self.active_tag is None:
                return
            input_tensor = None
            if inputs:
                input_tensor = self._first_tensor(inputs)
            if input_tensor is None and "hidden_states" in kwargs:
                input_tensor = self._first_tensor(kwargs["hidden_states"])
            if input_tensor is None:
                input_tensor = self._first_tensor(kwargs)
            output_tensor = self._first_tensor(output)
            if input_tensor is None or output_tensor is None:
                raise RuntimeError(
                    f"cannot trace {component}: "
                    f"positional_args={len(inputs)}, keyword_args={tuple(kwargs)}"
                )
            if input_tensor.requires_grad:
                input_tensor.retain_grad()
            if output_tensor.requires_grad:
                output_tensor.retain_grad()
            key = (self.active_tag, component)
            if key in self.records:
                raise RuntimeError(f"duplicate trace record: {key}")
            self.records[key] = {
                "input": input_tensor,
                "output": output_tensor,
                "call_args": inputs,
                "call_kwargs": dict(kwargs),
            }

        return hook

    @contextmanager
    def capture(self, tag):
        previous = self.active_tag
        self.active_tag = tag
        try:
            yield
        finally:
            self.active_tag = previous

    def freeze_to_cpu(self):
        for record in self.records.values():
            for name in ("input", "output"):
                tensor = record[name]
                grad = tensor.grad
                record[name] = tensor.detach().cpu().clone()
                record[f"{name}_grad"] = (
                    None if grad is None else grad.detach().cpu().clone()
                )

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _trace_pair_metrics(reference, actual):
    reference = reference.detach().float().cpu().reshape(-1)
    actual = actual.detach().float().cpu().reshape(-1)
    if reference.shape != actual.shape:
        raise AssertionError(
            f"trace shape mismatch: {tuple(reference.shape)} vs {tuple(actual.shape)}"
        )
    diff = actual - reference
    ref_norm = torch.linalg.vector_norm(reference).item()
    actual_norm = torch.linalg.vector_norm(actual).item()
    diff_norm = torch.linalg.vector_norm(diff).item()
    cosine = torch.dot(reference, actual).item() / max(ref_norm * actual_norm, 1e-24)
    if ref_norm == 0.0 and actual_norm == 0.0:
        cosine = 1.0
    return diff_norm / max(ref_norm, 1e-24), cosine, diff.abs().max().item()


def _trace_pair_text(reference, actual):
    relative_l2, cosine, max_abs = _trace_pair_metrics(reference, actual)
    return f"rel_l2={relative_l2:.6e},cos={cosine:.9f},max_abs={max_abs:.6e}"


def _report_single_block_trace(native_trace, connected_trace, prefix_length):
    print(
        "===== SINGLE GDN BLOCK TRACE: GDN / FFN / RESIDUAL BLOCK =====",
        flush=True,
    )
    for component in ("gdn", "ffn", "block"):
        for value_name in ("input", "output"):
            native_1 = native_trace.records[(f"native_leaf1", component)]
            native_2 = native_trace.records[(f"native_leaf2", component)]
            connected_root = connected_trace.records[(f"connected_root", component)]

            prefix_fwd_1 = _trace_pair_text(
                native_1[value_name][:prefix_length],
                connected_root[value_name],
            )
            prefix_fwd_2 = _trace_pair_text(
                native_2[value_name][:prefix_length],
                connected_root[value_name],
            )
            native_grad_1 = native_1[f"{value_name}_grad"]
            native_grad_2 = native_2[f"{value_name}_grad"]
            connected_prefix_grad = connected_root[f"{value_name}_grad"]
            if native_grad_1 is None or native_grad_2 is None or connected_prefix_grad is None:
                prefix_bwd = "grad_missing"
            else:
                prefix_bwd = _trace_pair_text(
                    native_grad_1[:prefix_length] + native_grad_2[:prefix_length],
                    connected_prefix_grad,
                )

            print(
                f"component={component} tensor={value_name} "
                f"prefix_fwd_native1_vs_connected=({prefix_fwd_1}) "
                f"prefix_fwd_native2_vs_connected=({prefix_fwd_2}) "
                f"prefix_bwd_sum_native_vs_connected=({prefix_bwd})",
                flush=True,
            )

            for leaf_id in (1, 2):
                native_record = native_trace.records[(f"native_leaf{leaf_id}", component)]
                connected_record = connected_trace.records[
                    (f"connected_leaf{leaf_id}", component)
                ]
                native_suffix_value = native_record[value_name][prefix_length:]
                connected_suffix_value = connected_record[value_name]
                native_grad = native_record[f"{value_name}_grad"]
                connected_suffix_grad = connected_record[f"{value_name}_grad"]
                forward = _trace_pair_text(native_suffix_value, connected_suffix_value)
                backward = (
                    "grad_missing"
                    if native_grad is None or connected_suffix_grad is None
                    else _trace_pair_text(
                        native_grad[prefix_length:], connected_suffix_grad
                    )
                )
                print(
                    f"component={component} tensor={value_name} suffix={leaf_id} "
                    f"forward=({forward}) backward=({backward})",
                    flush=True,
                )


def _report_single_block_repeatability(label, first, second):
    loss_first, logprobs_first, grads_first = first
    loss_second, logprobs_second, grads_second = second
    loss_abs = abs((loss_second - loss_first).item())
    print(
        f"{label}/loss abs_diff={loss_abs:.9e}",
        flush=True,
    )
    for segment_id in (0, 1, 2):
        relative_l2, cosine, max_abs = _trace_pair_metrics(
            logprobs_first[segment_id], logprobs_second[segment_id]
        )
        print(
            f"{label}/logprob/seg={segment_id} "
            f"relative_l2={relative_l2:.9e} cosine={cosine:.9f} "
            f"max_abs={max_abs:.9e}",
            flush=True,
        )
    diagnostic = gradient_map_diagnostics(grads_first, grads_second)
    metrics = diagnostic.aggregate
    print(
        f"{label}/parameters relative_l2={metrics.relative_l2:.9e} "
        f"cosine={metrics.cosine:.9f} norm_ratio={metrics.norm_ratio:.9f}",
        flush=True,
    )


def test_single_gdn_full_transformer_block_native_vs_connected(runtime, monkeypatch):
    """Compare one complete GDN TransformerLayer, including FFN and residuals."""
    attention_pattern = (1,)
    # Build a 4-layer pure-GDN source model with the exact ablation seed.
    # Copy every shared tensor into the 1-layer model so layer-1 weights,
    # embeddings and final normalization are controlled exactly, not just by seed.
    _seed_model_parallel(354001)
    four_layer_source = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=False,
        num_layers=4,
        attention_pattern=(1, 1, 1, 1),
    )
    source_state = four_layer_source.state_dict()
    del four_layer_source
    if hasattr(torch.npu, "empty_cache"):
        torch.npu.empty_cache()

    native_model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=False,
        num_layers=1,
        attention_pattern=attention_pattern,
    )
    one_layer_state = native_model.state_dict()
    copy_state = {}
    missing_shared = []
    for name, target_value in one_layer_state.items():
        if name not in source_state:
            missing_shared.append(f"{name}: missing from 4-layer source")
            continue
        source_value = source_state[name]
        if isinstance(target_value, torch.Tensor):
            if not isinstance(source_value, torch.Tensor):
                missing_shared.append(f"{name}: source is {type(source_value).__name__}")
                continue
            if source_value.shape != target_value.shape:
                missing_shared.append(
                    f"{name}: source shape={tuple(source_value.shape)} "
                    f"target shape={tuple(target_value.shape)}"
                )
                continue
            copy_state[name] = source_value.detach().cpu().clone()
        else:
            if isinstance(source_value, torch.Tensor) or type(source_value) is not type(target_value):
                missing_shared.append(
                    f"{name}: incompatible non-tensor state "
                    f"{type(source_value).__name__} vs {type(target_value).__name__}"
                )
                continue
            # Preserve matching auxiliary state entries (e.g. None-valued
            # extra-state entries) instead of assuming every state_dict value
            # is a Tensor.
            copy_state[name] = source_value

    if missing_shared:
        raise AssertionError(
            "one-layer model has state entries that cannot be copied from the "
            f"4-layer source model: {missing_shared}"
        )
    native_model.load_state_dict(copy_state, strict=True)
    tensor_count = sum(isinstance(value, torch.Tensor) for value in copy_state.values())
    auxiliary_count = len(copy_state) - tensor_count
    print(
        f"WEIGHT CONTROL: copied {tensor_count} tensors and {auxiliary_count} "
        "auxiliary state entries from the 4-layer pure-GDN initialization",
        flush=True,
    )
    del source_state, copy_state
    _seed_model_parallel(354002)
    connected_model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=True,
        num_layers=1,
        attention_pattern=attention_pattern,
    )
    connected_model.load_state_dict(native_model.state_dict(), strict=True)

    native_gdn, native_fa = assert_attention_pattern(native_model, attention_pattern)
    connected_gdn, connected_fa = assert_attention_pattern(
        connected_model, attention_pattern
    )
    assert len(native_model.decoder.layers) == 1
    assert len(native_gdn) == len(connected_gdn) == 1
    assert len(native_fa) == len(connected_fa) == 0
    assert native_model.config.attention_dropout == native_model.config.hidden_dropout == 0

    plan = _plan(64)
    native_trace = _SingleBlockTrace(native_model)
    connected_trace = _SingleBlockTrace(connected_model)
    try:
        with _no_cp_probe(monkeypatch):
            native_run1_raw = _native_reference(
                native_model,
                plan,
                runtime.device,
                layer_trace=native_trace,
                trace_prefix="native",
            )
            native_trace.freeze_to_cpu()
            native_run2_raw = _native_reference(native_model, plan, runtime.device)

            connected_grads_1, connected_loss_1, connected_logprobs_1 = (
                _connected_split_reference_direct(
                    connected_model,
                    plan,
                    layer_trace=connected_trace,
                    trace_prefix="connected",
                )
            )
            connected_trace.freeze_to_cpu()
            connected_grads_2, connected_loss_2, connected_logprobs_2 = (
                _connected_split_reference_direct(connected_model, plan)
            )
    finally:
        native_trace.close()
        connected_trace.close()

    native_run1 = native_run1_raw
    native_run2 = native_run2_raw
    connected_run1 = (connected_loss_1, connected_logprobs_1, connected_grads_1)
    connected_run2 = (connected_loss_2, connected_logprobs_2, connected_grads_2)

    print(
        "\\n===== SINGLE FULL GDN TRANSFORMER BLOCK: GDN + FFN + RESIDUAL =====",
        flush=True,
    )
    print("===== BASE / NATIVE FULL SELF-REPEAT =====", flush=True)
    _report_single_block_repeatability("Base self-repeat", native_run1, native_run2)
    print("===== CONNECTED SELF-REPEAT =====", flush=True)
    _report_single_block_repeatability(
        "Connected self-repeat", connected_run1, connected_run2
    )

    native_loss, native_logprobs, native_grads = native_run1
    connected_loss, connected_logprobs, connected_grads = connected_run1
    loss_abs_diff = abs((native_loss - connected_loss).item())
    print(
        f"LOSS native={native_loss.item():.9f} "
        f"connected={connected_loss.item():.9f} "
        f"abs_diff={loss_abs_diff:.9e}",
        flush=True,
    )
    torch.testing.assert_close(connected_loss, native_loss, atol=2e-2, rtol=2e-2)
    for segment_id in (0, 1, 2):
        relative_l2, cosine, max_abs = _trace_pair_metrics(
            native_logprobs[segment_id], connected_logprobs[segment_id]
        )
        print(
            f"Native vs Connected/logprob/seg={segment_id} "
            f"relative_l2={relative_l2:.9e} cosine={cosine:.9f} "
            f"max_abs={max_abs:.9e}",
            flush=True,
        )
        torch.testing.assert_close(
            connected_logprobs[segment_id],
            native_logprobs[segment_id],
            atol=8e-2,
            rtol=2e-2,
        )

    diagnostic = gradient_map_diagnostics(native_grads, connected_grads)
    metrics = diagnostic.aggregate
    print(
        f"Native vs Connected/all_parameters relative_l2={metrics.relative_l2:.9e} "
        f"cosine={metrics.cosine:.9f} norm_ratio={metrics.norm_ratio:.9f} "
        f"worst={diagnostic.worst_name}:{diagnostic.worst.relative_l2:.9e}",
        flush=True,
    )

    block_prefix = "decoder.layers.0."
    groups = {
        "GDN": {
            name for name in native_grads
            if name.startswith(f"{block_prefix}self_attention.")
        },
        "FFN": {
            name for name in native_grads
            if name.startswith(f"{block_prefix}mlp.")
        },
    }
    groups["BlockNorm_Other"] = {
        name for name in native_grads
        if name.startswith(block_prefix)
        and all(name not in names for names in groups.values())
    }
    for group_name, names in groups.items():
        if not names:
            print(f"Native vs Connected/{group_name}: no parameters", flush=True)
            continue
        group_diagnostic = gradient_map_diagnostics(
            {name: native_grads[name] for name in names},
            {name: connected_grads[name] for name in names},
        )
        group_metrics = group_diagnostic.aggregate
        print(
            f"Native vs Connected/{group_name} tensors={len(names)} "
            f"relative_l2={group_metrics.relative_l2:.9e} "
            f"cosine={group_metrics.cosine:.9f} "
            f"norm_ratio={group_metrics.norm_ratio:.9f} "
            f"worst={group_diagnostic.worst_name}:"
            f"{group_diagnostic.worst.relative_l2:.9e}",
            flush=True,
        )

    _report_single_block_trace(
        native_trace,
        connected_trace,
        prefix_length=plan.segment_plan.get(0).length,
    )

    _assert_gradient_diagnostic_close(diagnostic, rtol=0.10, cosine_min=0.995)
    print(
        "SINGLE_GDN_FULL_BLOCK_NATIVE_CONNECTED_PASS "
        f"grad_rel_l2={metrics.relative_l2:.8f} cosine={metrics.cosine:.9f}",
        flush=True,
    )


def _invoke_from_trace(module, record, hidden_states):
    """Replay a captured GDN/MLP call with a controlled hidden-state tensor."""
    args = list(record["call_args"])
    kwargs = dict(record["call_kwargs"])
    if "hidden_states" in kwargs:
        kwargs["hidden_states"] = hidden_states
    elif args:
        args[0] = hidden_states
    else:
        kwargs["hidden_states"] = hidden_states
    return module(*args, **kwargs)


def _local_parameter_grad_map(module, gradients):
    named_parameters = [
        (name, parameter)
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    ]
    if len(named_parameters) != len(gradients):
        raise AssertionError(
            f"{type(module).__name__} parameter-gradient count mismatch: "
            f"{len(named_parameters)} parameters vs {len(gradients)} gradients"
        )
    result = {}
    unused = []
    for (name, parameter), gradient in zip(named_parameters, gradients):
        if gradient is None:
            result[name] = torch.zeros_like(parameter.detach().cpu())
            unused.append(name)
        else:
            result[name] = gradient.detach().cpu().clone()
    return result, unused


def _print_local_tensor_comparison(label, reference, actual):
    relative_l2, cosine, max_abs = _trace_pair_metrics(reference, actual)
    print(
        f"{label} relative_l2={relative_l2:.9e} "
        f"cosine={cosine:.9f} max_abs={max_abs:.9e}",
        flush=True,
    )


def _print_local_parameter_comparison(label, reference, actual, unused_reference, unused_actual):
    if reference.keys() != actual.keys():
        raise AssertionError(
            f"{label} parameter keys differ: "
            f"missing={reference.keys() - actual.keys()}, "
            f"unexpected={actual.keys() - reference.keys()}"
        )
    diagnostic = gradient_map_diagnostics(reference, actual)
    metrics = diagnostic.aggregate
    print(
        f"{label} tensors={len(reference)} "
        f"relative_l2={metrics.relative_l2:.9e} "
        f"cosine={metrics.cosine:.9f} "
        f"norm_ratio={metrics.norm_ratio:.9f} "
        f"worst={diagnostic.worst_name}:{diagnostic.worst.relative_l2:.9e}",
        flush=True,
    )
    if unused_reference or unused_actual:
        print(
            f"{label} unused_native={unused_reference} "
            f"unused_connected={unused_actual}",
            flush=True,
        )


def test_gdn_ffn_local_same_input_same_dy_native_vs_connected(runtime, monkeypatch):
    """Isolate local GDN/FFN Jacobians using identical inputs and upstream VJPs.

    Inputs and output gradients are sampled from the Native full-block loss
    backward. GDN compares one full-sequence call with stateful Prefix/Suffix
    calls. FFN compares one full-sequence call with Prefix/Suffix calls. The
    shared Prefix receives the sum of the two branch-specific upstream VJPs.
    """
    attention_pattern = (1,)
    _seed_model_parallel(354001)
    four_layer_source = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=False,
        num_layers=4,
        attention_pattern=(1, 1, 1, 1),
    )
    source_state = four_layer_source.state_dict()
    del four_layer_source
    if hasattr(torch.npu, "empty_cache"):
        torch.npu.empty_cache()

    native_model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=False,
        num_layers=1,
        attention_pattern=attention_pattern,
    )
    one_layer_state = native_model.state_dict()
    copy_state = {}
    missing_shared = []
    for name, target_value in one_layer_state.items():
        if name not in source_state:
            missing_shared.append(f"{name}: missing from 4-layer source")
            continue
        source_value = source_state[name]
        if isinstance(target_value, torch.Tensor):
            if not isinstance(source_value, torch.Tensor):
                missing_shared.append(f"{name}: source is {type(source_value).__name__}")
                continue
            if source_value.shape != target_value.shape:
                missing_shared.append(
                    f"{name}: source shape={tuple(source_value.shape)} "
                    f"target shape={tuple(target_value.shape)}"
                )
                continue
            copy_state[name] = source_value.detach().cpu().clone()
        else:
            if isinstance(source_value, torch.Tensor) or type(source_value) is not type(target_value):
                missing_shared.append(
                    f"{name}: incompatible auxiliary state "
                    f"{type(source_value).__name__} vs {type(target_value).__name__}"
                )
                continue
            copy_state[name] = source_value
    if missing_shared:
        raise AssertionError(
            "one-layer model has state entries that cannot be copied from the "
            f"4-layer source model: {missing_shared}"
        )
    native_model.load_state_dict(copy_state, strict=True)
    del source_state, copy_state
    _seed_model_parallel(354002)
    connected_model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=True,
        num_layers=1,
        attention_pattern=attention_pattern,
    )
    connected_model.load_state_dict(native_model.state_dict(), strict=True)

    plan = _plan(64)
    prefix_length = plan.segment_plan.get(0).length
    suffix_length = plan.segment_plan.get(1).length
    trace = _SingleBlockTrace(native_model)
    try:
        with _no_cp_probe(monkeypatch):
            _native_reference(
                native_model,
                plan,
                runtime.device,
                layer_trace=trace,
                trace_prefix="native",
            )
        trace.freeze_to_cpu()
    finally:
        trace.close()

    def traced(tag, component, field):
        value = trace.records[(tag, component)].get(field)
        if value is None:
            raise AssertionError(f"missing native trace value: tag={tag}, component={component}, field={field}")
        return value

    print(
        "\n===== LOCAL GDN: SAME INPUT + SAME dY (NATIVE FULL vs STATEFUL SPLIT) =====",
        flush=True,
    )
    native_gdn = native_model.decoder.layers[0].self_attention
    connected_gdn = connected_model.decoder.layers[0].self_attention
    native_gdn_params = [
        (name, parameter)
        for name, parameter in native_gdn.named_parameters()
        if parameter.requires_grad
    ]
    connected_gdn_params = [
        (name, parameter)
        for name, parameter in connected_gdn.named_parameters()
        if parameter.requires_grad
    ]
    if [name for name, _ in native_gdn_params] != [name for name, _ in connected_gdn_params]:
        raise AssertionError("Native/TPR GDN parameter names differ")

    gdn_record_1 = trace.records[("native_leaf1", "gdn")]
    gdn_record_2 = trace.records[("native_leaf2", "gdn")]
    gdn_input_1 = traced("native_leaf1", "gdn", "input").to(runtime.device)
    gdn_input_2_raw = traced("native_leaf2", "gdn", "input").to(runtime.device)
    gdn_dy_1 = traced("native_leaf1", "gdn", "output_grad").to(runtime.device)
    gdn_dy_2 = traced("native_leaf2", "gdn", "output_grad").to(runtime.device)
    if gdn_input_1.shape[0] != prefix_length + suffix_length:
        raise AssertionError(f"unexpected GDN input shape: {tuple(gdn_input_1.shape)}")
    if gdn_dy_1.shape != gdn_input_1.shape or gdn_dy_2.shape != gdn_input_1.shape:
        raise AssertionError("GDN native dY shapes do not match full-sequence inputs")

    # Make the two Native materialized branches share the exact same Prefix
    # tensor. Their captured Prefix activations should already be identical;
    # this explicit construction removes any residual input mismatch.
    _print_local_tensor_comparison(
        "GDN captured Native Prefix input/leaf1 vs leaf2",
        gdn_input_1[:prefix_length],
        gdn_input_2_raw[:prefix_length],
    )
    gdn_input_2 = torch.cat(
        (gdn_input_1[:prefix_length], gdn_input_2_raw[prefix_length:]), dim=0
    )
    gdn_native_x1 = gdn_input_1.detach().clone().requires_grad_(True)
    gdn_native_x2 = gdn_input_2.detach().clone().requires_grad_(True)
    gdn_native_y1 = _SingleBlockTrace._first_tensor(
        _invoke_from_trace(native_gdn, gdn_record_1, gdn_native_x1)
    )
    gdn_native_y2 = _SingleBlockTrace._first_tensor(
        _invoke_from_trace(native_gdn, gdn_record_2, gdn_native_x2)
    )
    _print_local_tensor_comparison(
        "GDN Native direct replay/leaf1 vs captured full-block output",
        traced("native_leaf1", "gdn", "output"),
        gdn_native_y1,
    )
    _print_local_tensor_comparison(
        "GDN Native direct replay/leaf2 vs captured full-block output",
        traced("native_leaf2", "gdn", "output"),
        gdn_native_y2,
    )

    gdn_connected_x_prefix = gdn_input_1[:prefix_length].detach().clone().requires_grad_(True)
    gdn_connected_x_suffix_1 = gdn_input_1[prefix_length:].detach().clone().requires_grad_(True)
    gdn_connected_x_suffix_2 = gdn_input_2[prefix_length:].detach().clone().requires_grad_(True)

    from verl.experimental.tpr.gdn.context import GDNTPRAttentionContext
    from verl.models.mcore.tpr.context import use_tpr_attention_context

    gdn_root_context = GDNTPRAttentionContext(
        prefix_length=0,
        suffix_length=prefix_length,
        batch_size=1,
        capture_gdn_final_state=True,
    )
    with use_tpr_attention_context(gdn_root_context):
        gdn_connected_y_prefix = _SingleBlockTrace._first_tensor(
            _invoke_from_trace(connected_gdn, gdn_record_1, gdn_connected_x_prefix)
        )
    layer_number = connected_gdn.layer_number
    if layer_number not in gdn_root_context.new_gdn_states:
        raise AssertionError("stateful GDN Prefix call did not return its final state")
    prefix_state = gdn_root_context.new_gdn_states[layer_number]

    gdn_suffix_context_1 = GDNTPRAttentionContext(
        prefix_length=prefix_length,
        suffix_length=suffix_length,
        batch_size=1,
        initial_gdn_states={layer_number: prefix_state},
        capture_gdn_final_state=True,
    )
    with use_tpr_attention_context(gdn_suffix_context_1):
        gdn_connected_y_suffix_1 = _SingleBlockTrace._first_tensor(
            _invoke_from_trace(connected_gdn, gdn_record_1, gdn_connected_x_suffix_1)
        )

    gdn_suffix_context_2 = GDNTPRAttentionContext(
        prefix_length=prefix_length,
        suffix_length=suffix_length,
        batch_size=1,
        initial_gdn_states={layer_number: prefix_state},
        capture_gdn_final_state=True,
    )
    with use_tpr_attention_context(gdn_suffix_context_2):
        gdn_connected_y_suffix_2 = _SingleBlockTrace._first_tensor(
            _invoke_from_trace(connected_gdn, gdn_record_2, gdn_connected_x_suffix_2)
        )

    _print_local_tensor_comparison(
        "GDN Forward/Prefix leaf1 Native Full vs Stateful Split",
        gdn_native_y1[:prefix_length],
        gdn_connected_y_prefix,
    )
    _print_local_tensor_comparison(
        "GDN Forward/Prefix leaf2 Native Full vs Stateful Split",
        gdn_native_y2[:prefix_length],
        gdn_connected_y_prefix,
    )
    _print_local_tensor_comparison(
        "GDN Forward/Suffix1 Native Full vs Stateful Split",
        gdn_native_y1[prefix_length:],
        gdn_connected_y_suffix_1,
    )
    _print_local_tensor_comparison(
        "GDN Forward/Suffix2 Native Full vs Stateful Split",
        gdn_native_y2[prefix_length:],
        gdn_connected_y_suffix_2,
    )
    print(
        "GDN Backward dY: identical Native loss-derived dY reused for both paths; "
        "shared Prefix dY is the sum of leaf1 and leaf2",
        flush=True,
    )

    gdn_native_gradients = torch.autograd.grad(
        outputs=(gdn_native_y1, gdn_native_y2),
        inputs=(
            gdn_native_x1,
            gdn_native_x2,
            *(parameter for _, parameter in native_gdn_params),
        ),
        grad_outputs=(gdn_dy_1.to(gdn_native_y1.dtype), gdn_dy_2.to(gdn_native_y2.dtype)),
        allow_unused=True,
    )
    gdn_connected_gradients = torch.autograd.grad(
        outputs=(
            gdn_connected_y_prefix,
            gdn_connected_y_suffix_1,
            gdn_connected_y_suffix_2,
        ),
        inputs=(
            gdn_connected_x_prefix,
            gdn_connected_x_suffix_1,
            gdn_connected_x_suffix_2,
            *(parameter for _, parameter in connected_gdn_params),
        ),
        grad_outputs=(
            (gdn_dy_1[:prefix_length] + gdn_dy_2[:prefix_length]).to(gdn_connected_y_prefix.dtype),
            gdn_dy_1[prefix_length:].to(gdn_connected_y_suffix_1.dtype),
            gdn_dy_2[prefix_length:].to(gdn_connected_y_suffix_2.dtype),
        ),
        allow_unused=True,
    )
    gdn_native_dx_1, gdn_native_dx_2 = gdn_native_gradients[:2]
    gdn_connected_dx_prefix, gdn_connected_dx_suffix_1, gdn_connected_dx_suffix_2 = (
        gdn_connected_gradients[:3]
    )
    if any(
        gradient is None
        for gradient in (
            gdn_native_dx_1,
            gdn_native_dx_2,
            gdn_connected_dx_prefix,
            gdn_connected_dx_suffix_1,
            gdn_connected_dx_suffix_2,
        )
    ):
        raise AssertionError("GDN local VJP returned a missing input gradient")
    _print_local_tensor_comparison(
        "GDN Backward/dInput Prefix sum(Native leaf1 + leaf2) vs Connected",
        (gdn_native_dx_1[:prefix_length] + gdn_native_dx_2[:prefix_length]),
        gdn_connected_dx_prefix,
    )
    _print_local_tensor_comparison(
        "GDN Backward/dInput Suffix1 Native vs Connected",
        gdn_native_dx_1[prefix_length:],
        gdn_connected_dx_suffix_1,
    )
    _print_local_tensor_comparison(
        "GDN Backward/dInput Suffix2 Native vs Connected",
        gdn_native_dx_2[prefix_length:],
        gdn_connected_dx_suffix_2,
    )
    gdn_native_parameter_grads, gdn_native_unused = _local_parameter_grad_map(
        native_gdn, gdn_native_gradients[2:]
    )
    gdn_connected_parameter_grads, gdn_connected_unused = _local_parameter_grad_map(
        connected_gdn, gdn_connected_gradients[3:]
    )
    _print_local_parameter_comparison(
        "GDN Backward/dParameter Native Full vs Stateful Split",
        gdn_native_parameter_grads,
        gdn_connected_parameter_grads,
        gdn_native_unused,
        gdn_connected_unused,
    )

    print(
        "\n===== LOCAL FFN: SAME INPUT + SAME dY (NATIVE FULL vs SPLIT SHAPES) =====",
        flush=True,
    )
    native_mlp = native_model.decoder.layers[0].mlp
    connected_mlp = connected_model.decoder.layers[0].mlp
    native_mlp_params = [
        (name, parameter)
        for name, parameter in native_mlp.named_parameters()
        if parameter.requires_grad
    ]
    connected_mlp_params = [
        (name, parameter)
        for name, parameter in connected_mlp.named_parameters()
        if parameter.requires_grad
    ]
    if [name for name, _ in native_mlp_params] != [name for name, _ in connected_mlp_params]:
        raise AssertionError("Native/Connected FFN parameter names differ")

    ffn_record_1 = trace.records[("native_leaf1", "ffn")]
    ffn_record_2 = trace.records[("native_leaf2", "ffn")]
    ffn_input_1 = traced("native_leaf1", "ffn", "input").to(runtime.device)
    ffn_input_2_raw = traced("native_leaf2", "ffn", "input").to(runtime.device)
    ffn_dy_1 = traced("native_leaf1", "ffn", "output_grad").to(runtime.device)
    ffn_dy_2 = traced("native_leaf2", "ffn", "output_grad").to(runtime.device)
    if ffn_input_1.shape[0] != prefix_length + suffix_length:
        raise AssertionError(f"unexpected FFN input shape: {tuple(ffn_input_1.shape)}")
    if ffn_dy_1.shape != ffn_input_1.shape or ffn_dy_2.shape != ffn_input_1.shape:
        raise AssertionError("FFN native dY shapes do not match full-sequence inputs")
    _print_local_tensor_comparison(
        "FFN captured Native Prefix input/leaf1 vs leaf2",
        ffn_input_1[:prefix_length],
        ffn_input_2_raw[:prefix_length],
    )
    ffn_input_2 = torch.cat(
        (ffn_input_1[:prefix_length], ffn_input_2_raw[prefix_length:]), dim=0
    )
    ffn_native_x1 = ffn_input_1.detach().clone().requires_grad_(True)
    ffn_native_x2 = ffn_input_2.detach().clone().requires_grad_(True)
    ffn_native_y1 = _SingleBlockTrace._first_tensor(
        _invoke_from_trace(native_mlp, ffn_record_1, ffn_native_x1)
    )
    ffn_native_y2 = _SingleBlockTrace._first_tensor(
        _invoke_from_trace(native_mlp, ffn_record_2, ffn_native_x2)
    )
    _print_local_tensor_comparison(
        "FFN Native direct replay/leaf1 vs captured full-block output",
        traced("native_leaf1", "ffn", "output"),
        ffn_native_y1,
    )
    _print_local_tensor_comparison(
        "FFN Native direct replay/leaf2 vs captured full-block output",
        traced("native_leaf2", "ffn", "output"),
        ffn_native_y2,
    )

    ffn_connected_x_prefix = ffn_input_1[:prefix_length].detach().clone().requires_grad_(True)
    ffn_connected_x_suffix_1 = ffn_input_1[prefix_length:].detach().clone().requires_grad_(True)
    ffn_connected_x_suffix_2 = ffn_input_2[prefix_length:].detach().clone().requires_grad_(True)
    ffn_connected_y_prefix = _SingleBlockTrace._first_tensor(
        _invoke_from_trace(connected_mlp, ffn_record_1, ffn_connected_x_prefix)
    )
    ffn_connected_y_suffix_1 = _SingleBlockTrace._first_tensor(
        _invoke_from_trace(connected_mlp, ffn_record_1, ffn_connected_x_suffix_1)
    )
    ffn_connected_y_suffix_2 = _SingleBlockTrace._first_tensor(
        _invoke_from_trace(connected_mlp, ffn_record_2, ffn_connected_x_suffix_2)
    )

    _print_local_tensor_comparison(
        "FFN Forward/Prefix leaf1 Native Full vs Split",
        ffn_native_y1[:prefix_length],
        ffn_connected_y_prefix,
    )
    _print_local_tensor_comparison(
        "FFN Forward/Prefix leaf2 Native Full vs Split",
        ffn_native_y2[:prefix_length],
        ffn_connected_y_prefix,
    )
    _print_local_tensor_comparison(
        "FFN Forward/Suffix1 Native Full vs Split",
        ffn_native_y1[prefix_length:],
        ffn_connected_y_suffix_1,
    )
    _print_local_tensor_comparison(
        "FFN Forward/Suffix2 Native Full vs Split",
        ffn_native_y2[prefix_length:],
        ffn_connected_y_suffix_2,
    )
    print(
        "FFN Backward dY: identical Native loss-derived dY reused for both paths; "
        "shared Prefix dY is the sum of leaf1 and leaf2",
        flush=True,
    )

    ffn_native_gradients = torch.autograd.grad(
        outputs=(ffn_native_y1, ffn_native_y2),
        inputs=(
            ffn_native_x1,
            ffn_native_x2,
            *(parameter for _, parameter in native_mlp_params),
        ),
        grad_outputs=(ffn_dy_1.to(ffn_native_y1.dtype), ffn_dy_2.to(ffn_native_y2.dtype)),
        allow_unused=True,
    )
    ffn_connected_gradients = torch.autograd.grad(
        outputs=(
            ffn_connected_y_prefix,
            ffn_connected_y_suffix_1,
            ffn_connected_y_suffix_2,
        ),
        inputs=(
            ffn_connected_x_prefix,
            ffn_connected_x_suffix_1,
            ffn_connected_x_suffix_2,
            *(parameter for _, parameter in connected_mlp_params),
        ),
        grad_outputs=(
            (ffn_dy_1[:prefix_length] + ffn_dy_2[:prefix_length]).to(ffn_connected_y_prefix.dtype),
            ffn_dy_1[prefix_length:].to(ffn_connected_y_suffix_1.dtype),
            ffn_dy_2[prefix_length:].to(ffn_connected_y_suffix_2.dtype),
        ),
        allow_unused=True,
    )
    ffn_native_dx_1, ffn_native_dx_2 = ffn_native_gradients[:2]
    ffn_connected_dx_prefix, ffn_connected_dx_suffix_1, ffn_connected_dx_suffix_2 = (
        ffn_connected_gradients[:3]
    )
    if any(
        gradient is None
        for gradient in (
            ffn_native_dx_1,
            ffn_native_dx_2,
            ffn_connected_dx_prefix,
            ffn_connected_dx_suffix_1,
            ffn_connected_dx_suffix_2,
        )
    ):
        raise AssertionError("FFN local VJP returned a missing input gradient")
    _print_local_tensor_comparison(
        "FFN Backward/dInput Prefix sum(Native leaf1 + leaf2) vs Split",
        (ffn_native_dx_1[:prefix_length] + ffn_native_dx_2[:prefix_length]),
        ffn_connected_dx_prefix,
    )
    _print_local_tensor_comparison(
        "FFN Backward/dInput Suffix1 Native vs Split",
        ffn_native_dx_1[prefix_length:],
        ffn_connected_dx_suffix_1,
    )
    _print_local_tensor_comparison(
        "FFN Backward/dInput Suffix2 Native vs Split",
        ffn_native_dx_2[prefix_length:],
        ffn_connected_dx_suffix_2,
    )
    ffn_native_parameter_grads, ffn_native_unused = _local_parameter_grad_map(
        native_mlp, ffn_native_gradients[2:]
    )
    ffn_connected_parameter_grads, ffn_connected_unused = _local_parameter_grad_map(
        connected_mlp, ffn_connected_gradients[3:]
    )
    _print_local_parameter_comparison(
        "FFN Backward/dParameter Native Full vs Split",
        ffn_native_parameter_grads,
        ffn_connected_parameter_grads,
        ffn_native_unused,
        ffn_connected_unused,
    )

    print(
        "\nLOCAL_GDN_FFN_SAME_INPUT_SAME_DY_COMPLETE "
        "prefix=64 suffix=64 branches=2",
        flush=True,
    )
