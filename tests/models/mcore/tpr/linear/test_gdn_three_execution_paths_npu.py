# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Three-path single-layer GDN execution ablation on Ascend.

Compare, with the same module instance and weights:
  A. Native MindSpeed full sequence (no TPR context).
  B. TPR Stateful full sequence (one call, initial_state=None).
  C. TPR Stateful split sequence (Prefix state -> Suffix).

Both a standalone GDN module and a complete one-layer GDN+FFN+Residual
Transformer block are tested. For each path, report natural-loss gradients
and VJPs using the exact dY produced by Native Full.

Run from the verl repository root::

    torchrun --master_addr=127.0.0.1 --master_port=29575 --nproc_per_node=1 \
      -m pytest -s -v tests/models/mcore/tpr/linear/test_gdn_three_execution_paths_npu.py
"""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

from verl.utils.device import is_torch_npu_available

from ._gdn_npu_test_utils import (
    DTYPE,
    HIDDEN_SIZE,
    VOCAB_SIZE,
    make_qwen35_model,
    process_groups,
    qwen35_config,
)

if not is_torch_npu_available(check_device=True):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)


def _metric(reference, actual):
    reference = reference.detach().double().cpu().reshape(-1)
    actual = actual.detach().double().cpu().reshape(-1)
    if reference.shape != actual.shape:
        raise AssertionError(
            f"shape mismatch: {tuple(reference.shape)} vs {tuple(actual.shape)}"
        )
    difference = actual - reference
    ref_norm = torch.linalg.vector_norm(reference)
    actual_norm = torch.linalg.vector_norm(actual)
    diff_norm = torch.linalg.vector_norm(difference)
    relative_l2 = (diff_norm / ref_norm.clamp_min(1e-30)).item()
    if ref_norm.item() == 0.0 and actual_norm.item() == 0.0:
        cosine = 1.0
    else:
        cosine = (
            torch.dot(reference, actual)
            / (ref_norm * actual_norm).clamp_min(1e-30)
        ).clamp(-1.0, 1.0).item()
    norm_ratio = (actual_norm / ref_norm.clamp_min(1e-30)).item()
    return {
        "relative_l2": relative_l2,
        "cosine": cosine,
        "norm_ratio": norm_ratio,
        "max_abs": difference.abs().max().item() if difference.numel() else 0.0,
    }


def _print_tensor_pair(label, reference, actual):
    metrics = _metric(reference, actual)
    print(
        f"{label} relative_l2={metrics['relative_l2']:.9e} "
        f"cosine={metrics['cosine']:.9f} "
        f"norm_ratio={metrics['norm_ratio']:.9f} "
        f"max_abs={metrics['max_abs']:.9e}",
        flush=True,
    )


def _gradient_map_metrics(reference, actual):
    if reference.keys() != actual.keys():
        raise AssertionError(
            f"gradient keys differ: missing={reference.keys() - actual.keys()}, "
            f"unexpected={actual.keys() - reference.keys()}"
        )
    ref_sq = 0.0
    actual_sq = 0.0
    diff_sq = 0.0
    dot = 0.0
    worst_name = None
    worst_relative = -1.0
    for name in reference:
        ref = reference[name].detach().double().cpu()
        got = actual[name].detach().double().cpu()
        if ref.shape != got.shape:
            raise AssertionError(f"{name}: gradient shape mismatch")
        ref_sq += torch.sum(ref * ref).item()
        actual_sq += torch.sum(got * got).item()
        diff_sq += torch.sum((got - ref) ** 2).item()
        dot += torch.sum(ref * got).item()
        local = (
            torch.linalg.vector_norm(got - ref)
            / torch.linalg.vector_norm(ref).clamp_min(1e-30)
        ).item()
        if local > worst_relative:
            worst_relative = local
            worst_name = name
    ref_norm = ref_sq ** 0.5
    actual_norm = actual_sq ** 0.5
    cosine = (
        1.0
        if ref_norm == 0.0 and actual_norm == 0.0
        else dot / max(ref_norm * actual_norm, 1e-30)
    )
    return {
        "relative_l2": diff_sq ** 0.5 / max(ref_norm, 1e-30),
        "cosine": max(-1.0, min(1.0, cosine)),
        "norm_ratio": actual_norm / max(ref_norm, 1e-30),
        "worst_name": worst_name,
        "worst_relative_l2": worst_relative,
    }


def _print_gradient_pair(label, reference, actual):
    metrics = _gradient_map_metrics(reference, actual)
    print(
        f"{label} tensors={len(reference)} "
        f"relative_l2={metrics['relative_l2']:.9e} "
        f"cosine={metrics['cosine']:.9f} "
        f"norm_ratio={metrics['norm_ratio']:.9f} "
        f"worst={metrics['worst_name']}:{metrics['worst_relative_l2']:.9e}",
        flush=True,
    )


def _seed_model_parallel(seed: int):
    """Reset both the default generator and Megatron model-parallel RNG tracker."""
    torch.manual_seed(seed)
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(seed)


def _make_standalone_gdn(runtime):
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.ssm.gated_delta_net import GatedDeltaNetSubmodules

    from verl.experimental.tpr.gdn.model import TPRGatedDeltaNet

    config = qwen35_config(cp_size=1)
    backend = LocalSpecProvider()
    submodules = GatedDeltaNetSubmodules(
        in_proj=backend.column_parallel_linear(),
        out_norm=backend.layer_norm(rms_norm=True, for_qk=False),
        out_proj=backend.row_parallel_linear(),
    )
    module = TPRGatedDeltaNet(
        config,
        submodules=submodules,
        layer_number=1,
        bias=False,
        conv_bias=False,
        conv_init=0.1,
        use_qk_l2norm=True,
        A_init_range=(1, 16),
        pg_collection=process_groups(runtime, cp_size=1),
    )
    return module.to(device=runtime.device, dtype=DTYPE).train()


def _stateful_gdn_call(module, hidden_states, *, prefix_length, initial_state=None):
    from verl.experimental.tpr.gdn.context import (
        GDNTPRAttentionContext,
        use_tpr_attention_context,
    )

    initial_states = (
        {}
        if initial_state is None
        else {module.layer_number: initial_state}
    )
    context = GDNTPRAttentionContext(
        prefix_length=prefix_length,
        suffix_length=hidden_states.shape[0],
        batch_size=hidden_states.shape[1],
        initial_gdn_states=initial_states,
        capture_gdn_final_state=True,
    )
    with use_tpr_attention_context(context):
        output, output_bias = module(hidden_states, attention_mask=None)
    if output_bias is not None:
        raise AssertionError("bias-free GDN unexpectedly returned output bias")
    context.assert_new_gdn_layers((module.layer_number,))
    return output, context.new_gdn_states[module.layer_number]


def _run_standalone_gdn_path(module, base_input, mode, split_at):
    if mode == "native_full":
        hidden = base_input.detach().clone().requires_grad_(True)
        output, output_bias = module(hidden, attention_mask=None)
        if output_bias is not None:
            raise AssertionError("native GDN unexpectedly returned output bias")
        return output, [hidden], None

    if mode == "stateful_full":
        hidden = base_input.detach().clone().requires_grad_(True)
        output, final_state = _stateful_gdn_call(
            module, hidden, prefix_length=0
        )
        return output, [hidden], final_state

    if mode == "stateful_split":
        prefix = base_input[:split_at].detach().clone().requires_grad_(True)
        suffix = base_input[split_at:].detach().clone().requires_grad_(True)
        prefix_output, prefix_state = _stateful_gdn_call(
            module, prefix, prefix_length=0
        )
        suffix_output, final_state = _stateful_gdn_call(
            module,
            suffix,
            prefix_length=split_at,
            initial_state=prefix_state,
        )
        return torch.cat((prefix_output, suffix_output), dim=0), [prefix, suffix], final_state

    raise ValueError(f"unknown GDN execution mode: {mode}")


def _evaluate_standalone_gdn_path(
    module,
    output,
    input_leaves,
    target,
    native_dy,
    *,
    is_native,
):
    loss = F.mse_loss(output.float(), target.float(), reduction="mean")
    parameters = [
        (name, parameter)
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    ]
    targets = [*input_leaves, *(parameter for _, parameter in parameters)]

    if is_native:
        native_dy = torch.autograd.grad(loss, output, retain_graph=True)[0].detach()
        natural = torch.autograd.grad(
            loss, targets, allow_unused=True, retain_graph=False
        )
        fixed = natural
    else:
        natural = torch.autograd.grad(
            loss, targets, allow_unused=True, retain_graph=True
        )
        fixed = torch.autograd.grad(
            output,
            targets,
            grad_outputs=native_dy,
            allow_unused=True,
            retain_graph=False,
        )

    input_count = len(input_leaves)

    def combine_input_grads(grads):
        values = [
            torch.zeros_like(leaf) if grad is None else grad.detach()
            for leaf, grad in zip(input_leaves, grads[:input_count], strict=True)
        ]
        return torch.cat(values, dim=0) if len(values) > 1 else values[0]

    def parameter_map(grads):
        result = {}
        unused = []
        for (name, parameter), grad in zip(parameters, grads[input_count:], strict=True):
            if grad is None:
                unused.append(name)
                result[name] = torch.zeros_like(parameter.detach()).cpu()
            else:
                result[name] = grad.detach().cpu().clone()
        return result, unused

    natural_parameters, natural_unused = parameter_map(natural)
    fixed_parameters, fixed_unused = parameter_map(fixed)
    state = None
    return {
        "loss": loss.detach().cpu(),
        "output": output.detach().cpu().clone(),
        "natural_input_grad": combine_input_grads(natural).cpu().clone(),
        "fixed_input_grad": combine_input_grads(fixed).cpu().clone(),
        "natural_parameter_grads": natural_parameters,
        "fixed_parameter_grads": fixed_parameters,
        "natural_unused": natural_unused,
        "fixed_unused": fixed_unused,
        "native_dy": native_dy,
    }


def _state_snapshot(state):
    if state is None:
        return None
    return {
        "conv": state.conv_state.detach().cpu().clone(),
        "recurrent": state.recurrent_state.detach().cpu().clone(),
    }


def test_single_pure_gdn_three_execution_paths(runtime):
    """Native Full vs Stateful Full vs Stateful Split for a standalone GDN."""
    _seed_model_parallel(356001)
    module = _make_standalone_gdn(runtime)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(356002)
    base_input = torch.randn(
        (128, 1, HIDDEN_SIZE), generator=generator, dtype=torch.float32
    ).to(device=runtime.device, dtype=DTYPE)
    target = torch.randn(
        (128, 1, HIDDEN_SIZE), generator=generator, dtype=torch.float32
    ).to(device=runtime.device, dtype=DTYPE)

    print("\n===== PURE GDN: THREE EXECUTION PATHS =====", flush=True)
    results = {}
    states = {}
    native_dy = None
    for mode in ("native_full", "stateful_full", "stateful_split"):
        module.zero_grad(set_to_none=True)
        output, input_leaves, final_state = _run_standalone_gdn_path(
            module, base_input, mode, split_at=64
        )
        state_snapshot = _state_snapshot(final_state)
        result = _evaluate_standalone_gdn_path(
            module,
            output,
            input_leaves,
            target,
            native_dy,
            is_native=(mode == "native_full"),
        )
        if mode == "native_full":
            native_dy = result["native_dy"]
        result.pop("native_dy")
        results[mode] = result
        states[mode] = state_snapshot
        print(
            f"{mode}/loss={result['loss'].item():.9f}",
            flush=True,
        )
        if result["natural_unused"] or result["fixed_unused"]:
            print(
                f"{mode}/unused_parameters natural={result['natural_unused']} "
                f"fixed_dY={result['fixed_unused']}",
                flush=True,
            )
        del output, input_leaves, final_state
        if hasattr(torch.npu, "empty_cache"):
            torch.npu.empty_cache()

    pairs = (
        ("Native Full vs Stateful Full", "native_full", "stateful_full"),
        ("Stateful Full vs Stateful Split", "stateful_full", "stateful_split"),
        ("Native Full vs Stateful Split", "native_full", "stateful_split"),
    )
    for label, reference_name, actual_name in pairs:
        reference, actual = results[reference_name], results[actual_name]
        print(f"\n===== {label} =====", flush=True)
        _print_tensor_pair(
            f"{label}/forward_output", reference["output"], actual["output"]
        )
        print(
            f"{label}/loss_abs_diff="
            f"{abs((actual['loss'] - reference['loss']).item()):.9e}",
            flush=True,
        )
        _print_tensor_pair(
            f"{label}/natural_dInput",
            reference["natural_input_grad"],
            actual["natural_input_grad"],
        )
        _print_tensor_pair(
            f"{label}/fixed_dY_dInput",
            reference["fixed_input_grad"],
            actual["fixed_input_grad"],
        )
        _print_gradient_pair(
            f"{label}/natural_dParameter",
            reference["natural_parameter_grads"],
            actual["natural_parameter_grads"],
        )
        _print_gradient_pair(
            f"{label}/fixed_dY_dParameter",
            reference["fixed_parameter_grads"],
            actual["fixed_parameter_grads"],
        )
        if reference_name != "native_full" and actual_name != "native_full":
            for state_name in ("conv", "recurrent"):
                _print_tensor_pair(
                    f"{label}/final_{state_name}_state",
                    states[reference_name][state_name],
                    states[actual_name][state_name],
                )

    print(
        "PURE_GDN_THREE_EXECUTION_PATHS_COMPLETE "
        "sequence=128 prefix=64 suffix=64",
        flush=True,
    )


class _ThreePathTrace:
    """Capture first tensor input/output for one GDN block, GDN and FFN."""

    def __init__(self, model):
        self.records = {}
        self.active_tag = None
        self.handles = []
        layer = model.decoder.layers[0]
        for component, module in (
            ("block", layer),
            ("gdn", layer.self_attention),
            ("ffn", layer.mlp),
        ):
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
                found = cls._first_tensor(item)
                if found is not None:
                    return found
        if isinstance(value, (tuple, list)):
            for item in value:
                found = cls._first_tensor(item)
                if found is not None:
                    return found
        return None

    def _make_hook(self, component):
        def hook(module, inputs, kwargs, output):
            if self.active_tag is None:
                return
            input_tensor = self._first_tensor(inputs)
            if input_tensor is None and "hidden_states" in kwargs:
                input_tensor = self._first_tensor(kwargs["hidden_states"])
            if input_tensor is None:
                input_tensor = self._first_tensor(kwargs)
            output_tensor = self._first_tensor(output)
            if input_tensor is None or output_tensor is None:
                raise RuntimeError(
                    f"cannot trace {component}: positional={len(inputs)}, "
                    f"keyword={tuple(kwargs)}"
                )
            key = (self.active_tag, component)
            if key in self.records:
                raise RuntimeError(f"duplicate trace record: {key}")
            self.records[key] = {
                "input": input_tensor,
                "output": output_tensor,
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

    def drop(self, tags):
        for tag in tags:
            for component in ("block", "gdn", "ffn"):
                self.records.pop((tag, component), None)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _collect_block_path_gradients(
    *,
    loss,
    logits,
    trace,
    tags,
    layer,
    native_dy=None,
    is_native=False,
):
    selected = {
        key: record
        for key, record in trace.records.items()
        if key[0] in tags
    }
    if len(selected) != len(tags) * 3:
        raise AssertionError(
            f"missing block trace records for {tags}: got {tuple(selected)}"
        )

    tensor_by_id = {}
    for record in selected.values():
        for field in ("input", "output"):
            tensor = record[field]
            if tensor.requires_grad:
                tensor_by_id.setdefault(id(tensor), tensor)
    parameters = [
        (name, parameter)
        for name, parameter in layer.named_parameters()
        if parameter.requires_grad
    ]
    target_tensors = [
        *tensor_by_id.values(),
        *(parameter for _, parameter in parameters),
    ]

    if is_native:
        native_dy = torch.autograd.grad(
            loss, logits, retain_graph=True
        )[0].detach()
        natural = torch.autograd.grad(
            loss, target_tensors, allow_unused=True, retain_graph=False
        )
        fixed = natural
    else:
        natural = torch.autograd.grad(
            loss, target_tensors, allow_unused=True, retain_graph=True
        )
        fixed = torch.autograd.grad(
            logits,
            target_tensors,
            grad_outputs=native_dy,
            allow_unused=True,
            retain_graph=False,
        )

    gradient_by_id_natural = {
        id(tensor): grad
        for tensor, grad in zip(target_tensors, natural, strict=True)
        if id(tensor) in tensor_by_id
    }
    gradient_by_id_fixed = {
        id(tensor): grad
        for tensor, grad in zip(target_tensors, fixed, strict=True)
        if id(tensor) in tensor_by_id
    }

    trace_snapshot = {}
    for key, record in selected.items():
        trace_snapshot[key] = {}
        for field in ("input", "output"):
            tensor = record[field]
            trace_snapshot[key][field] = tensor.detach().cpu().clone()
            grad_natural = gradient_by_id_natural.get(id(tensor))
            grad_fixed = gradient_by_id_fixed.get(id(tensor))
            trace_snapshot[key][f"{field}_natural_grad"] = (
                None if grad_natural is None else grad_natural.detach().cpu().clone()
            )
            trace_snapshot[key][f"{field}_fixed_grad"] = (
                None if grad_fixed is None else grad_fixed.detach().cpu().clone()
            )

    parameter_offset = len(tensor_by_id)
    natural_parameter_grads = {}
    fixed_parameter_grads = {}
    natural_unused = []
    fixed_unused = []
    for index, (name, parameter) in enumerate(parameters):
        natural_grad = natural[parameter_offset + index]
        fixed_grad = fixed[parameter_offset + index]
        if natural_grad is None:
            natural_unused.append(name)
            natural_parameter_grads[name] = torch.zeros_like(parameter.detach()).cpu()
        else:
            natural_parameter_grads[name] = natural_grad.detach().cpu().clone()
        if fixed_grad is None:
            fixed_unused.append(name)
            fixed_parameter_grads[name] = torch.zeros_like(parameter.detach()).cpu()
        else:
            fixed_parameter_grads[name] = fixed_grad.detach().cpu().clone()

    return {
        "trace": trace_snapshot,
        "natural_parameter_grads": natural_parameter_grads,
        "fixed_parameter_grads": fixed_parameter_grads,
        "natural_unused": natural_unused,
        "fixed_unused": fixed_unused,
        "native_dy": native_dy,
    }


def _block_trace_tensor(result, mode, component, field):
    if mode == "stateful_split":
        first = result["trace"][("split_prefix", component)][field]
        second = result["trace"][("split_suffix", component)][field]
        if first is None or second is None:
            return None
        return torch.cat((first, second), dim=0)
    tag = "native_full" if mode == "native_full" else "stateful_full"
    return result["trace"][(tag, component)][field]


def _block_parameter_group(parameter_map, group):
    if group == "all":
        return parameter_map
    if group == "gdn":
        prefix = "self_attention."
    elif group == "ffn":
        prefix = "mlp."
    else:
        return {
            name: value
            for name, value in parameter_map.items()
            if not name.startswith(("self_attention.", "mlp."))
        }
    return {
        name: value
        for name, value in parameter_map.items()
        if name.startswith(prefix)
    }


def _run_model_segment(model, segment, *, trace, trace_tag, initial_gdn_states):
    from verl.experimental.tpr.gdn.context import (
        GDNTPRAttentionContext,
        use_tpr_attention_context,
    )
    from verl.workers.engine.megatron.tpr.executor import build_suffix_rotary_pos_emb

    device = next(model.parameters()).device
    input_ids = segment.token_ids.to(device=device).unsqueeze(0)
    position_ids = (
        torch.arange(segment.length, device=device, dtype=torch.long)
        .add(segment.position_start)
        .unsqueeze(0)
    )
    context = GDNTPRAttentionContext(
        prefix_length=segment.prefix_length,
        suffix_length=segment.length,
        batch_size=1,
        past_key_values={},
        suffix_rotary_pos_emb=build_suffix_rotary_pos_emb(
            model.rotary_pos_emb,
            prefix_length=segment.position_start,
            suffix_length=segment.length,
        ),
        compact_new_kv=False,
        initial_gdn_states=initial_gdn_states,
        capture_gdn_final_state=True,
    )
    with trace.capture(trace_tag), use_tpr_attention_context(context):
        logits = model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=None,
        )
    context.assert_new_gdn_layers((1,))
    return context, logits


def _run_block_path(model, tokens, mode, trace):
    from verl.workers.engine.megatron.tpr.tree import SegmentSpec

    device = next(model.parameters()).device
    full_tokens = tokens.to(device)
    if mode == "native_full":
        positions = torch.arange(
            full_tokens.numel(), device=device, dtype=torch.long
        ).unsqueeze(0)
        with trace.capture("native_full"):
            logits = model(
                input_ids=full_tokens.unsqueeze(0),
                position_ids=positions,
                attention_mask=None,
            )
        return logits, ["native_full"], None

    # SegmentSpec stores the original CPU token IDs; the segment runner
    # moves them to the active NPU before model execution.
    prefix_tokens = tokens[:64]
    suffix_tokens = tokens[64:]
    prefix_segment = SegmentSpec(0, None, prefix_tokens, 0, 0)
    suffix_segment = SegmentSpec(1, 0, suffix_tokens, 64, 64)

    if mode == "stateful_full":
        full_segment = SegmentSpec(2, None, tokens, 0, 0)
        context, logits = _run_model_segment(
            model,
            full_segment,
            initial_gdn_states={},
            trace=trace,
            trace_tag="stateful_full",
        )
        context.assert_new_gdn_layers((1,))
        return logits, ["stateful_full"], context.new_gdn_states[1]

    if mode == "stateful_split":
        prefix_context, prefix_logits = _run_model_segment(
            model,
            prefix_segment,
            initial_gdn_states={},
            trace=trace,
            trace_tag="split_prefix",
        )
        prefix_context.assert_new_gdn_layers((1,))
        suffix_context, suffix_logits = _run_model_segment(
            model,
            suffix_segment,
            initial_gdn_states=dict(prefix_context.new_gdn_states),
            trace=trace,
            trace_tag="split_suffix",
        )
        suffix_context.assert_new_gdn_layers((1,))
        return (
            torch.cat((prefix_logits, suffix_logits), dim=1),
            ["split_prefix", "split_suffix"],
            suffix_context.new_gdn_states[1],
        )

    raise ValueError(f"unknown block execution mode: {mode}")


def _evaluate_block_path(
    *,
    logits,
    tokens,
    trace,
    tags,
    layer,
    native_dy=None,
    is_native=False,
):
    targets = tokens[1:].to(logits.device)
    token_losses = F.cross_entropy(
        logits[0, :-1].float(), targets, reduction="none"
    )
    loss = token_losses.mean()
    logprobs = -token_losses.detach().cpu()
    result = _collect_block_path_gradients(
        loss=loss,
        logits=logits,
        trace=trace,
        tags=tags,
        layer=layer,
        native_dy=native_dy,
        is_native=is_native,
    )
    result["loss"] = loss.detach().cpu()
    result["logprobs"] = logprobs
    return result


def test_single_gdn_ffn_residual_three_execution_paths(runtime):
    """Compare Native Full, Stateful Full and Stateful Split for one full block."""
    _seed_model_parallel(357001)
    model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=True,
        num_layers=1,
        attention_pattern=(1,),
    )
    model.train()
    assert model.config.num_layers == 1
    assert model.config.attention_dropout == model.config.hidden_dropout == 0
    from verl.experimental.tpr.gdn.model import TPRGatedDeltaNet

    layer = model.decoder.layers[0]
    assert isinstance(layer.self_attention, TPRGatedDeltaNet)
    trace = _ThreePathTrace(model)

    prefix_tokens = (
        torch.arange(64, dtype=torch.long) * 17 + 23
    ) % VOCAB_SIZE
    suffix_tokens = (
        torch.arange(64, dtype=torch.long) * 19 + 101
    ) % VOCAB_SIZE
    tokens = torch.cat((prefix_tokens, suffix_tokens))
    results = {}
    native_dy = None
    states = {}

    try:
        print(
            "\n===== GDN + FFN + RESIDUAL BLOCK: THREE EXECUTION PATHS =====",
            flush=True,
        )
        for mode in ("native_full", "stateful_full", "stateful_split"):
            logits, tags, final_state = _run_block_path(model, tokens, mode, trace)
            state_snapshot = (
                None
                if final_state is None
                else {
                    "conv": final_state.conv_state.detach().cpu().clone(),
                    "recurrent": final_state.recurrent_state.detach().cpu().clone(),
                }
            )
            result = _evaluate_block_path(
                logits=logits,
                tokens=tokens,
                trace=trace,
                tags=tags,
                layer=layer,
                native_dy=native_dy,
                is_native=(mode == "native_full"),
            )
            if mode == "native_full":
                native_dy = result["native_dy"]
            result.pop("native_dy")
            results[mode] = result
            states[mode] = state_snapshot
            print(
                f"{mode}/loss={result['loss'].item():.9f}",
                flush=True,
            )
            if result["natural_unused"] or result["fixed_unused"]:
                print(
                    f"{mode}/unused_parameters natural={result['natural_unused']} "
                    f"fixed_dY={result['fixed_unused']}",
                    flush=True,
                )
            trace.drop(tags)
            del logits, final_state
            if hasattr(torch.npu, "empty_cache"):
                torch.npu.empty_cache()
    finally:
        trace.close()

    pairs = (
        ("Native Full vs Stateful Full", "native_full", "stateful_full"),
        ("Stateful Full vs Stateful Split", "stateful_full", "stateful_split"),
        ("Native Full vs Stateful Split", "native_full", "stateful_split"),
    )
    for label, reference_name, actual_name in pairs:
        reference = results[reference_name]
        actual = results[actual_name]
        print(f"\n===== {label} =====", flush=True)
        print(
            f"{label}/loss_abs_diff="
            f"{abs((actual['loss'] - reference['loss']).item()):.9e}",
            flush=True,
        )
        _print_tensor_pair(
            f"{label}/target_logprob",
            reference["logprobs"],
            actual["logprobs"],
        )
        for component in ("block", "gdn", "ffn"):
            for field in ("input", "output"):
                ref_value = _block_trace_tensor(
                    reference, reference_name, component, field
                )
                got_value = _block_trace_tensor(
                    actual, actual_name, component, field
                )
                _print_tensor_pair(
                    f"{label}/{component}/{field}/forward",
                    ref_value,
                    got_value,
                )
                for grad_kind in ("natural_grad", "fixed_grad"):
                    ref_grad = _block_trace_tensor(
                        reference,
                        reference_name,
                        component,
                        f"{field}_{grad_kind}",
                    )
                    got_grad = _block_trace_tensor(
                        actual,
                        actual_name,
                        component,
                        f"{field}_{grad_kind}",
                    )
                    if ref_grad is None or got_grad is None:
                        print(
                            f"{label}/{component}/{field}/{grad_kind}=missing",
                            flush=True,
                        )
                    else:
                        _print_tensor_pair(
                            f"{label}/{component}/{field}/{grad_kind}",
                            ref_grad,
                            got_grad,
                        )

        for grad_kind in ("natural_parameter_grads", "fixed_parameter_grads"):
            for group in ("gdn", "ffn", "other", "all"):
                ref_group = _block_parameter_group(reference[grad_kind], group)
                got_group = _block_parameter_group(actual[grad_kind], group)
                if ref_group:
                    _print_gradient_pair(
                        f"{label}/{grad_kind}/{group}",
                        ref_group,
                        got_group,
                    )
        if reference_name != "native_full" and actual_name != "native_full":
            for state_name in ("conv", "recurrent"):
                _print_tensor_pair(
                    f"{label}/final_{state_name}_state",
                    states[reference_name][state_name],
                    states[actual_name][state_name],
                )

    print(
        "GDN_FFN_RESIDUAL_THREE_EXECUTION_PATHS_COMPLETE "
        "sequence=128 prefix=64 suffix=64",
        flush=True,
    )
