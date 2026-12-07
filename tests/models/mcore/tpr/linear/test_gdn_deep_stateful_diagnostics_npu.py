# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Deep pure-GDN Stateful Full / Split diagnostics (CP1, 64+64 tokens).

1. Per-layer boundary adjoints: actual connected Split vs an independent
   CPU FP32 reference, and Full's mathematically reconstructed cut adjoint.
2. Layers 4/5: actual trace plus isolated GDN, FFN and complete-block VJPs
   with identical Full-captured inputs and local output cotangents.
3. Depth: first four layers of the 24-layer model vs a four-layer model
   with exactly copied weights; natural CE and fixed layer-4 cotangents.

No native GDN or FLA-NPU dispatch is required. No production code changes.
These are diagnostics, not numerical correctness acceptance gates.
"""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from verl.utils.device import is_torch_npu_available
from ._gdn_npu_test_utils import assert_attention_pattern, make_qwen35_model
from .test_gdn_execution_matrix_npu import (
    PREFIX_LENGTH,
    _first_tensor,
    _make_tokens,
    _print_gradient_pair,
    _print_tensor_pair,
    _run_stateful_segment,
    _seed_model_parallel,
)

if not is_torch_npu_available(check_device=True):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)

SEED = 360425  # same initialization as the existing 24-layer pure-GDN test


def _cpu(tensor):
    return tensor.detach().cpu().clone()


def _check_tensor(tensor, label):
    if tensor is None:
        raise AssertionError(f"{label}: missing tensor or gradient")
    if not torch.isfinite(tensor).all().item():
        raise AssertionError(f"{label}: NaN/Inf")
    return tensor


def _model(runtime, depth):
    _seed_model_parallel(SEED)
    pattern = (1,) * depth
    model = make_qwen35_model(
        runtime, cp_size=1, tpr=True, num_layers=depth, attention_pattern=pattern,
    )
    gdn, fa = assert_attention_pattern(model, pattern)
    assert not fa and len(gdn) == depth
    assert tuple(layer.self_attention.layer_number for layer in gdn) == tuple(
        range(1, depth + 1)
    )
    assert model.config.attention_dropout == model.config.hidden_dropout == 0
    return model


class _FocusedTrace:
    """Capture actual inputs and outputs of selected layers; no graph changes."""

    def __init__(self, model, layers=()):
        self.tag = None
        self.records = {}
        self.handles = []
        for number in layers:
            layer = model.decoder.layers[number - 1]
            for name, module in (
                ("block", layer), ("gdn", layer.self_attention), ("ffn", layer.mlp)
            ):
                self.handles.append(module.register_forward_hook(
                    self._hook(number, name), with_kwargs=True,
                ))

    def _hook(self, number, name):
        def hook(module, args, kwargs, output):
            if self.tag is None:
                return
            x = kwargs.get("hidden_states")
            if x is None:
                x = _first_tensor(args)
            if x is None:
                x = _first_tensor(kwargs)
            y = _first_tensor(output)
            if x is None or y is None:
                raise AssertionError(f"missing trace layer={number}/{name}")
            key = (self.tag, number, name)
            if key in self.records:
                raise AssertionError(f"duplicate trace {key}")
            self.records[key] = (x, y)
        return hook

    @contextmanager
    def capture(self, tag):
        old = self.tag
        self.tag = tag
        try:
            yield
        finally:
            self.tag = old

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _segment(model, tokens, trace, *, tag, prefix_length=0, states=None):
    return _run_stateful_segment(
        model, tokens, tag=tag, position_start=prefix_length,
        prefix_length=prefix_length, past_key_values={},
        initial_gdn_states={} if states is None else states,
        gdn_layer_numbers=tuple(range(1, len(model.decoder.layers) + 1)),
        fa_layer_numbers=(), trace=trace,
    )


def _forward(model, tokens, mode, trace):
    if mode == "full":
        context, logits = _segment(model, tokens, trace, tag="full")
        return logits, ("full",), None, context
    if mode != "split":
        raise ValueError(mode)
    prefix, y_p = _segment(model, tokens[:PREFIX_LENGTH], trace, tag="prefix")
    suffix, y_s = _segment(
        model, tokens[PREFIX_LENGTH:], trace, tag="suffix",
        prefix_length=PREFIX_LENGTH, states=dict(prefix.new_gdn_states),
    )
    return torch.cat((y_p, y_s), dim=1), ("prefix", "suffix"), prefix, suffix


def _loss(logits, tokens):
    return F.cross_entropy(logits[0, :-1].float(), tokens[1:].to(logits.device))


def _logit_dy(logits, tokens):
    return torch.autograd.grad(_loss(logits, tokens), logits, retain_graph=True)[0].detach()


def _cat(values, dim=0):
    return values[0] if len(values) == 1 else torch.cat(tuple(values), dim=dim)


def _trace_values(trace, tags, layer, component, index):
    return tuple(trace.records[(tag, layer, component)][index] for tag in tags)


def _named_parameters(module):
    return [(name, value) for name, value in module.named_parameters() if value.requires_grad]


def _grad_map(named, values, label):
    result = {}
    for (name, _), value in zip(named, values, strict=True):
        result[name] = _cpu(_check_tensor(value, f"{label}/{name}"))
    return result


def _print_state_pair(label, reference, actual):
    _check_tensor(reference, f"{label}/reference")
    _check_tensor(actual, f"{label}/actual")
    _print_tensor_pair(label, reference, actual)
    print(
        f"{label}/norms ref_norm={reference.float().norm().item():.9e} "
        f"actual_norm={actual.float().norm().item():.9e}",
        flush=True,
    )


@contextmanager
def _cpu_reference_threads():
    # Small batched matrix-vector products are much faster with few CPU threads.
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    try:
        yield
    finally:
        torch.set_num_threads(previous)


# ----- Experiment 1: true boundary adjoints -----

@contextmanager
def _capture_primitives(trace):
    """Observe the production CP1 seam with its original kernels unchanged."""
    import verl.experimental.tpr.gdn.model as seam

    records = {}
    counters = {}
    original_conv = seam._stage1_causal_conv1d
    original_gdr = seam._stage1_gated_delta_rule

    def store(kind, record):
        key = (trace.tag, kind)
        number = counters.get(key, 0) + 1
        counters[key] = number
        records[(trace.tag, number, kind)] = record

    def conv(x, weight, bias, **kwargs):
        output, state = original_conv(x, weight, bias, **kwargs)
        store("conv", {
            "x": x, "weight": weight, "bias": bias,
            "activation": kwargs["activation"],
            "h0": kwargs["initial_state"], "output": output, "state": state,
        })
        return output, state

    def gdr(q, k, v, **kwargs):
        output, state = original_gdr(q, k, v, **kwargs)
        store("gdr", {
            "q": q, "k": k, "v": v, "g": kwargs["g"], "beta": kwargs["beta"],
            "h0": kwargs["initial_state"], "output": output, "state": state,
        })
        return output, state

    with patch.object(seam, "_stage1_causal_conv1d", conv), patch.object(
        seam, "_stage1_gated_delta_rule", gdr
    ):
        yield records


@torch.no_grad()
def _conv_cut_adjoint(x, weight, bias, h0, dy, activation):
    """FP32 CPU dh0; x=[B,T,D], weight=[D,W], h0=[B,D,W].

    Only the last W-1 history slots influence the next convolution.
    The suffix final state is not consumed by the loss in this experiment.
    """
    x, weight, h0, dy = (t.detach().float().cpu() for t in (x, weight, h0, dy))
    bias = None if bias is None else bias.detach().float().cpu()
    width = weight.shape[1]
    assert h0.shape == (x.shape[0], x.shape[2], width)
    length = min(width - 1, x.shape[1])
    # Reconstruct preactivation only for tokens that depend on history.
    z = torch.zeros_like(x[:, :length])
    for t in range(length):
        for w in range(width):
            p = t + w - width + 1
            sample = x[:, p] if p >= 0 else h0[:, :, width + p]
            z[:, t] += sample * weight[:, w]
    if bias is not None:
        z += bias
    dz = dy[:, :length].clone()
    if activation in ("silu", "swish"):
        s = z.sigmoid()
        dz *= s * (1 + z * (1 - s))
    elif activation is not None:
        raise AssertionError(f"unexpected Conv activation: {activation}")
    result = torch.zeros_like(h0)
    for j in range(1, width):
        for t in range(min(j, length)):
            result[:, :, j] += dz[:, t] * weight[:, j - 1 - t]
    return result


@torch.no_grad()
def _gdr_cut_adjoint(q, k, g, beta, dy):
    """Independent FP32 reverse token recurrence, no Triton/custom backward.

    S_t = exp(g_t) S_(t-1) + beta_t k_t
          (v_t - k_t^T exp(g_t) S_(t-1))^T
    o_t = scale q_t^T S_t.
    Thus dS_(t-1) = exp(g_t) (I-beta_t k_t k_t^T)
                  (dS_t + scale q_t dO_t^T).
    Only dO and q/k/g/beta are needed for this linear state adjoint.
    """
    q, k, g, beta, dy = (t.detach().float().cpu() for t in (q, k, g, beta, dy))
    assert q.shape == k.shape and g.shape == beta.shape == q.shape[:3]
    assert dy.shape[:3] == q.shape[:3]
    b, t, h, kd = q.shape
    vd = dy.shape[-1]
    scale = kd ** -0.5
    adjoint = torch.zeros((b, h, kd, vd), dtype=torch.float32)
    for i in range(t - 1, -1, -1):
        qi = q[:, i] * scale
        ki = k[:, i]
        adjoint = adjoint + qi.unsqueeze(-1) * dy[:, i].unsqueeze(-2)
        projected = torch.matmul(ki.unsqueeze(-2), adjoint).squeeze(-2)
        adjoint = (
            adjoint - beta[:, i, :, None, None] * ki.unsqueeze(-1) * projected.unsqueeze(-2)
        ) * g[:, i, :, None, None].exp()
    return adjoint


def _check_oracle_contract():
    import inspect
    from mindspeed_ops.api.triton.chunk_gated_delta_rule import chunk_gated_delta_rule

    signature = inspect.signature(chunk_gated_delta_rule)
    # Our CP1 seam does not override either of these defaults.
    assert signature.parameters["scale"].default is None
    assert signature.parameters["use_qk_l2norm_in_kernel"].default is False


def _boundary_run(model, tokens, mode, full_dy=None):
    trace = _FocusedTrace(model)
    try:
        with _capture_primitives(trace) as records:
            logits, tags, prefix, _ = _forward(model, tokens, mode, trace)
        depth = len(model.decoder.layers)
        expected = {
            (tag, layer, kind)
            for tag in tags for layer in range(1, depth + 1) for kind in ("conv", "gdr")
        }
        if set(records) != expected:
            raise AssertionError("unexpected primitive call count/order")
        tag = "full" if mode == "full" else "suffix"
        active = {
            (i, kind): records[(tag, i, kind)]
            for i in range(1, depth + 1) for kind in ("conv", "gdr")
        }
        # Check actual call-to-layer mapping via the returned state object.
        if prefix is not None:
            for i in range(1, depth + 1):
                state = prefix.new_gdn_states[i]
                assert active[(i, "conv")]["h0"] is state.conv_state
                assert active[(i, "gdr")]["h0"] is state.recurrent_state
        targets = [record["output"] for record in active.values()]
        if mode == "split":
            targets += [record["h0"] for record in active.values()]
        for target in targets:
            assert target.requires_grad, "disconnected primitive/state target"
        dy = _logit_dy(logits, tokens) if full_dy is None else full_dy.to(logits.device)
        values = torch.autograd.grad(logits, targets, grad_outputs=dy, allow_unused=False)
        n = len(active)
        actual = {} if mode == "full" else {
            key: _cpu(_check_tensor(value, f"{mode}/{key}/actual_dh0"))
            for key, value in zip(active, values[n:], strict=True)
        }
        oracle = {}
        with _cpu_reference_threads():
            for (i, kind), upstream in zip(active, values[:n], strict=True):
                record = active[(i, kind)]
                if kind == "conv":
                    x, weight = record["x"], record["weight"]
                    if mode == "full":
                        width = weight.shape[1]
                        h0 = x[:, PREFIX_LENGTH - width:PREFIX_LENGTH].transpose(1, 2)
                        x, upstream = x[:, PREFIX_LENGTH:], upstream[:, PREFIX_LENGTH:]
                    else:
                        h0 = record["h0"]
                    ref = _conv_cut_adjoint(
                        x, weight, record["bias"], h0, upstream, record["activation"]
                    )
                    state_dtype = h0.dtype
                else:
                    start = PREFIX_LENGTH if mode == "full" else 0
                    ref = _gdr_cut_adjoint(
                        record["q"][:, start:], record["k"][:, start:],
                        record["g"][:, start:], record["beta"][:, start:],
                        upstream[:, start:],
                    )
                    state_dtype = record["state"].dtype
                # Match the explicit boundary state's gradient dtype. Preserve
                # an independent FP32 reference norm in the diagnostic output.
                _check_tensor(ref, f"{mode}/{i}/{kind}/reference_dh0")
                oracle[(i, kind)] = ref.to(state_dtype)
        return oracle, actual, _cpu(dy)
    finally:
        trace.close()


def test_24_layer_gdn_boundary_state_adjoints(runtime):
    """Compare all 24 boundary dConv/dRecurrent against mathematical references."""
    _check_oracle_contract()
    model = _model(runtime, 24)
    tokens = _make_tokens()
    full, _, dy = _boundary_run(model, tokens, "full")
    split, actual, _ = _boundary_run(model, tokens, "split", full_dy=dy)
    assert full.keys() == split.keys() == actual.keys()
    print("===== 24-LAYER GDN BOUNDARY ADJOINTS (fixed Full logits dY) =====", flush=True)
    for i in range(1, 25):
        for kind in ("conv", "gdr"):
            key = (i, kind)
            label = f"BOUNDARY/layer={i}/{kind}"
            # The strongest local diagnostic: same real Split inputs and dO.
            _print_state_pair(f"{label}/split_oracle_vs_split_actual", split[key], actual[key])
            # Global context difference, including upstream activations/dO.
            _print_state_pair(f"{label}/full_cut_oracle_vs_split_actual", full[key], actual[key])
            _print_state_pair(f"{label}/full_cut_oracle_vs_split_oracle", full[key], split[key])
    print("GDN_BOUNDARY_STATE_ADJOINTS_COMPLETE layers=24", flush=True)


# ----- Experiment 2: layers 4/5 and controlled local VJPs -----

def _activation_run(model, tokens, mode, layers, full_dy=None):
    trace = _FocusedTrace(model, layers)
    try:
        logits, tags, _, _ = _forward(model, tokens, mode, trace)
        dy = _logit_dy(logits, tokens) if full_dy is None else full_dy.to(logits.device)
        unique = {}
        for pair in trace.records.values():
            for value in pair:
                unique[id(value)] = value
        grads = torch.autograd.grad(
            logits, tuple(unique.values()), grad_outputs=dy, allow_unused=False,
        )
        by_id = dict(zip(unique, grads, strict=True))
        snapshot = {}
        for layer in layers:
            for component in ("block", "gdn", "ffn"):
                x = _trace_values(trace, tags, layer, component, 0)
                y = _trace_values(trace, tags, layer, component, 1)
                snapshot[(layer, component)] = {
                    "x": _cpu(_cat(x)), "y": _cpu(_cat(y)),
                    "dx": _cpu(_cat([by_id[id(t)] for t in x])),
                    "dy": _cpu(_cat([by_id[id(t)] for t in y])),
                }
        return snapshot, _cpu(dy)
    finally:
        trace.close()


def _local_forward(module, component, x, layer_number, prefix_length, initial=None):
    from verl.experimental.tpr.gdn.context import (
        GDNTPRAttentionContext, use_tpr_attention_context,
    )

    if component == "ffn":
        return _first_tensor(module(x)), None
    context = GDNTPRAttentionContext(
        prefix_length=prefix_length, suffix_length=x.shape[0], batch_size=x.shape[1],
        initial_gdn_states={} if initial is None else {layer_number: initial},
        capture_gdn_final_state=True,
    )
    # All layers in this test are pure GDN: no FA RoPE or prefix KV is consumed.
    with use_tpr_attention_context(context):
        output = _first_tensor(module(hidden_states=x, attention_mask=None))
    context.assert_new_gdn_layers((layer_number,))
    return output, context.new_gdn_states[layer_number]


def _local_vjp(module, component, layer_number, reference, mode, device):
    x, dy = reference["x"].to(device), reference["dy"].to(device)
    if mode == "full":
        leaves = (x.detach().clone().requires_grad_(True),)
        y, state = _local_forward(module, component, leaves[0], layer_number, 0)
    else:
        leaves = tuple(t.detach().clone().requires_grad_(True) for t in (
            x[:PREFIX_LENGTH], x[PREFIX_LENGTH:],
        ))
        yp, hp = _local_forward(module, component, leaves[0], layer_number, 0)
        ys, state = _local_forward(module, component, leaves[1], layer_number, PREFIX_LENGTH, hp)
        y = torch.cat((yp, ys), dim=0)
    named = _named_parameters(module)
    grads = torch.autograd.grad(
        y, (*leaves, *(p for _, p in named)), grad_outputs=dy.to(y.dtype),
        allow_unused=False,
    )
    return {
        "y": _cpu(y),
        "dx": _cpu(_cat(grads[:len(leaves)])),
        "params": _grad_map(named, grads[len(leaves):], f"{component}/{mode}"),
        "state": None if state is None else (_cpu(state.conv_state), _cpu(state.recurrent_state)),
    }


def _report_segments(label, reference, actual):
    _print_tensor_pair(f"{label}/all", reference, actual)
    _print_tensor_pair(f"{label}/prefix", reference[:PREFIX_LENGTH], actual[:PREFIX_LENGTH])
    _print_tensor_pair(f"{label}/suffix", reference[PREFIX_LENGTH:], actual[PREFIX_LENGTH:])


def test_24_layer_gdn_layer4_layer5_local_vjp(runtime):
    model = _model(runtime, 24)
    tokens = _make_tokens()
    full, dy = _activation_run(model, tokens, "full", (4, 5))
    split, _ = _activation_run(model, tokens, "split", (4, 5), full_dy=dy)
    print("===== LAYER 4/5 END-TO-END TRACE AND CONTROLLED LOCAL VJPS =====", flush=True)
    for mode, result in (("full", full), ("split", split)):
        _report_segments(
            f"L45/{mode}/layer4_output_vs_layer5_input",
            result[(4, "block")]["y"], result[(5, "block")]["x"],
        )
    for i in (4, 5):
        layer = model.decoder.layers[i - 1]
        for component, module in (
            ("gdn", layer.self_attention), ("ffn", layer.mlp), ("block", layer)
        ):
            label = f"L45/layer={i}/{component}"
            ref, got = full[(i, component)], split[(i, component)]
            for field in ("x", "y", "dx", "dy"):
                _report_segments(f"{label}/e2e/{field}", ref[field], got[field])
            # Both local paths replay the SAME Full activation and SAME local dY.
            local_full = _local_vjp(module, component, i, ref, "full", runtime.device)
            local_split = _local_vjp(module, component, i, ref, "split", runtime.device)
            _report_segments(f"{label}/full_replay_vs_captured", ref["y"], local_full["y"])
            if not torch.equal(ref["y"], local_full["y"]):
                print(f"{label}/WARNING full replay not bitwise identical; inspect before attribution", flush=True)
            for field in ("y", "dx"):
                _report_segments(f"{label}/local_fixed_x_dY/{field}", local_full[field], local_split[field])
            _print_gradient_pair(
                f"{label}/local_fixed_x_dY/parameters", local_full["params"], local_split["params"]
            )
            if local_full["state"] is not None:
                for j, kind in enumerate(("conv", "recurrent")):
                    _print_state_pair(
                        f"{label}/local_fixed_x_dY/{kind}_final_state",
                        local_full["state"][j], local_split["state"][j],
                    )
    print("GDN_LAYER4_LAYER5_LOCAL_VJP_COMPLETE", flush=True)


# ----- Experiment 3: exact shared weights, four vs 24 layers -----

def _first_four_params(model):
    return [
        (name, param) for name, param in _named_parameters(model)
        if name.startswith(tuple(f"decoder.layers.{i}." for i in range(4)))
    ]


def _shared_state(model, depth):
    """Copy only shared tensors to CPU; preserve None/auxiliary state entries."""
    import copy

    values = {}
    for name, value in model.state_dict().items():
        if name.startswith("decoder.layers."):
            if int(name.split(".")[2]) >= depth:
                continue
        values[name] = _cpu(value) if isinstance(value, torch.Tensor) else copy.deepcopy(value)
    return values


def _load_shared_state(model, state):
    target = model.state_dict()
    missing = set(target) - set(state)
    assert not missing, f"missing shared keys: {missing}"
    model.load_state_dict({name: state[name] for name in target}, strict=True)
    for name, value in model.state_dict().items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value.detach().cpu(), state[name]), f"shared weight mismatch: {name}"


def _depth_run(model, tokens, mode, *, full24_cut_dy=None, own24_cut_dy=None):
    trace = _FocusedTrace(model, (4,))
    try:
        logits, tags, _, _ = _forward(model, tokens, mode, trace)
        cut = _trace_values(trace, tags, 4, "block", 1)
        named = _first_four_params(model)
        params = tuple(p for _, p in named)
        loss = _loss(logits, tokens)
        need_replay = full24_cut_dy is not None
        natural = torch.autograd.grad(loss, (*cut, *params), retain_graph=need_replay)
        cut_dy = _cpu(_cat(natural[:len(cut)]))
        result = {
            "loss": loss.detach().item(), "cut_y": _cpu(_cat(cut)), "cut_dy": cut_dy,
            "natural": _grad_map(named, natural[len(cut):], f"depth/{mode}/natural"),
        }
        if need_replay:
            assert own24_cut_dy is not None

            def replay(upstream, retain_graph):
                pieces = (upstream,) if len(cut) == 1 else (
                    upstream[:PREFIX_LENGTH], upstream[PREFIX_LENGTH:],
                )
                gradients = torch.autograd.grad(
                    cut, params,
                    grad_outputs=tuple(d.to(device=y.device, dtype=y.dtype) for d, y in zip(pieces, cut, strict=True)),
                    retain_graph=retain_graph,
                )
                return _grad_map(named, gradients, f"depth/{mode}/cut_vjp")

            # Fixed layer-4 cotangent isolates the first four blocks themselves.
            result["fixed_full24_cut"] = replay(full24_cut_dy, retain_graph=True)
            # Each mode's true 24-layer cotangent reconstructs its 24-layer
            # first-four parameter gradients without the other twenty blocks.
            result["own24_cut"] = replay(own24_cut_dy, retain_graph=False)
        return result
    finally:
        trace.close()


def _report_depth_grads(label, ref, got):
    _print_gradient_pair(f"{label}/first_four/all", ref, got)
    for i in range(4):
        prefix = f"decoder.layers.{i}."
        a = {name: value for name, value in ref.items() if name.startswith(prefix)}
        b = {name: value for name, value in got.items() if name.startswith(prefix)}
        _print_gradient_pair(f"{label}/layer={i+1}", a, b)


def test_gdn_first_four_layers_depth_control(runtime):
    tokens = _make_tokens()
    deep = _model(runtime, 24)
    shared_state = _shared_state(deep, 4)
    deep_results = {
        mode: _depth_run(deep, tokens, mode) for mode in ("full", "split")
    }
    del deep
    torch.npu.synchronize()
    torch.npu.empty_cache()

    short = _model(runtime, 4)
    _load_shared_state(short, shared_state)
    del shared_state
    full24_cut_dy = deep_results["full"]["cut_dy"]
    short_results = {
        mode: _depth_run(
            short, tokens, mode, full24_cut_dy=full24_cut_dy,
            own24_cut_dy=deep_results[mode]["cut_dy"],
        )
        for mode in ("full", "split")
    }
    print("===== FIRST FOUR GDN LAYERS: EXACT SHARED WEIGHTS =====", flush=True)
    for mode in ("full", "split"):
        # Validate that the first-four computation and replay really reproduce
        # the corresponding prefix of the 24-layer network.
        _report_segments(
            f"DEPTH/{mode}/24_vs_4/cut_forward",
            deep_results[mode]["cut_y"], short_results[mode]["cut_y"],
        )
        _report_depth_grads(
            f"DEPTH/{mode}/24_natural_vs_4_own24_cut_replay",
            deep_results[mode]["natural"], short_results[mode]["own24_cut"],
        )
        print(
            f"DEPTH/{mode}/loss24={deep_results[mode]['loss']:.9f} "
            f"loss4={short_results[mode]['loss']:.9f}", flush=True,
        )
    _report_segments(
        "DEPTH/24_full_vs_split/layer4_cut_dY",
        deep_results["full"]["cut_dy"], deep_results["split"]["cut_dy"],
    )
    _report_segments(
        "DEPTH/4_full_vs_split/layer4_cut_dY",
        short_results["full"]["cut_dy"], short_results["split"]["cut_dy"],
    )
    _report_depth_grads(
        "DEPTH/24_full_vs_split/natural",
        deep_results["full"]["natural"], deep_results["split"]["natural"],
    )
    _report_depth_grads(
        "DEPTH/4_full_vs_split/natural",
        short_results["full"]["natural"], short_results["split"]["natural"],
    )
    _report_depth_grads(
        "DEPTH/4_full_vs_split/fixed_full24_layer4_dY",
        short_results["full"]["fixed_full24_cut"], short_results["split"]["fixed_full24_cut"],
    )
    _report_depth_grads(
        "DEPTH/4_full_vs_split/own24_layer4_dY",
        short_results["full"]["own24_cut"], short_results["split"]["own24_cut"],
    )
    print("GDN_FIRST_FOUR_DEPTH_CONTROL_COMPLETE layers=4,24", flush=True)
