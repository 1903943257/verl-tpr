"""Follow-up pure GDN diagnostics. No production changes."""
from __future__ import annotations

import gc
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from . import _gdn_npu_test_utils as utils
from .test_gdn_deep_stateful_diagnostics_npu import (
    _model, _activation_run, _local_vjp, _report_segments,
    _make_tokens, _print_gradient_pair, _print_tensor_pair,
    _print_state_pair, _FocusedTrace, _forward, _logit_dy,
    _named_parameters, _grad_map, _cpu, _capture_primitives,
)

LAYERS = tuple(range(1, 25))


def _components(layer):
    return (("gdn", layer.self_attention), ("ffn", layer.mlp), ("block", layer))


def test_24_layer_gdn_all_local_vjp(runtime):
    model = _model(runtime, 24)
    tokens = _make_tokens()
    full, dy = _activation_run(model, tokens, "full", LAYERS)
    split, _ = _activation_run(model, tokens, "split", LAYERS, full_dy=dy)
    for i in LAYERS:
        for component, module in _components(model.decoder.layers[i - 1]):
            label = f"ALL_VJP/layer={i}/{component}"
            ref, got = full[(i, component)], split[(i, component)]
            for field in ("x", "y", "dx", "dy"):
                _report_segments(f"{label}/e2e/{field}", ref[field], got[field])
            a = _local_vjp(module, component, i, ref, "full", runtime.device)
            b = _local_vjp(module, component, i, ref, "split", runtime.device)
            _report_segments(f"{label}/full_replay_vs_captured", ref["y"], a["y"])
            for field in ("y", "dx"):
                _report_segments(f"{label}/fixed_x_dY/{field}", a[field], b[field])
            _print_gradient_pair(f"{label}/fixed_x_dY/parameters", a["params"], b["params"])
            if a["state"] is not None:
                for j, kind in enumerate(("conv", "recurrent")):
                    _print_state_pair(f"{label}/fixed_x_dY/{kind}_final_state", a["state"][j], b["state"][j])
            del a, b
    print("GDN_ALL_LOCAL_VJP_COMPLETE layers=24", flush=True)


def _report_vjp(label, ref, got):
    for field in ("y", "dx"):
        _report_segments(f"{label}/{field}", ref[field], got[field])
    _print_gradient_pair(f"{label}/parameters", ref["params"], got["params"])


def test_24_layer_gdn_x_dy_factorial(runtime):
    model = _model(runtime, 24)
    tokens = _make_tokens()
    full, dy = _activation_run(model, tokens, "full", LAYERS)
    split, _ = _activation_run(model, tokens, "split", LAYERS, full_dy=dy)
    for i in LAYERS:
        for component, module in _components(model.decoder.layers[i - 1]):
            label = f"FACTORIAL/layer={i}/{component}"
            f, s = full[(i, component)], split[(i, component)]
            ref = _local_vjp(module, component, i, f, "full", runtime.device)
            results = {}
            for name, x, upstream in (
                ("A", f["x"], f["dy"]),
                ("B", s["x"], f["dy"]),
                ("C", f["x"], s["dy"]),
                ("D", s["x"], s["dy"]),
            ):
                results[name] = _local_vjp(
                    module, component, i, {"x": x, "dy": upstream},
                    "split", runtime.device,
                )
                _report_vjp(f"{label}/{name}_vs_full", ref, results[name])
            # Compare within the same Split implementation, holding one factor fixed.
            for left, right in (("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")):
                _report_vjp(f"{label}/{left}_to_{right}", results[left], results[right])
            _report_segments(f"{label}/D_replay_vs_split_y", s["y"], results["D"]["y"])
            _report_segments(f"{label}/D_replay_vs_split_dx", s["dx"], results["D"]["dx"])
            del ref, results
    print("GDN_X_DY_FACTORIAL_COMPLETE layers=24", flush=True)


def _precision_run(model, tokens, mode, full_dy=None):
    trace = _FocusedTrace(model, LAYERS)
    try:
        with _capture_primitives(trace) as records:
            logits, tags, _, _ = _forward(model, tokens, mode, trace)
        dy = _logit_dy(logits, tokens) if full_dy is None else full_dy.to(
            device=logits.device, dtype=logits.dtype
        )
        named = [(n, p) for n, p in _named_parameters(model) if n.startswith("decoder.layers.")]
        targets = {}
        for pair in trace.records.values():
            for t in pair:
                targets[id(t)] = t
        values = torch.autograd.grad(
            logits, (*targets.values(), *(p for _, p in named)),
            grad_outputs=dy, allow_unused=False,
        )
        by_id = dict(zip(targets, values[:len(targets)], strict=True))
        snap = {}
        for i in LAYERS:
            for component in ("block",):
                pairs = [trace.records[(tag, i, component)] for tag in tags]
                for j, field in enumerate(("x", "y")):
                    tensors = [pair[j] for pair in pairs]
                    snap[(i, field)] = _cpu(torch.cat(tensors, dim=0))
                    snap[(i, "d" + field)] = _cpu(torch.cat([by_id[id(t)] for t in tensors], dim=0))
        dtypes = {}
        for (tag, i, kind), record in records.items():
            signature = tuple(sorted((key, str(t.dtype)) for key, t in record.items() if isinstance(t, torch.Tensor)))
            dtypes.setdefault((tag, kind, signature), []).append(i)
        for (tag, kind, signature), layers in dtypes.items():
            print(f"PRECISION_DTYPE/{mode}/{tag}/{kind} layers={layers} {signature}", flush=True)
        print(f"PRECISION_DTYPE/{mode}/logits={logits.dtype} dY={dy.dtype} params={sorted({str(p.dtype) for _, p in named})}", flush=True)
        return {"logits": _cpu(logits), "dy": _cpu(dy), "trace": snap,
                "params": _grad_map(named, values[len(targets):], mode),
                "core_fp32": all(
                    r[k].dtype == torch.float32
                    for (_, _, kind), r in records.items()
                    for k in (("x", "weight", "output") if kind == "conv" else ("q", "k", "v", "output"))
                )}
    finally:
        trace.close()


def _precision_report(label, full, split):
    _print_tensor_pair(f"{label}/logits", full["logits"], split["logits"])
    _print_gradient_pair(f"{label}/parameters", full["params"], split["params"])
    for i in LAYERS:
        for field in ("x", "y", "dx", "dy"):
            _report_segments(f"{label}/layer={i}/{field}", full["trace"][(i, field)], split["trace"][(i, field)])
        prefix = f"decoder.layers.{i - 1}."
        _print_gradient_pair(f"{label}/layer={i}/parameters",
            {n: p for n, p in full["params"].items() if n.startswith(prefix)},
            {n: p for n, p in split["params"].items() if n.startswith(prefix)})


def _torch_causal_conv1d_fp32(
    x, weight, bias, *, activation, initial_state, output_final_state=True, trace=None
):
    """Differentiable FP32 causal depthwise Conv1d using ordinary PyTorch ops.

    x: [B,T,C], weight: [W,C], initial_state/final_state: [B,C,W].
    The state stores the last W raw inputs; the first W-1 are the causal
    history used by the next segment.
    """
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise TypeError(f"FP32 Conv reference received x={x.dtype}, weight={weight.dtype}")
    batch, length, channels = x.shape
    width = weight.shape[0]
    if weight.shape[1] != channels:
        raise ValueError(f"Conv weight shape {tuple(weight.shape)} incompatible with x={tuple(x.shape)}")
    if bias is not None and bias.dtype != torch.float32:
        raise TypeError(f"FP32 Conv reference received bias={bias.dtype}")
    if initial_state is None:
        history = torch.zeros(
            batch, channels, width, device=x.device, dtype=torch.float32
        )
    else:
        if initial_state.dtype != torch.float32:
            raise TypeError(f"FP32 Conv reference received state={initial_state.dtype}")
        if tuple(initial_state.shape) != (batch, channels, width):
            raise ValueError(
                f"Conv state shape {tuple(initial_state.shape)} != {(batch, channels, width)}"
            )
        history = initial_state

    # Cross-correlation over [last W-1 history tokens, current segment].
    prefix = history[:, :, 1:].transpose(1, 2)
    joined = torch.cat((prefix, x), dim=1)
    conv_weight = weight.transpose(0, 1).contiguous().unsqueeze(1)
    if trace is not None:
        trace("joined_input", joined)
        trace("weight", conv_weight)
    output = F.conv1d(
        joined.transpose(1, 2).contiguous(),
        conv_weight,
        bias=bias,
        stride=1,
        padding=0,
        groups=channels,
    )
    if trace is not None:
        trace("pre_activation", output)
    if activation in ("silu", "swish"):
        output = F.silu(output)
    elif activation not in (None, "none"):
        raise ValueError(f"Unsupported causal-conv activation {activation!r}")
    output = output.transpose(1, 2).contiguous()
    if trace is not None:
        trace("activation_output", output)

    final_state = torch.cat((history.transpose(1, 2), x), dim=1)[:, -width:]
    final_state = final_state.transpose(1, 2).contiguous()
    if trace is not None:
        trace("final_state", final_state)
    return output, final_state if output_final_state else None


def _torch_gated_delta_rule_fp32(
    query, key, value, *, g, beta, initial_state, output_final_state=True,
    chunk_size=64, trace=None,
):
    """Pure PyTorch FP32 chunked Gated Delta Rule.

    Inputs follow MindSpeed's TPR seam: q/k are already L2-normalized by
    GatedDeltaNet._prepare_qkv_for_gated_delta_rule; no second normalization
    is applied here. Layouts are q/k [B,T,H,K], v [B,T,H,V],
    g/beta [B,T,H], recurrent state [B,H,K,V].

    The chunk-local lower-triangular inverse is evaluated as a finite
    geometric series. Its strictly-lower matrix is nilpotent, so 6 batched
    matmuls compute the 64x64 inverse without Triton or NPU linalg APIs.
    """
    tensors = (query, key, value, g, beta)
    if any(t.dtype != torch.float32 for t in tensors):
        raise TypeError(
            "FP32 GDR reference requires FP32 q/k/v/g/beta, got "
            f"{tuple(str(t.dtype) for t in tensors)}"
        )
    if chunk_size <= 0 or chunk_size & (chunk_size - 1):
        raise ValueError("chunk_size must be a positive power of two")

    batch, length, heads, key_dim = query.shape
    value_dim = value.shape[-1]
    expected = (batch, length, heads)
    if key.shape != query.shape or value.shape[:3] != expected:
        raise ValueError("incompatible q/k/v shapes in FP32 GDR reference")
    if tuple(g.shape) != expected or tuple(beta.shape) != expected:
        raise ValueError("g/beta must have shape [B,T,H]")
    if initial_state is None:
        state = torch.zeros(
            batch, heads, key_dim, value_dim,
            device=query.device, dtype=torch.float32,
        )
    else:
        if initial_state.dtype != torch.float32:
            raise TypeError(f"FP32 GDR reference received state={initial_state.dtype}")
        if tuple(initial_state.shape) != (batch, heads, key_dim, value_dim):
            raise ValueError(
                f"GDR state shape {tuple(initial_state.shape)} != "
                f"{(batch, heads, key_dim, value_dim)}"
            )
        state = initial_state

    # [B,H,T,D]; the kernel's default scale is 1/sqrt(K).
    q = query.transpose(1, 2).contiguous() * (key_dim ** -0.5)
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    beta_h = beta.transpose(1, 2).contiguous()
    g_h = g.transpose(1, 2).contiguous()
    if trace is not None:
        for name, tensor in (("q_scaled", q), ("k", k), ("v", v),
                             ("beta", beta_h), ("g", g_h)):
            trace(name, tensor)

    pad = (chunk_size - length % chunk_size) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        beta_h = F.pad(beta_h, (0, pad))
        g_h = F.pad(g_h, (0, pad))

    total_length = q.shape[2]
    chunks = total_length // chunk_size
    q = q.reshape(batch, heads, chunks, chunk_size, key_dim)
    k = k.reshape(batch, heads, chunks, chunk_size, key_dim)
    v = v.reshape(batch, heads, chunks, chunk_size, value_dim)
    beta_h = beta_h.reshape(batch, heads, chunks, chunk_size)
    g_h = g_h.reshape(batch, heads, chunks, chunk_size)

    # G_i = sum_{j<=i} g_j. Decay[i,j] = exp(G_i-G_j), lower triangular.
    # IMPORTANT: mask the exponent BEFORE exp. Computing exp() for the
    # mathematically-unused upper triangle can overflow (G_i-G_j >> 0);
    # applying tril() afterwards leaves Inf in the backward graph and causes
    # 0 * Inf -> NaN gradients for alpha/A_log/dt_bias.
    g_cum = g_h.cumsum(dim=-1)
    delta = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
    lower = torch.ones(
        chunk_size, chunk_size, device=query.device, dtype=torch.bool
    ).tril()
    decay = torch.exp(delta.masked_fill(~lower, float("-inf")))
    if trace is not None:
        trace("g_cumulative", g_cum)
        trace("decay", decay)

    k_beta = k * beta_h.unsqueeze(-1)
    strict_lower = torch.tril(
        torch.ones(chunk_size, chunk_size, device=query.device, dtype=torch.bool),
        diagonal=-1,
    )
    interaction = (k_beta @ k.transpose(-1, -2)) * decay
    interaction = interaction.masked_fill(~strict_lower, 0.0)
    if trace is not None:
        trace("k_beta", k_beta)
        trace("interaction", interaction)

    # (I + interaction)^-1 = I - interaction + interaction^2 - ...
    # interaction is strictly lower triangular, hence interaction**chunk_size=0.
    identity = torch.eye(chunk_size, device=query.device, dtype=torch.float32)
    inverse = identity.expand(batch, heads, chunks, chunk_size, chunk_size).clone()
    power = -interaction
    for _ in range(chunk_size.bit_length() - 1):
        inverse = inverse + power @ inverse
        power = power @ power
    if trace is not None:
        trace("triangular_inverse", inverse)

    v_beta = v * beta_h.unsqueeze(-1)
    transformed_v = inverse @ v_beta
    transformed_k = inverse @ (k_beta * g_cum.exp().unsqueeze(-1))
    if trace is not None:
        trace("v_beta", v_beta)
        trace("transformed_v", transformed_v)
        trace("transformed_k", transformed_k)
    strict_upper = torch.triu(
        torch.ones(chunk_size, chunk_size, device=query.device, dtype=torch.bool),
        diagonal=1,
    )

    outputs = []
    for chunk_index in range(chunks):
        q_i = q[:, :, chunk_index]
        k_i = k[:, :, chunk_index]
        v_i = transformed_v[:, :, chunk_index]
        g_i = g_cum[:, :, chunk_index]
        decay_i = decay[:, :, chunk_index]

        intra = (q_i @ k_i.transpose(-1, -2)) * decay_i
        intra = intra.masked_fill(strict_upper, 0.0)
        v_from_state = transformed_k[:, :, chunk_index] @ state
        v_new = v_i - v_from_state
        output_from_state = (q_i * g_i.exp().unsqueeze(-1)) @ state
        chunk_output = output_from_state + intra @ v_new
        outputs.append(chunk_output)
        if trace is not None:
            prefix = f"chunk{chunk_index}"
            for name, tensor in (
                ("q", q_i), ("k", k_i), ("v_transformed", v_i),
                ("g_cumulative", g_i), ("decay", decay_i),
                ("intra", intra), ("v_from_state", v_from_state),
                ("v_new", v_new), ("output_from_state", output_from_state),
                ("output", chunk_output),
            ):
                trace(f"{prefix}.{name}", tensor)

        last_decay = g_i[:, :, -1]
        state = (
            state * last_decay.exp().unsqueeze(-1).unsqueeze(-1)
            + (
                k_i * (last_decay.unsqueeze(-1) - g_i).exp().unsqueeze(-1)
            ).transpose(-1, -2) @ v_new
        )
        if trace is not None:
            trace(f"chunk{chunk_index}.state_after", state)

    output = torch.cat(outputs, dim=2)[:, :, :length]
    output = output.transpose(1, 2).contiguous()
    if trace is not None:
        trace("output", output)
        trace("final_state", state)
    return output, state if output_final_state else None


@contextmanager
def _use_pytorch_fp32_gdn_primitives():
    """Replace only the two TPR primitive seams; leave the model unchanged."""
    import verl.experimental.tpr.gdn.model as seam

    records = {"conv": [], "gdr": []}

    def conv(x, weight, bias, *, activation, initial_state, output_final_state=True):
        # TPR wrapper receives nn.Conv1d weight [C,1,W] squeezed to [C,W];
        # the primitive reference consumes [W,C], as the original helper does.
        primitive_weight = weight.transpose(0, 1).contiguous()
        output, state = _torch_causal_conv1d_fp32(
            x, primitive_weight, bias,
            activation=activation,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        dtypes = tuple(
            str(t.dtype) for t in (x, weight, bias, initial_state, output, state)
            if t is not None
        )
        if output.dtype != torch.float32:
            raise AssertionError(f"PyTorch FP32 Conv output has dtype {output.dtype}")
        if output_final_state and (state is None or state.dtype != torch.float32):
            raise AssertionError(
                f"PyTorch FP32 Conv final state has dtype {None if state is None else state.dtype}"
            )
        records["conv"].append(dtypes)
        return output, state

    def gdr(query, key, value, *, g, beta, initial_state, output_final_state=True):
        output, state = _torch_gated_delta_rule_fp32(
            query, key, value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=64,
        )
        dtypes = tuple(
            str(t.dtype) for t in (query, key, value, g, beta, initial_state, output, state)
            if t is not None
        )
        if output.dtype != torch.float32:
            raise AssertionError(f"PyTorch FP32 GDR output has dtype {output.dtype}")
        if output_final_state and (state is None or state.dtype != torch.float32):
            raise AssertionError(
                f"PyTorch FP32 GDR recurrent state has dtype {None if state is None else state.dtype}"
            )
        records["gdr"].append(dtypes)
        return output, state

    with patch.object(seam, "_stage1_causal_conv1d", conv), patch.object(
        seam, "_stage1_gated_delta_rule", gdr
    ):
        yield records


def _torch_precision_run(model, tokens, mode, full_dy=None):
    trace = _FocusedTrace(model, LAYERS)
    try:
        with _use_pytorch_fp32_gdn_primitives() as records:
            logits, tags, _, _ = _forward(model, tokens, mode, trace)
            dy = _logit_dy(logits, tokens) if full_dy is None else full_dy.to(
                device=logits.device, dtype=torch.float32
            )
            named = [
                (name, param) for name, param in _named_parameters(model)
                if name.startswith("decoder.layers.")
            ]

            targets = {}
            for layer in LAYERS:
                for tag in tags:
                    x, y = trace.records[(tag, layer, "block")]
                    targets[id(x)] = x
                    targets[id(y)] = y
            target_values = tuple(targets.values())
            gradients = torch.autograd.grad(
                logits,
                (*target_values, *(param for _, param in named)),
                grad_outputs=dy,
                allow_unused=False,
            )
            by_id = dict(zip(targets.keys(), gradients[:len(target_values)], strict=True))

            snapshot = {}
            for layer in LAYERS:
                pairs = [trace.records[(tag, layer, "block")] for tag in tags]
                xs = [pair[0] for pair in pairs]
                ys = [pair[1] for pair in pairs]
                cat = lambda values: values[0] if len(values) == 1 else torch.cat(values, dim=0)
                snapshot[(layer, "x")] = _cpu(cat(xs))
                snapshot[(layer, "y")] = _cpu(cat(ys))
                snapshot[(layer, "dx")] = _cpu(cat([by_id[id(t)] for t in xs]))
                snapshot[(layer, "dy")] = _cpu(cat([by_id[id(t)] for t in ys]))

            expected_calls = len(tags) * len(LAYERS)
            for kind in ("conv", "gdr"):
                if len(records[kind]) != expected_calls:
                    raise AssertionError(
                        f"FP32 {kind} calls={len(records[kind])}, expected={expected_calls}"
                    )
                if any(set(dtypes) != {"torch.float32"} for dtypes in records[kind]):
                    raise AssertionError(f"non-FP32 tensor reached PyTorch {kind}: {records[kind]}")

            if logits.dtype != torch.float32 or dy.dtype != torch.float32:
                raise AssertionError(f"FP32 logits/dY expected, got {logits.dtype}/{dy.dtype}")
            if any(param.dtype != torch.float32 for _, param in named):
                raise AssertionError("decoder parameters are not all FP32")

            print(
                f"PYTORCH_FP32_CORE mode={mode} conv_calls={len(records['conv'])} "
                f"gdr_calls={len(records['gdr'])} all_primitive_tensors=float32 "
                f"logits={logits.dtype} dY={dy.dtype}",
                flush=True,
            )
            return {
                "logits": _cpu(logits),
                "dy": _cpu(dy),
                "trace": snapshot,
                "params": _grad_map(named, gradients[len(target_values):], f"pytorch_fp32/{mode}"),
            }
    finally:
        trace.close()


def _relative_l2(reference, actual):
    reference = reference.detach().float()
    actual = actual.detach().float()
    return float(
        (actual - reference).norm().item() / max(reference.norm().item(), 1e-24)
    )


def _check_pytorch_primitives_against_bf16_ops(runtime):
    """Sanity-check the PyTorch equations against the supported BF16 kernels."""
    from mindspeed_ops.api.triton.convolution import causal_conv1d
    from mindspeed_ops.api.triton.chunk_gated_delta_rule import chunk_gated_delta_rule

    device = runtime.device
    bf16 = torch.bfloat16
    torch.manual_seed(360426)

    # Causal Conv: same raw-input state convention and [W,C] primitive weight.
    x = torch.randn(1, 64, 32, device=device, dtype=bf16) * 0.1
    weight = torch.randn(4, 32, device=device, dtype=bf16) * 0.1
    initial_conv = torch.randn(1, 32, 4, device=device, dtype=bf16) * 0.1
    native_y, native_state = causal_conv1d(
        x, weight, bias=None, initial_state=initial_conv,
        activation="silu", output_final_state=True,
    )
    torch_y, torch_state = _torch_causal_conv1d_fp32(
        x.float(), weight.float(), None,
        activation="silu", initial_state=initial_conv.float(),
        output_final_state=True,
    )
    conv_output_error = _relative_l2(native_y, torch_y.to(native_y.dtype))
    conv_state_error = _relative_l2(native_state, torch_state.to(native_state.dtype))
    _print_tensor_pair(
        "PYTORCH_REFERENCE_CHECK/conv_output",
        native_y.float(), torch_y.to(native_y.dtype).float(),
    )
    _print_tensor_pair(
        "PYTORCH_REFERENCE_CHECK/conv_final_state",
        native_state.float(), torch_state.to(native_state.dtype).float(),
    )
    if max(conv_output_error, conv_state_error) > 2e-2:
        raise AssertionError(
            f"PyTorch causal-conv reference mismatch: output={conv_output_error:.4e}, "
            f"state={conv_state_error:.4e}"
        )

    # GDR: provide already-normalized q/k, matching the TPR GDN preparation path.
    q = F.normalize(torch.randn(1, 64, 16, 128, device=device), dim=-1).to(bf16)
    k = F.normalize(torch.randn(1, 64, 16, 128, device=device), dim=-1).to(bf16)
    v = (torch.randn(1, 64, 16, 128, device=device) * 0.05).to(bf16)
    g = -torch.rand(1, 64, 16, device=device, dtype=torch.float32) * 0.05
    beta = torch.rand(1, 64, 16, device=device, dtype=torch.float32).to(bf16)
    initial_recurrent = torch.randn(
        1, 16, 128, 128, device=device, dtype=torch.float32
    ) * 0.01
    native_o, native_state = chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta,
        initial_state=initial_recurrent,
        output_final_state=True,
        chunk_size=64,
        head_first=False,
        use_qk_l2norm_in_kernel=False,
    )
    torch_o, torch_state = _torch_gated_delta_rule_fp32(
        q.float(), k.float(), v.float(),
        g=g, beta=beta.float(), initial_state=initial_recurrent,
        output_final_state=True, chunk_size=64,
    )
    gdr_output_error = _relative_l2(native_o, torch_o.to(native_o.dtype))
    gdr_state_error = _relative_l2(native_state, torch_state.to(native_state.dtype))
    _print_tensor_pair(
        "PYTORCH_REFERENCE_CHECK/gdr_output",
        native_o.float(), torch_o.to(native_o.dtype).float(),
    )
    _print_tensor_pair(
        "PYTORCH_REFERENCE_CHECK/gdr_final_state",
        native_state.float(), torch_state.to(native_state.dtype).float(),
    )
    if max(gdr_output_error, gdr_state_error) > 2e-2:
        raise AssertionError(
            f"PyTorch GDR reference mismatch: output={gdr_output_error:.4e}, "
            f"state={gdr_state_error:.4e}"
        )
    print(
        "PYTORCH_REFERENCE_PRIMITIVES_CHECK_COMPLETE "
        f"conv_output={conv_output_error:.4e} conv_state={conv_state_error:.4e} "
        f"gdr_output={gdr_output_error:.4e} gdr_state={gdr_state_error:.4e}",
        flush=True,
    )


def _build_fp32(runtime):
    original = utils.qwen35_config

    def config(**kwargs):
        cfg = original(**kwargs)
        cfg.bf16 = False
        cfg.fp16 = False
        cfg.params_dtype = torch.float32
        cfg.pipeline_dtype = torch.float32
        cfg.autocast_dtype = torch.float32
        cfg.enable_autocast = False
        return cfg

    with patch.object(utils, "DTYPE", torch.float32), patch.object(
        utils, "qwen35_config", config
    ):
        return _model(runtime, 24)


def _torch_causal_conv1d_bf16(
    x, weight, bias, *, activation, initial_state, output_final_state=True, trace=None
):
    """BF16-boundary causal Conv reference with FP32 accumulation.

    The model-facing input, weight, bias and convolution state are BF16.
    The reference computes the convolution in FP32, then rounds output and
    raw-input final state back to BF16, matching the primitive's IO contract.
    """
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError(f"BF16 Conv reference received x={x.dtype}, weight={weight.dtype}")
    if bias is not None and bias.dtype != torch.bfloat16:
        raise TypeError(f"BF16 Conv reference received bias={bias.dtype}")
    if initial_state is not None and initial_state.dtype != torch.bfloat16:
        raise TypeError(f"BF16 Conv reference received state={initial_state.dtype}")

    output, state = _torch_causal_conv1d_fp32(
        x.float(),
        weight.float(),
        None if bias is None else bias.float(),
        activation=activation,
        initial_state=None if initial_state is None else initial_state.float(),
        output_final_state=output_final_state,
        trace=trace,
    )
    return output.to(torch.bfloat16), (
        None if state is None else state.to(torch.bfloat16)
    )


def _torch_gated_delta_rule_bf16(
    query, key, value, *, g, beta, initial_state,
    output_final_state=True, chunk_size=64, trace=None,
):
    """BF16 GDR IO with FP32 recurrence/accumulation.

    MindSpeed's GDR contract uses BF16 q/k/v/beta, FP32 gate and FP32
    recurrent state. Keep those boundary dtypes, promote BF16 operands for
    the differentiable PyTorch recurrence, and round only the output to BF16.
    """
    if any(t.dtype != torch.bfloat16 for t in (query, key, value, beta)):
        raise TypeError(
            "BF16 GDR reference requires BF16 q/k/v/beta, got "
            f"{tuple(str(t.dtype) for t in (query, key, value, beta))}"
        )
    if g.dtype != torch.float32:
        raise TypeError(f"BF16 GDR reference requires FP32 g, got {g.dtype}")
    if initial_state is not None and initial_state.dtype != torch.float32:
        raise TypeError(
            f"BF16 GDR reference requires FP32 recurrent state, got {initial_state.dtype}"
        )

    output, state = _torch_gated_delta_rule_fp32(
        query.float(),
        key.float(),
        value.float(),
        g=g,
        beta=beta.float(),
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
        trace=trace,
    )
    return output.to(query.dtype), state


@contextmanager
def _use_pytorch_bf16_gdn_primitives():
    """Patch TPR primitive seams with differentiable PyTorch BF16-boundary refs."""
    import verl.experimental.tpr.gdn.model as seam

    records = {"conv": [], "gdr": []}

    def conv(x, weight, bias, *, activation, initial_state, output_final_state=True):
        # The seam passes nn.Conv1d weight [C,W]; the reference consumes [W,C].
        primitive_weight = weight.transpose(0, 1).contiguous()
        output, state = _torch_causal_conv1d_bf16(
            x,
            primitive_weight,
            bias,
            activation=activation,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )
        dtypes = tuple(
            str(t.dtype) for t in (x, weight, bias, initial_state, output, state)
            if t is not None
        )
        records["conv"].append(dtypes)
        return output, state

    def gdr(query, key, value, *, g, beta, initial_state, output_final_state=True):
        output, state = _torch_gated_delta_rule_bf16(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=64,
        )
        dtypes = tuple(
            str(t.dtype) for t in (query, key, value, g, beta, initial_state, output, state)
            if t is not None
        )
        records["gdr"].append(dtypes)
        return output, state

    with patch.object(seam, "_stage1_causal_conv1d", conv), patch.object(
        seam, "_stage1_gated_delta_rule", gdr
    ):
        yield records


def _torch_bf16_run(model, tokens, mode, full_dy=None):
    trace = _FocusedTrace(model, LAYERS)
    try:
        with _use_pytorch_bf16_gdn_primitives() as records:
            logits, tags, _, _ = _forward(model, tokens, mode, trace)
            dy = _logit_dy(logits, tokens) if full_dy is None else full_dy.to(
                device=logits.device, dtype=torch.bfloat16
            )
            named = [
                (name, param) for name, param in _named_parameters(model)
                if name.startswith("decoder.layers.")
            ]

            targets = {}
            for layer in LAYERS:
                for tag in tags:
                    x, y = trace.records[(tag, layer, "block")]
                    targets[id(x)] = x
                    targets[id(y)] = y
            target_values = tuple(targets.values())
            gradients = torch.autograd.grad(
                logits,
                (*target_values, *(param for _, param in named)),
                grad_outputs=dy,
                allow_unused=False,
            )
            by_id = dict(zip(targets.keys(), gradients[:len(target_values)], strict=True))

            snapshot = {}
            for layer in LAYERS:
                pairs = [trace.records[(tag, layer, "block")] for tag in tags]
                xs = [pair[0] for pair in pairs]
                ys = [pair[1] for pair in pairs]
                cat = lambda values: values[0] if len(values) == 1 else torch.cat(values, dim=0)
                snapshot[(layer, "x")] = _cpu(cat(xs))
                snapshot[(layer, "y")] = _cpu(cat(ys))
                snapshot[(layer, "dx")] = _cpu(cat([by_id[id(t)] for t in xs]))
                snapshot[(layer, "dy")] = _cpu(cat([by_id[id(t)] for t in ys]))

            expected_calls = len(tags) * len(LAYERS)
            if len(records["conv"]) != expected_calls or len(records["gdr"]) != expected_calls:
                raise AssertionError(
                    f"unexpected BF16 primitive calls: conv={len(records['conv'])}, "
                    f"gdr={len(records['gdr'])}, expected={expected_calls}"
                )
            if logits.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16:
                raise AssertionError(f"BF16 logits/dY expected, got {logits.dtype}/{dy.dtype}")
            if any(param.dtype != torch.bfloat16 for _, param in named):
                raise AssertionError("decoder parameters are not all BF16")

            # Conv boundary tensors are BF16; GDR keeps g and recurrent state FP32.
            for call in records["conv"]:
                if set(call) != {"torch.bfloat16"}:
                    raise AssertionError(f"unexpected BF16 Conv dtypes: {call}")
            for call in records["gdr"]:
                if not set(call).issubset({"torch.bfloat16", "torch.float32"}):
                    raise AssertionError(f"unexpected BF16 GDR dtypes: {call}")
                if "torch.float32" not in call:
                    raise AssertionError(f"GDR FP32 gate/state missing: {call}")

            print(
                f"PYTORCH_BF16_CORE mode={mode} conv_calls={len(records['conv'])} "
                f"gdr_calls={len(records['gdr'])} conv_io=bf16 "
                "gdr_qkv_beta=bf16_g_state=fp32 "
                f"logits={logits.dtype} dY={dy.dtype} params=bf16",
                flush=True,
            )
            return {
                "logits": _cpu(logits),
                "dy": _cpu(dy),
                "trace": snapshot,
                "params": _grad_map(named, gradients[len(target_values):], f"pytorch_bf16/{mode}"),
            }
    finally:
        trace.close()


def test_24_layer_gdn_pytorch_bf16_reference(runtime):
    """24-layer Full/Split with BF16 model boundaries and PyTorch GDN primitives."""
    _check_pytorch_primitives_against_bf16_ops(runtime)
    tokens = _make_tokens()
    model = _model(runtime, 24)

    for name, param in model.named_parameters():
        if name.startswith("decoder.layers.") and param.dtype != torch.bfloat16:
            raise AssertionError(f"{name} has dtype {param.dtype}, expected BF16")

    print(
        "===== 24-LAYER GDN PYTORCH BF16 REFERENCE: FULL vs SPLIT =====",
        flush=True,
    )
    full = _torch_bf16_run(model, tokens, "full")
    split = _torch_bf16_run(model, tokens, "split", full["dy"])
    _precision_report("PRECISION/PYTORCH_BF16", full, split)
    print(
        "GDN_PYTORCH_BF16_REFERENCE_COMPLETE "
        "conv=PyTorch-FP32-accum/BF16-IO "
        "gdr=PyTorch-FP32-recurrence/BF16-qkv-output "
        "model=BF16",
        flush=True,
    )


def test_24_layer_gdn_pytorch_fp32_reference(runtime):
    """24-layer Full/Split comparison with all GDN primitives in PyTorch FP32."""
    _check_pytorch_primitives_against_bf16_ops(runtime)
    tokens = _make_tokens()

    # Reuse exactly the BF16-initialized values, then promote those values to FP32.
    bf16_model = _model(runtime, 24)
    import copy
    weights = {
        name: _cpu(value) if isinstance(value, torch.Tensor) else copy.deepcopy(value)
        for name, value in bf16_model.state_dict().items()
    }
    del bf16_model
    gc.collect()
    torch.npu.empty_cache()

    model = _build_fp32(runtime)
    model.load_state_dict(weights, strict=True)
    for name, param in model.named_parameters():
        if param.dtype != torch.float32:
            raise AssertionError(f"{name} has dtype {param.dtype}, expected FP32")
    for name, value in model.state_dict().items():
        if isinstance(value, torch.Tensor):
            expected = weights[name].to(dtype=value.dtype)
            if not torch.equal(value.detach().cpu(), expected):
                raise AssertionError(f"FP32 weight promotion changed the stored value: {name}")
    del weights

    print(
        "===== 24-LAYER GDN PYTORCH FP32 REFERENCE: FULL vs SPLIT =====",
        flush=True,
    )
    full = _torch_precision_run(model, tokens, "full")
    split = _torch_precision_run(model, tokens, "split", full["dy"])
    _precision_report("PRECISION/PYTORCH_FP32", full, split)
    print(
        "GDN_PYTORCH_FP32_REFERENCE_COMPLETE "
        "conv=PyTorch-FP32 gdr=PyTorch-FP32 model=FP32 weights=BF16-initialized",
        flush=True,
    )
