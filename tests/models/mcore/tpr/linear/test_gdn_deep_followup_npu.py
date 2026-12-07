"""Follow-up pure GDN diagnostics. No production changes."""
from __future__ import annotations

import gc
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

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


def _build_fp32(runtime):
    original = utils.qwen35_config
    def config(**kwargs):
        c = original(**kwargs)
        c.bf16 = False
        c.fp16 = False
        c.params_dtype = torch.float32
        c.pipeline_dtype = torch.float32
        c.autocast_dtype = torch.float32
        c.enable_autocast = False
        return c
    with patch.object(utils, "DTYPE", torch.float32), patch.object(utils, "qwen35_config", config):
        return _model(runtime, 24)


def test_24_layer_gdn_precision_control(runtime):
    tokens = _make_tokens()
    model = _model(runtime, 24)
    # Preserve exact BF16-initialized values for the FP32 model.
    import copy
    weights = {n: _cpu(t) if isinstance(t, torch.Tensor) else copy.deepcopy(t)
               for n, t in model.state_dict().items()}
    full = _precision_run(model, tokens, "full")
    shared_dy = full["dy"].float()
    split = _precision_run(model, tokens, "split", shared_dy)
    _precision_report("PRECISION/BF16", full, split)
    del full, split, model
    gc.collect()
    torch.npu.empty_cache()

    # Full-path FP32 is an explicit capability probe: unsupported kernels must
    # fail visibly, not silently fall back to BF16 or report a false PASS.
    model = _build_fp32(runtime)
    model.load_state_dict(weights, strict=True)
    for name, p in model.named_parameters():
        assert p.dtype == torch.float32, (name, p.dtype)
    for name, value in model.state_dict().items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value.detach().cpu(), weights[name].to(value.dtype)), name
    del weights
    full = _precision_run(model, tokens, "full", shared_dy)
    split = _precision_run(model, tokens, "split", shared_dy)
    _precision_report("PRECISION/FP32_REQUESTED", full, split)
    assert full["core_fp32"] and split["core_fp32"], "FP32 request did not reach Conv/GDR tensor interfaces"
    print("GDN_PRECISION_CONTROL_COMPLETE fp32_core_interfaces=true; internal kernel accumulation not certified", flush=True)
