"""Single-layer FP32/BF16 intermediate-output comparison for Qwen3.5 GDN.

A already measures natural 24-layer execution. This test adds only:
  B: Layer 1, fixed common input, all observable internal stage outputs.
  C: Layer 24, fixed common input, all observable internal stage outputs.

The common input is taken from the FP32 natural run, rounded once to BF16,
then supplied numerically identically to both local layer executions. Model
weights are initialized once in BF16 and promoted for the FP32 model.
"""
from __future__ import annotations

import copy
import gc
from contextlib import contextmanager
from types import MethodType
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from verl.utils.device import is_torch_npu_available
from verl.workers.engine.megatron.tpr.executor import build_suffix_rotary_pos_emb

from .test_gdn_deep_stateful_diagnostics_npu import (
    _FocusedTrace,
    _forward,
    _make_tokens,
    _model,
    _print_tensor_pair,
    _cpu,
)
from .test_gdn_deep_followup_npu import (
    _build_fp32,
    _torch_causal_conv1d_bf16,
    _torch_causal_conv1d_fp32,
    _torch_gated_delta_rule_bf16,
    _torch_gated_delta_rule_fp32,
)

if not is_torch_npu_available(check_device=True):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)

BF16 = torch.bfloat16
SELECTED_LAYERS = (1, 24)


def _record_tree(records: dict, name: str, value) -> None:
    """Store every tensor leaf while preserving tuple/list/dict positions."""
    if isinstance(value, torch.Tensor):
        records[name] = value.detach().cpu().clone()
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _record_tree(records, f"{name}.{index}", item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _record_tree(records, f"{name}.{key}", item)


def _attach_module_trace(module: nn.Module, name: str, records: dict, handles: list):
    def pre_hook(_module, args, kwargs):
        if args:
            _record_tree(records, f"{name}.input", args[0])
        else:
            _record_tree(records, f"{name}.input", kwargs)

    def post_hook(_module, args, kwargs, output):
        _record_tree(records, f"{name}.output", output)

    handles.append(module.register_forward_pre_hook(pre_hook, with_kwargs=True))
    handles.append(module.register_forward_hook(post_hook, with_kwargs=True))


def _install_method(obj, name: str, wrapper, restorers: list):
    existed = name in obj.__dict__
    previous = obj.__dict__.get(name)
    original = getattr(obj, name)
    setattr(obj, name, MethodType(wrapper, obj))
    restorers.append(("method", obj, name, existed, previous))


@contextmanager
def _capture_layer_intermediates(layer, records: dict):
    """Capture Transformer, GDN, MLP and residual-add stage boundaries."""
    handles = []
    restorers = []
    gdn = layer.self_attention
    mlp = layer.mlp

    modules = (
        ("input_norm", layer.input_layernorm),
        ("gdn", gdn),
        ("gdn.in_proj", gdn.in_proj),
        ("gdn.out_norm", gdn.out_norm),
        ("gdn.out_proj", gdn.out_proj),
        ("pre_mlp_norm", layer.pre_mlp_layernorm),
        ("mlp", mlp),
        ("mlp.fc1", mlp.linear_fc1),
        ("mlp.fc2", mlp.linear_fc2),
    )
    for name, module in modules:
        if isinstance(module, nn.Module):
            _attach_module_trace(module, name, records, handles)

    def prepare(self, qkv, gate, beta, alpha, batch, seq_len):
        _record_tree(records, "gdn.qkv_prepare.input_qkv", qkv)
        _record_tree(records, "gdn.qkv_prepare.input_gate", gate)
        _record_tree(records, "gdn.qkv_prepare.input_beta", beta)
        _record_tree(records, "gdn.qkv_prepare.input_alpha", alpha)
        result = original_prepare(qkv, gate, beta, alpha, batch, seq_len)
        for key, value in zip(
            ("query", "key", "value", "gate", "beta", "alpha"), result, strict=True
        ):
            _record_tree(records, f"gdn.qkv_prepare.{key}", value)
        return result

    original_prepare = gdn._prepare_qkv_for_gated_delta_rule
    _install_method(
        gdn, "_prepare_qkv_for_gated_delta_rule", prepare, restorers
    )

    def compute_g_beta(self, a_log, dt_bias, alpha, beta):
        _record_tree(records, "gdn.gate_beta.input_A_log", a_log)
        _record_tree(records, "gdn.gate_beta.input_dt_bias", dt_bias)
        _record_tree(records, "gdn.gate_beta.input_alpha", alpha)
        _record_tree(records, "gdn.gate_beta.input_beta", beta)
        result = original_compute(a_log, dt_bias, alpha, beta)
        _record_tree(records, "gdn.gate_beta.g", result[0])
        _record_tree(records, "gdn.gate_beta.beta", result[1])
        return result

    original_compute = gdn._compute_g_and_beta
    _install_method(gdn, "_compute_g_and_beta", compute_g_beta, restorers)

    def gated_norm(self, core_output, gate):
        _record_tree(records, "gdn.gated_norm.core_output", core_output)
        _record_tree(records, "gdn.gated_norm.gate", gate)
        output = original_gated_norm(core_output, gate)
        _record_tree(records, "gdn.gated_norm.output", output)
        return output

    original_gated_norm = gdn._apply_gated_norm
    _install_method(gdn, "_apply_gated_norm", gated_norm, restorers)

    def install_bda_factory(attr: str, label: str):
        original = getattr(layer, attr)
        is_module = isinstance(original, nn.Module)

        def wrap_callable(factory):
            def wrapped_factory(training, fused):
                apply_bda = factory(training, fused)

                def apply(branch_with_bias, residual, probability):
                    _record_tree(records, f"{label}.branch", branch_with_bias)
                    _record_tree(records, f"{label}.residual", residual)
                    output = apply_bda(branch_with_bias, residual, probability)
                    _record_tree(records, f"{label}.output", output)
                    return output

                return apply

            return wrapped_factory

        if is_module:
            class TraceBDAFactory(nn.Module):
                def __init__(self, original_factory):
                    super().__init__()
                    self.original_factory = original_factory

                def forward(self, training, fused):
                    apply_bda = self.original_factory(training, fused)

                    def apply(branch_with_bias, residual, probability):
                        _record_tree(records, f"{label}.branch", branch_with_bias)
                        _record_tree(records, f"{label}.residual", residual)
                        output = apply_bda(branch_with_bias, residual, probability)
                        _record_tree(records, f"{label}.output", output)
                        return output

                    return apply

            replacement = TraceBDAFactory(original)
            setattr(layer, attr, replacement)
            restorers.append(("module", layer, attr, original))
        else:
            replacement = wrap_callable(original)
            object.__setattr__(layer, attr, replacement)
            restorers.append(("plain", layer, attr, original))

    install_bda_factory("self_attn_bda", "attention_residual")
    install_bda_factory("mlp_bda", "mlp_residual")

    # linear_fc2 receives the post-activation tensor, so this records the
    # actual activation output even when the activation is fused/function-based.
    def fc2_pre_hook(_module, args, kwargs):
        if args:
            _record_tree(records, "mlp.activation_output", args[0])
        elif kwargs:
            _record_tree(records, "mlp.activation_output", kwargs)

    handles.append(
        mlp.linear_fc2.register_forward_pre_hook(fc2_pre_hook, with_kwargs=True)
    )

    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
        for item in reversed(restorers):
            if item[0] == "method":
                _, obj, name, existed, previous = item
                if existed:
                    setattr(obj, name, previous)
                else:
                    delattr(obj, name)
            elif item[0] == "module":
                _, obj, name, original = item
                setattr(obj, name, original)
            else:
                _, obj, name, original = item
                object.__setattr__(obj, name, original)


@contextmanager
def _pytorch_gdn_primitives(
    precision: str, records: dict, *, capture_internal: bool = True
):
    """Use the same differentiable PyTorch GDN equations with selected IO dtypes."""
    import verl.experimental.tpr.gdn.model as seam

    if precision not in ("fp32", "bf16"):
        raise ValueError(precision)

    def conv(x, weight, bias, *, activation, initial_state, output_final_state=True):
        _record_tree(records, "gdn.conv.input", x)
        _record_tree(records, "gdn.conv.weight", weight)
        _record_tree(records, "gdn.conv.bias", bias)
        _record_tree(records, "gdn.conv.initial_state", initial_state)
        primitive_weight = weight.transpose(0, 1).contiguous()
        conv_trace = (
            (lambda name, tensor: _record_tree(
                records, f"gdn.conv.internal.{name}", tensor
            ))
            if capture_internal else None
        )
        if precision == "fp32":
            output, state = _torch_causal_conv1d_fp32(
                x,
                primitive_weight,
                bias,
                activation=activation,
                initial_state=initial_state,
                output_final_state=output_final_state,
                trace=conv_trace,
            )
        else:
            output, state = _torch_causal_conv1d_bf16(
                x,
                primitive_weight,
                bias,
                activation=activation,
                initial_state=initial_state,
                output_final_state=output_final_state,
                trace=lambda name, tensor: _record_tree(
                    records, f"gdn.conv.internal.{name}", tensor
                ),
            )
        _record_tree(records, "gdn.conv.output", output)
        _record_tree(records, "gdn.conv.final_state", state)
        return output, state

    def gdr(query, key, value, *, g, beta, initial_state, output_final_state=True):
        for name, tensor in (
            ("query", query), ("key", key), ("value", value),
            ("g", g), ("beta", beta), ("initial_state", initial_state),
        ):
            _record_tree(records, f"gdn.gdr.{name}", tensor)
        gdr_trace = (
            (lambda name, tensor: _record_tree(
                records, f"gdn.gdr.internal.{name}", tensor
            ))
            if capture_internal else None
        )
        if precision == "fp32":
            output, state = _torch_gated_delta_rule_fp32(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                chunk_size=64,
                trace=gdr_trace,
            )
        else:
            output, state = _torch_gated_delta_rule_bf16(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                chunk_size=64,
                trace=lambda name, tensor: _record_tree(
                    records, f"gdn.gdr.internal.{name}", tensor
                ),
            )
        _record_tree(records, "gdn.gdr.output", output)
        _record_tree(records, "gdn.gdr.final_state", state)
        return output, state

    with patch.object(seam, "_stage1_causal_conv1d", conv), patch.object(
        seam, "_stage1_gated_delta_rule", gdr
    ):
        yield


def _run_one_layer(model, layer_number: int, common_input_cpu: torch.Tensor, precision: str):
    device = next(model.parameters()).device
    dtype = torch.float32 if precision == "fp32" else BF16
    hidden = common_input_cpu.to(device=device, dtype=dtype)
    if hidden.ndim != 3 or hidden.shape[1] != 1:
        raise AssertionError(f"expected [sequence,1,hidden], got {tuple(hidden.shape)}")

    rotary = build_suffix_rotary_pos_emb(
        model.rotary_pos_emb,
        prefix_length=0,
        suffix_length=hidden.shape[0],
    )
    from verl.experimental.tpr.gdn.context import (
        GDNTPRAttentionContext,
        use_tpr_attention_context,
    )

    context = GDNTPRAttentionContext(
        prefix_length=0,
        suffix_length=hidden.shape[0],
        batch_size=1,
        past_key_values={},
        suffix_rotary_pos_emb=rotary,
        compact_new_kv=False,
        initial_gdn_states={},
        capture_gdn_final_state=True,
    )

    layer = model.decoder.layers[layer_number - 1]
    records = {}
    _record_tree(records, "layer.input", hidden)

    with (
        _capture_layer_intermediates(layer, records),
        _pytorch_gdn_primitives(precision, records),
        use_tpr_attention_context(context),
        torch.no_grad(),
    ):
        output, _ = layer(
            hidden,
            attention_mask=None,
            context=None,
            context_mask=None,
            rotary_pos_emb=rotary,
            rotary_pos_cos=None,
            rotary_pos_sin=None,
            rotary_pos_cos_sin=None,
            attention_bias=None,
            inference_context=None,
            packed_seq_params=None,
            sequence_len_offset=None,
            padding_mask=None,
        )

    context.assert_new_gdn_layers((layer_number,))
    state = context.new_gdn_states[layer_number]
    _record_tree(records, "layer.output", output)
    _record_tree(records, "state.conv_final", state.conv_state)
    _record_tree(records, "state.recurrent_final", state.recurrent_state)

    required_any = (
        ("input_norm.output", "input_norm.output.0"),
        ("gdn.in_proj.output.0", "gdn.in_proj.output"),
        ("gdn.conv.output",),
        ("gdn.qkv_prepare.query",),
        ("gdn.qkv_prepare.key",),
        ("gdn.qkv_prepare.value",),
        ("gdn.gate_beta.g",),
        ("gdn.gdr.output",),
        ("gdn.gated_norm.output",),
        ("gdn.out_proj.output.0", "gdn.out_proj.output"),
        ("attention_residual.output",),
        ("pre_mlp_norm.output", "pre_mlp_norm.output.0"),
        ("mlp.fc1.output.0", "mlp.fc1.output"),
        ("mlp.activation_output",),
        ("mlp.fc2.output.0", "mlp.fc2.output"),
        ("mlp_residual.output",),
        ("layer.output",),
    )
    missing = [
        "/".join(names) for names in required_any
        if not any(name in records for name in names)
    ]
    if missing:
        raise AssertionError(
            f"layer {layer_number}/{precision}: missing intermediate stages {missing}; "
            f"captured={list(records)}"
        )
    return records


def _capture_common_inputs(fp32_model, tokens):
    trace = _FocusedTrace(fp32_model, SELECTED_LAYERS)
    try:
        with _pytorch_gdn_primitives(
            "fp32", {}, capture_internal=False
        ), torch.no_grad():
            _forward(fp32_model, tokens, "full", trace)
        common = {}
        natural = {}
        for layer_number in SELECTED_LAYERS:
            natural_input = trace.records[("full", layer_number, "block")][0]
            natural[layer_number] = _cpu(natural_input)
            # Quantize once. FP32 and BF16 local runs then receive exactly the
            # same numeric values; only the compute/rounding path differs.
            common[layer_number] = _cpu(natural_input.to(BF16))
        return common, natural
    finally:
        trace.close()


def _assert_selected_weights(model, initial_state, layer_number: int):
    prefix = f"decoder.layers.{layer_number - 1}."
    checked = 0
    for name, parameter in model.named_parameters():
        if not name.startswith(prefix):
            continue
        expected = initial_state[name].to(dtype=parameter.dtype)
        if not torch.equal(parameter.detach().cpu(), expected):
            raise AssertionError(
                f"layer {layer_number} parameter initialization mismatch: {name}"
            )
        checked += 1
    if checked == 0:
        raise AssertionError(f"no parameters checked for layer {layer_number}")
    print(
        f"SINGLE_LAYER_WEIGHTS_EQUAL layer={layer_number} tensors={checked} "
        f"dtype={next(p.dtype for n,p in model.named_parameters() if n.startswith(prefix))}",
        flush=True,
    )


def _report_layer_pair(layer_number: int, fp32: dict, bf16: dict):
    print(
        f"SINGLE_LAYER_INPUT_EQUAL layer={layer_number} "
        f"max_abs={(fp32['layer.input'] - bf16['layer.input'].float()).abs().max().item():.9e}",
        flush=True,
    )
    if not torch.equal(fp32["layer.input"], bf16["layer.input"].float()):
        raise AssertionError(f"Layer {layer_number}: FP32/BF16 local inputs are not numerically equal")

    common = [name for name in fp32 if name in bf16]
    missing_bf16 = sorted(set(fp32) - set(bf16))
    missing_fp32 = sorted(set(bf16) - set(fp32))
    print(
        f"SINGLE_LAYER_TRACE_KEYS layer={layer_number} "
        f"common={len(common)} missing_bf16={missing_bf16} missing_fp32={missing_fp32}",
        flush=True,
    )

    for name in common:
        reference = fp32[name]
        actual = bf16[name]
        if not isinstance(reference, torch.Tensor) or not isinstance(actual, torch.Tensor):
            continue
        if reference.shape != actual.shape:
            print(
                f"SINGLE_LAYER_SHAPE_MISMATCH layer={layer_number} stage={name} "
                f"fp32={tuple(reference.shape)} bf16={tuple(actual.shape)}",
                flush=True,
            )
            continue
        _print_tensor_pair(
            f"SINGLE_LAYER/layer={layer_number}/{name}",
            reference,
            actual.float(),
        )
        print(
            f"SINGLE_LAYER_DTYPE/layer={layer_number}/{name} "
            f"fp32={reference.dtype} bf16={actual.dtype}",
            flush=True,
        )


def test_gdn_layer1_layer24_intermediate_precision(runtime):
    """B/C: fixed-input, stage-by-stage FP32 vs BF16 forward comparisons."""
    tokens = _make_tokens()

    # Save one canonical BF16 initialization, then promote exactly those values
    # for the FP32 model. Do not independently initialize the two baselines.
    init_model = _model(runtime, 24)
    weights = {
        name: (
            value.detach().cpu().clone()
            if isinstance(value, torch.Tensor)
            else copy.deepcopy(value)
        )
        for name, value in init_model.state_dict().items()
    }
    del init_model
    gc.collect()
    torch.npu.empty_cache()

    fp32_model = _build_fp32(runtime)
    fp32_model.load_state_dict(weights, strict=True)
    for layer_number in SELECTED_LAYERS:
        _assert_selected_weights(fp32_model, weights, layer_number)
    common_inputs, natural_inputs = _capture_common_inputs(fp32_model, tokens)

    fp32_records = {}
    for layer_number in SELECTED_LAYERS:
        fp32_records[layer_number] = _run_one_layer(
            fp32_model, layer_number, common_inputs[layer_number], "fp32"
        )
    del fp32_model
    gc.collect()
    torch.npu.empty_cache()

    bf16_model = _model(runtime, 24)
    bf16_model.load_state_dict(weights, strict=True)
    for layer_number in SELECTED_LAYERS:
        _assert_selected_weights(bf16_model, weights, layer_number)
    del weights
    bf16_records = {}
    for layer_number in SELECTED_LAYERS:
        bf16_records[layer_number] = _run_one_layer(
            bf16_model, layer_number, common_inputs[layer_number], "bf16"
        )
    del bf16_model
    gc.collect()
    torch.npu.empty_cache()

    for layer_number in SELECTED_LAYERS:
        label = "B" if layer_number == 1 else "C"
        print(
            f"===== SINGLE-LAYER INTERMEDIATE COMPARISON {label} "
            f"layer={layer_number} input=common_bf16_grid_from_fp32_natural =====",
            flush=True,
        )
        _print_tensor_pair(
            f"SINGLE_LAYER_INPUT_QUANTIZATION/layer={layer_number}",
            natural_inputs[layer_number],
            common_inputs[layer_number].float(),
        )
        _report_layer_pair(
            layer_number,
            fp32_records[layer_number],
            bf16_records[layer_number],
        )
        print(
            f"SINGLE_LAYER_INTERMEDIATE_COMPLETE case={label} layer={layer_number}",
            flush=True,
        )
