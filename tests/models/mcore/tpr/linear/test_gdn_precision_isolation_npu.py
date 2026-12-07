"""D1-D3 local precision-isolation diagnostics for Qwen3.5 GDN.

D1: isolate GDN in_proj with identical numeric inputs and identical BF16-origin
    weights; separately report input-rounding and projection-compute effects.
D2: isolate GDR with identical BF16 Q/K/V/Beta and FP32 G inputs; compare
    PyTorch FP32 reference, PyTorch BF16-boundary reference, and native BF16
    Triton kernel. The PyTorch BF16 wrapper intentionally uses FP32 internals.
D3: isolate SwiGLU with identical numeric FC1 pre-activation; compare FP32 and
    BF16 activation arithmetic, separately from FC1 output quantization.

These tests complement (do not repeat) the natural 24-layer A and fixed-input
Layer1/Layer24 B/C experiments.
"""
from __future__ import annotations

import copy
import gc

import pytest
import torch
import torch.nn.functional as F

from verl.utils.device import is_torch_npu_available

from .test_gdn_deep_stateful_diagnostics_npu import (
    _cpu,
    _make_tokens,
    _model,
    _print_tensor_pair,
)
from .test_gdn_deep_followup_npu import (
    _build_fp32,
    _torch_gated_delta_rule_bf16,
    _torch_gated_delta_rule_fp32,
)
from .test_gdn_layer_intermediate_precision_npu import (
    SELECTED_LAYERS,
    _assert_selected_weights,
    _capture_common_inputs,
    _run_one_layer,
)

if not is_torch_npu_available(check_device=True):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)

BF16 = torch.bfloat16


def _tensor_leaves(value, prefix="output"):
    leaves = {}
    if isinstance(value, torch.Tensor):
        leaves[prefix] = value
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            leaves.update(_tensor_leaves(item, f"{prefix}.{index}"))
    elif isinstance(value, dict):
        for key, item in value.items():
            leaves.update(_tensor_leaves(item, f"{prefix}.{key}"))
    return leaves


def _compare_tensor_trees(label, reference, actual):
    ref = _tensor_leaves(reference)
    got = _tensor_leaves(actual)
    if set(ref) != set(got):
        raise AssertionError(
            f"{label}: output structure differs; reference={sorted(ref)}, actual={sorted(got)}"
        )
    for name in sorted(ref):
        if ref[name].shape != got[name].shape:
            raise AssertionError(
                f"{label}/{name}: shape differs "
                f"{tuple(ref[name].shape)} vs {tuple(got[name].shape)}"
            )
        _print_tensor_pair(
            f"{label}/{name}",
            ref[name].detach().float().cpu(),
            got[name].detach().float().cpu(),
        )


@pytest.fixture(scope="module")
def d123_data(runtime):
    """One canonical BF16 initialization plus FP32 natural inputs/local traces."""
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

    tokens = _make_tokens()
    common_inputs, natural_inputs = _capture_common_inputs(fp32_model, tokens)
    local_records = {
        layer_number: _run_one_layer(
            fp32_model, layer_number, common_inputs[layer_number], "fp32"
        )
        for layer_number in SELECTED_LAYERS
    }

    yield {
        "model": fp32_model,
        "weights": weights,
        "natural_inputs": natural_inputs,
        "common_inputs": common_inputs,
        "records": local_records,
        "device": runtime.device,
    }

    del local_records, fp32_model, weights
    gc.collect()
    torch.npu.empty_cache()


def test_d1_gdn_in_projection_fixed_input(d123_data, runtime):
    """D1: isolate input quantization from FP32-vs-BF16 projection arithmetic."""
    fp32_model = d123_data["model"]
    bf16_model = _model(runtime, 24)
    bf16_model.load_state_dict(d123_data["weights"], strict=True)

    try:
        for layer_number in SELECTED_LAYERS:
            _assert_selected_weights(
                bf16_model, d123_data["weights"], layer_number
            )
            records = d123_data["records"][layer_number]
            natural_input = records["gdn.in_proj.input"].to(
                device=runtime.device, dtype=torch.float32
            )
            common_bf16 = natural_input.to(BF16)
            common_fp32 = common_bf16.float()

            fp32_projection = (
                fp32_model.decoder.layers[layer_number - 1]
                .self_attention.in_proj
            )
            bf16_projection = (
                bf16_model.decoder.layers[layer_number - 1]
                .self_attention.in_proj
            )

            with torch.no_grad():
                fp32_natural_output = fp32_projection(natural_input)
                fp32_common_output = fp32_projection(common_fp32)
                bf16_common_output = bf16_projection(common_bf16)

            print(
                f"D1_INPUT layer={layer_number} "
                f"natural_dtype={natural_input.dtype} "
                f"common_fp32_dtype={common_fp32.dtype} "
                f"common_bf16_dtype={common_bf16.dtype} "
                f"common_input_equal={torch.equal(common_fp32, common_bf16.float())}",
                flush=True,
            )
            if not torch.equal(common_fp32, common_bf16.float()):
                raise AssertionError(f"D1 layer {layer_number}: common inputs differ")

            # First comparison: only the input was rounded to BF16; the same
            # FP32 projection module and FP32 weights are used on both sides.
            _compare_tensor_trees(
                f"D1/layer={layer_number}/input_quantization",
                fp32_natural_output,
                fp32_common_output,
            )
            # Second comparison: same numeric BF16-grid input, but projection
            # weights and GEMM execution follow FP32 vs BF16 model dtypes.
            _compare_tensor_trees(
                f"D1/layer={layer_number}/fixed_input_projection",
                fp32_common_output,
                bf16_common_output,
            )

            fp32_params = dict(fp32_projection.named_parameters())
            bf16_params = dict(bf16_projection.named_parameters())
            if set(fp32_params) != set(bf16_params):
                raise AssertionError(f"D1 layer {layer_number}: projection parameter keys differ")
            for name in fp32_params:
                if not torch.equal(
                    fp32_params[name].detach().cpu(),
                    bf16_params[name].detach().cpu().float(),
                ):
                    raise AssertionError(
                        f"D1 layer {layer_number}: projection weight mismatch {name}"
                    )

            print(
                f"D1_PROJECTION_COMPLETE layer={layer_number} "
                f"fp32_param_dtype={next(iter(fp32_params.values())).dtype} "
                f"bf16_param_dtype={next(iter(bf16_params.values())).dtype}",
                flush=True,
            )
    finally:
        del bf16_model
        gc.collect()
        torch.npu.empty_cache()


def test_d2_gdr_fixed_inputs_native_vs_pytorch(d123_data, runtime):
    """D2: hold Q/K/V/G/Beta fixed; inspect PyTorch internals and native GDR."""
    from mindspeed_ops.api.triton.chunk_gated_delta_rule import chunk_gated_delta_rule

    for layer_number in SELECTED_LAYERS:
        records = d123_data["records"][layer_number]
        device = runtime.device

        # Quantize Q/K/V/Beta exactly once. Both PyTorch references receive the
        # same numeric values; G and recurrent state remain FP32 by contract.
        q = records["gdn.gdr.query"].to(device=device, dtype=BF16)
        k = records["gdn.gdr.key"].to(device=device, dtype=BF16)
        v = records["gdn.gdr.value"].to(device=device, dtype=BF16)
        g = records["gdn.gdr.g"].to(device=device, dtype=torch.float32)
        beta = records["gdn.gdr.beta"].to(device=device, dtype=BF16)

        if not all(torch.isfinite(t).all().item() for t in (q, k, v, g, beta)):
            raise AssertionError(f"D2 layer {layer_number}: non-finite GDR input")

        fp32_internal = {}
        bf16_internal = {}

        def save_trace(target):
            return lambda name, tensor: target.__setitem__(
                name, tensor.detach().cpu().clone()
            )

        with torch.no_grad():
            fp32_output, fp32_state = _torch_gated_delta_rule_fp32(
                q.float(),
                k.float(),
                v.float(),
                g=g,
                beta=beta.float(),
                initial_state=None,
                output_final_state=True,
                chunk_size=64,
                trace=save_trace(fp32_internal),
            )
            bf16_output, bf16_state = _torch_gated_delta_rule_bf16(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=True,
                chunk_size=64,
                trace=save_trace(bf16_internal),
            )
            native_output, native_state = chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=True,
                chunk_size=64,
                head_first=False,
                use_qk_l2norm_in_kernel=False,
            )

        if set(fp32_internal) != set(bf16_internal):
            raise AssertionError(
                f"D2 layer {layer_number}: PyTorch internal trace keys differ"
            )
        for name in sorted(fp32_internal):
            _print_tensor_pair(
                f"D2/layer={layer_number}/same_fp32_internal/{name}",
                fp32_internal[name],
                bf16_internal[name],
            )
            if not torch.equal(fp32_internal[name], bf16_internal[name]):
                raise AssertionError(
                    f"D2 layer {layer_number}: PyTorch BF16 wrapper changed "
                    f"the FP32 internal value at {name}"
                )

        _print_tensor_pair(
            f"D2/layer={layer_number}/output_rounding_only",
            fp32_output.detach().float().cpu(),
            bf16_output.detach().float().cpu(),
        )
        _print_tensor_pair(
            f"D2/layer={layer_number}/state_rounding_only",
            fp32_state.detach().float().cpu(),
            bf16_state.detach().float().cpu(),
        )
        _print_tensor_pair(
            f"D2/layer={layer_number}/native_vs_pytorch_bf16_output",
            native_output.detach().float().cpu(),
            bf16_output.detach().float().cpu(),
        )
        _print_tensor_pair(
            f"D2/layer={layer_number}/native_vs_pytorch_fp32_state",
            native_state.detach().float().cpu(),
            fp32_state.detach().float().cpu(),
        )

        if bf16_output.dtype != BF16:
            raise AssertionError(f"D2 BF16 reference output dtype is {bf16_output.dtype}")
        if not torch.equal(fp32_state, bf16_state):
            raise AssertionError(
                f"D2 layer {layer_number}: FP32/BF16 PyTorch wrapper states differ"
            )
        if native_output.dtype != BF16:
            raise AssertionError(f"D2 native output dtype is {native_output.dtype}")
        if fp32_state.dtype != torch.float32 or bf16_state.dtype != torch.float32:
            raise AssertionError("D2 PyTorch recurrent states must remain FP32")
        if native_state.dtype != torch.float32:
            raise AssertionError(f"D2 native recurrent state dtype is {native_state.dtype}")

        print(
            f"D2_GDR_COMPLETE layer={layer_number} "
            f"qkv_beta=bf16 g=fp32 state=fp32 "
            f"pytorch_internal_keys={len(fp32_internal)} "
            f"native_output={native_output.dtype} native_state={native_state.dtype}",
            flush=True,
        )


def _swiglu_intermediates(x, *, activation, clamp_value, linear_offset):
    if x.shape[-1] % 2:
        raise AssertionError(f"SwiGLU input last dim must be even, got {x.shape[-1]}")
    gate, linear = torch.chunk(x, 2, dim=-1)
    if clamp_value is not None:
        gate = gate.clamp(max=clamp_value)
        linear = linear.clamp(min=-clamp_value, max=clamp_value)
    activated_gate = activation(gate)
    output = activated_gate * (linear + linear_offset)
    return {
        "gate_pre_activation": gate,
        "linear_branch": linear,
        "silu_gate": activated_gate,
        "swiglu_output": output,
    }


def test_d3_swiglu_fixed_fc1_output(d123_data):
    """D3: hold FC1 pre-activation fixed; isolate SwiGLU dtype arithmetic."""
    model = d123_data["model"]
    config = model.config

    if not config.gated_linear_unit:
        raise AssertionError("D3 expects gated_linear_unit=True")
    if getattr(config, "activation_func_tanh_clamp_scale", None) is not None:
        raise AssertionError("D3 does not implement tanh-clamped SwiGLU")
    if getattr(config, "activation_func_tanh_clamp_scale_linear", None) is not None:
        raise AssertionError("D3 does not implement linear tanh clamp")
    if getattr(config, "activation_func", None) is not F.silu:
        raise AssertionError(
            f"D3 expects F.silu activation, got {getattr(config, 'activation_func', None)}"
        )

    activation = F.silu
    clamp_value = getattr(config, "activation_func_clamp_value", None)
    linear_offset = getattr(config, "glu_linear_offset", 0.0) or 0.0

    for layer_number in SELECTED_LAYERS:
        records = d123_data["records"][layer_number]
        fc1_output = records["mlp.fc1.output.0"].to(
            device=d123_data["device"], dtype=torch.float32
        )
        fc1_bias = records.get("mlp.fc1.output.1")
        if fc1_bias is not None:
            fc1_output = fc1_output + fc1_bias.to(
                device=fc1_output.device, dtype=torch.float32
            )

        common_bf16 = fc1_output.to(BF16)
        common_fp32 = common_bf16.float()

        fp32_natural = _swiglu_intermediates(
            fc1_output,
            activation=activation,
            clamp_value=clamp_value,
            linear_offset=linear_offset,
        )
        fp32_common = _swiglu_intermediates(
            common_fp32,
            activation=activation,
            clamp_value=clamp_value,
            linear_offset=linear_offset,
        )
        bf16_common = _swiglu_intermediates(
            common_bf16,
            activation=activation,
            clamp_value=clamp_value,
            linear_offset=linear_offset,
        )

        _print_tensor_pair(
            f"D3/layer={layer_number}/fc1_input_quantization",
            fc1_output.detach().float().cpu(),
            common_fp32.detach().float().cpu(),
        )
        _print_tensor_pair(
            f"D3/layer={layer_number}/activation_effect_of_fc1_rounding",
            fp32_natural["swiglu_output"].detach().float().cpu(),
            fp32_common["swiglu_output"].detach().float().cpu(),
        )
        for name in fp32_common:
            _print_tensor_pair(
                f"D3/layer={layer_number}/fixed_input/{name}",
                fp32_common[name].detach().float().cpu(),
                bf16_common[name].detach().float().cpu(),
            )
        print(
            f"D3_SWIGLU_COMPLETE layer={layer_number} "
            f"input_dtype={common_bf16.dtype} activation=F.silu "
            f"output_fp32={fp32_common['swiglu_output'].dtype} "
            f"output_bf16={bf16_common['swiglu_output'].dtype}",
            flush=True,
        )
