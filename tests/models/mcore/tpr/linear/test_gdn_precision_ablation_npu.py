"""Five targeted BF16/FP32 precision-boundary ablations for 24-layer GDN TPR.

All variants use the same BF16-initialized model, tokens, Full/Split protocol,
and PyTorch GDN references. These are diagnostics, not production changes.
"""
from __future__ import annotations

import gc
from contextlib import contextmanager
from types import MethodType
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from verl.utils.device import is_torch_npu_available

from . import _gdn_npu_test_utils as utils
from .test_gdn_deep_stateful_diagnostics_npu import _model
from .test_gdn_deep_stateful_diagnostics_npu import (
    _FocusedTrace,
    _forward,
    _grad_map,
    _logit_dy,
    _make_tokens,
    _named_parameters,
    _cpu,
)
from .test_gdn_deep_followup_npu import (
    _precision_report,
    _torch_causal_conv1d_fp32,
    _torch_gated_delta_rule_fp32,
)

if not is_torch_npu_available(check_device=True):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)

LAYERS = tuple(range(1, 25))
BF16 = torch.bfloat16


class _CastMasterToBF16(nn.Module):
    """Expose an FP32 master Parameter as a differentiable BF16 forward view."""

    def forward(self, master: torch.Tensor) -> torch.Tensor:
        return master.to(dtype=BF16)


def _build_bf16_model(runtime, *, fp32_residual_connection: bool = False):
    if not fp32_residual_connection:
        return _model(runtime, 24)

    original = utils.qwen35_config

    def config(**kwargs):
        cfg = original(**kwargs)
        if not hasattr(cfg, "fp32_residual_connection"):
            raise RuntimeError(
                "This Megatron TransformerConfig does not expose fp32_residual_connection"
            )
        cfg.fp32_residual_connection = True
        return cfg

    with patch.object(utils, "qwen35_config", config):
        model = _model(runtime, 24)
    if not model.config.fp32_residual_connection:
        raise AssertionError("FP32 residual connection was not enabled in the model config")
    return model


def _install_fp32_master_decoder_parameters(model) -> int:
    """Keep BF16 parameter views in forward; accumulate segment contributions on FP32 masters.

    In Split, each parameter is used by prefix and suffix graphs. The differentiable
    parametrization makes those graph contributions meet at one FP32 leaf instead
    of accumulating into a BF16 leaf. This tests FP32 master-gradient storage/
    accumulation; it does not change the precision of the BF16 GEMM backward kernel.
    """
    seen = set()
    count = 0
    for layer in model.decoder.layers:
        for module in layer.modules():
            for name, parameter in list(module._parameters.items()):
                if parameter is None or parameter.dtype != BF16:
                    continue
                if id(parameter) in seen:
                    raise AssertionError(
                        "Shared decoder parameter encountered; handle aliasing explicitly "
                        "before applying FP32 master parametrization"
                    )
                seen.add(id(parameter))
                parametrize.register_parametrization(
                    module, name, _CastMasterToBF16(), unsafe=True
                )
                master = module.parametrizations[name].original
                master.data = master.data.float()
                exposed = getattr(module, name)
                if master.dtype != torch.float32 or exposed.dtype != BF16:
                    raise AssertionError(
                        f"{name}: expected FP32 master/BF16 view, got "
                        f"{master.dtype}/{exposed.dtype}"
                    )
                count += 1
    if count == 0:
        raise AssertionError("No BF16 decoder parameters were parametrized")
    print(
        f"P1_MASTER_PARAMETERS count={count} master_dtype=torch.float32 "
        "forward_view_dtype=torch.bfloat16",
        flush=True,
    )
    return count


def _install_fp32_gdn_scalars(model) -> None:
    """P3: keep A_log/dt_bias as FP32 and compute beta sigmoid in FP32."""
    for layer in model.decoder.layers:
        gdn = layer.self_attention
        gdn.A_log.data = gdn.A_log.data.float()
        gdn.dt_bias.data = gdn.dt_bias.data.float()

        def compute_g_and_beta(self, a_log, dt_bias, alpha, beta):
            g = -a_log.float().exp() * F.softplus(alpha.float() + dt_bias.float())
            beta_fp32 = torch.sigmoid(beta.float())
            return g, beta_fp32

        gdn._compute_g_and_beta = MethodType(compute_g_and_beta, gdn)

    print(
        "P3_GDN_SCALARS A_log=fp32 dt_bias=fp32 alpha_projection=bf16 "
        "beta_sigmoid=fp32 g=fp32",
        flush=True,
    )


def _fp32_residual_bda_factory(training, fused):
    """Unfused FP32 Bias-Dropout-Add used only by the precision diagnostic."""
    def apply(x_with_bias, residual, probability):
        branch, bias = x_with_bias
        branch = branch.float()
        if bias is not None:
            branch = branch + bias.float()
        if probability:
            branch = F.dropout(branch, p=probability, training=training)
        return residual.float() + branch

    return apply


class _FP32ResidualBDAFactory(nn.Module):
    """Module wrapper for specs whose BDA factory is registered as a child module."""

    def forward(self, training, fused):
        return _fp32_residual_bda_factory(training, fused)


class _BF16InputNormWrapper(nn.Module):
    """Run an existing BF16-weight RMSNorm on a BF16 view of FP32 residual."""

    def __init__(self, norm: nn.Module, records: list, label: str):
        super().__init__()
        self.norm = norm
        self.records = records
        self.label = label

    def forward(self, hidden_states, *args, **kwargs):
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(
                f"{self.label} expected Tensor input, got {type(hidden_states)}"
            )
        input_dtype = hidden_states.dtype
        if input_dtype == torch.float32:
            norm_input = hidden_states.to(BF16)
        elif input_dtype == BF16:
            norm_input = hidden_states
        else:
            raise TypeError(
                f"{self.label} expected FP32 residual or BF16 boundary, got {input_dtype}"
            )
        output = self.norm(norm_input, *args, **kwargs)
        value = output[0] if isinstance(output, tuple) else output
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{self.label} returned unexpected output {type(value)}")
        if value.dtype != BF16:
            raise AssertionError(
                f"{self.label} must return BF16 branch output, got {value.dtype}"
            )
        self.records.append(
            (self.label, str(input_dtype), str(norm_input.dtype), str(value.dtype))
        )
        return output


@contextmanager
def _fp32_residual_boundary_scope(model, interval: int):
    """P2: FP32 residual accumulation with BF16 Norm/branch compute.

    The FP32 residual is retained by TransformerLayer before its Norm call.
    The Norm wrapper receives a BF16 view only for branch computation; this
    does not overwrite or downcast the separately held FP32 residual.
    The branch output is promoted for the residual add. Optional interval
    hooks round the completed block output back to BF16 every N layers.
    """
    if interval not in (4, 8, 24):
        raise ValueError(f"unsupported residual interval: {interval}")
    if not getattr(model.config, "fp32_residual_connection", False):
        raise AssertionError("P2 requires config.fp32_residual_connection=True")
    if model.config.hidden_dropout != 0 or model.config.attention_dropout != 0:
        raise AssertionError("P2 FP32 BDA diagnostic assumes zero dropout")

    handles = []
    originals = []
    norm_records = []
    boundaries = [
        number for number in range(1, len(model.decoder.layers) + 1)
        if number < len(model.decoder.layers) and number % interval == 0
    ]

    for number, layer in enumerate(model.decoder.layers, start=1):
        if not getattr(layer.config, "fp32_residual_connection", False):
            raise AssertionError(
                f"P2 layer {number} did not receive fp32_residual_connection=True"
            )

        # Replace the Norm modules, rather than relying on forward hooks.
        # The wrapper makes the actual NPU RMSNorm call BF16/BF16 while the
        # TransformerLayer still holds its original FP32 residual separately.
        for attr in ("input_layernorm", "pre_mlp_layernorm"):
            original_norm = getattr(layer, attr)
            if not isinstance(original_norm, nn.Module):
                raise TypeError(f"P2 {attr} is not an nn.Module: {type(original_norm)}")
            wrapper = _BF16InputNormWrapper(
                original_norm, norm_records, f"layer={number}/{attr}"
            )
            setattr(layer, attr, wrapper)
            originals.append((layer, attr, original_norm, "norm"))

        for attr in ("self_attn_bda", "mlp_bda"):
            original = getattr(layer, attr)
            if isinstance(original, nn.Module):
                replacement = _FP32ResidualBDAFactory()
                setattr(layer, attr, replacement)
                restore_kind = "module"
            else:
                replacement = _fp32_residual_bda_factory
                object.__setattr__(layer, attr, replacement)
                restore_kind = "plain"
            originals.append((layer, attr, original, restore_kind))

    # The last decoder hidden also enters the final RMSNorm. It is a BF16
    # branch boundary; do not send FP32 x with BF16 gamma to npu_rms_norm.
    decoder = model.decoder
    final_norm = getattr(decoder, "final_layernorm", None)
    if final_norm is not None:
        if not isinstance(final_norm, nn.Module):
            raise TypeError(f"P2 final_layernorm is not a module: {type(final_norm)}")
        setattr(
            decoder,
            "final_layernorm",
            _BF16InputNormWrapper(final_norm, norm_records, "decoder/final_layernorm"),
        )
        originals.append((decoder, "final_layernorm", final_norm, "norm"))

    def cast_layer_output(module, args, kwargs, output):
        if not isinstance(output, tuple) or not output or not isinstance(output[0], torch.Tensor):
            raise TypeError(
                f"expected TransformerLayer output tuple at residual boundary, got {type(output)}"
            )
        return (output[0].to(BF16), *output[1:])

    try:
        for number in boundaries:
            layer = model.decoder.layers[number - 1]
            handles.append(
                layer.register_forward_hook(cast_layer_output, with_kwargs=True)
            )
        print(
            f"P2_FP32_RESIDUAL interval={interval} bda_fp32=True "
            "norm_input_boundary=bf16 norm_weight=bf16 norm_output=bf16 "
            f"round_back_to_bf16_after_layers={boundaries}",
            flush=True,
        )
        yield
        if not norm_records:
            raise AssertionError("P2 did not execute the wrapped Norm modules")
        if any(record[2] != str(BF16) or record[3] != str(BF16) for record in norm_records):
            raise AssertionError(f"P2 Norm boundary was not BF16: {norm_records}")
        print(
            f"P2_NORM_BOUNDARY interval={interval} calls={len(norm_records)} "
            f"source_dtypes={sorted({record[1] for record in norm_records})} "
            "norm_inputs=['torch.bfloat16'] norm_outputs=['torch.bfloat16']",
            flush=True,
        )
    finally:
        for handle in handles:
            handle.remove()
        for module, attr, original, restore_kind in reversed(originals):
            setattr(module, attr, original)


@contextmanager
def _fp32_gated_norm_scope(model):
    """P5: FP32 GDR output and gated RMSNorm; cast only at BF16 out-projection input."""
    handles = []
    patched_layers = []
    norm_input_dtypes = []
    out_proj_input_dtypes = []

    def gated_norm(self, x, gate):
        norm_input_dtypes.append(str(x.dtype))
        x = x.reshape(-1, x.shape[-1]).float()
        gate = gate.reshape(-1, gate.shape[-1]).float()
        weight = self.out_norm.weight.float()
        eps = getattr(
            self.out_norm, "variance_epsilon", self.config.layernorm_epsilon
        )
        normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        normalized = normalized * weight
        return normalized * F.silu(gate)

    def cast_out_proj_input(module, args, kwargs):
        if args and isinstance(args[0], torch.Tensor):
            out_proj_input_dtypes.append(str(args[0].dtype))
            return (args[0].to(BF16), *args[1:]), kwargs
        updated = dict(kwargs)
        for key in ("input_", "input"):
            if isinstance(updated.get(key), torch.Tensor):
                out_proj_input_dtypes.append(str(updated[key].dtype))
                updated[key] = updated[key].to(BF16)
                return args, updated
        raise TypeError("Could not find the input tensor of GDN out_proj")

    try:
        for layer in model.decoder.layers:
            gdn = layer.self_attention
            gdn._apply_gated_norm = MethodType(gated_norm, gdn)
            patched_layers.append(gdn)
            handles.append(
                gdn.out_proj.register_forward_pre_hook(
                    cast_out_proj_input, with_kwargs=True
                )
            )
        yield {
            "norm_input_dtypes": norm_input_dtypes,
            "out_proj_input_dtypes": out_proj_input_dtypes,
        }
    finally:
        for handle in handles:
            handle.remove()
        for gdn in patched_layers:
            if "_apply_gated_norm" in gdn.__dict__:
                delattr(gdn, "_apply_gated_norm")


@contextmanager
def _pytorch_bf16_gdn_primitives(
    *,
    conv_output_fp32: bool = False,
    gdr_output_fp32: bool = False,
):
    """PyTorch GDN references with BF16 boundaries selected by the ablation."""
    import verl.experimental.tpr.gdn.model as seam

    records = {"conv": [], "gdr": []}

    def conv(x, weight, bias, **kwargs):
        output_fp32, state_fp32 = _torch_causal_conv1d_fp32(
            x.float(),
            weight.transpose(0, 1).contiguous().float(),
            None if bias is None else bias.float(),
            activation=kwargs["activation"],
            initial_state=(
                None if kwargs["initial_state"] is None
                else kwargs["initial_state"].float()
            ),
            output_final_state=kwargs.get("output_final_state", True),
        )
        output = output_fp32 if conv_output_fp32 else output_fp32.to(x.dtype)
        state = None if state_fp32 is None else state_fp32.to(x.dtype)
        records["conv"].append({
            "x": str(x.dtype),
            "weight": str(weight.dtype),
            "bias": None if bias is None else str(bias.dtype),
            "initial_state": (
                None if kwargs["initial_state"] is None
                else str(kwargs["initial_state"].dtype)
            ),
            "output": str(output.dtype),
            "state": None if state is None else str(state.dtype),
        })
        return output, state

    def gdr(query, key, value, *, g, beta, initial_state, output_final_state=True):
        output_fp32, state = _torch_gated_delta_rule_fp32(
            query.float(),
            key.float(),
            value.float(),
            g=g.float(),
            beta=beta.float(),
            initial_state=(
                None if initial_state is None else initial_state.float()
            ),
            output_final_state=output_final_state,
            chunk_size=64,
        )
        output = output_fp32 if gdr_output_fp32 else output_fp32.to(BF16)
        records["gdr"].append({
            "q": str(query.dtype),
            "k": str(key.dtype),
            "v": str(value.dtype),
            "g": str(g.dtype),
            "beta": str(beta.dtype),
            "initial_state": (
                None if initial_state is None else str(initial_state.dtype)
            ),
            "output": str(output.dtype),
            "state": None if state is None else str(state.dtype),
        })
        return output, state

    with patch.object(seam, "_stage1_causal_conv1d", conv), patch.object(
        seam, "_stage1_gated_delta_rule", gdr
    ):
        yield records


def _run_variant(model, tokens, mode, variant, *, full_dy=None,
                 conv_output_fp32=False, gdr_output_fp32=False):
    trace = _FocusedTrace(model, LAYERS)
    try:
        with _pytorch_bf16_gdn_primitives(
            conv_output_fp32=conv_output_fp32,
            gdr_output_fp32=gdr_output_fp32,
        ) as primitive_records:
            logits, tags, _, _ = _forward(model, tokens, mode, trace)
            dy = _logit_dy(logits, tokens) if full_dy is None else full_dy.to(
                device=logits.device, dtype=logits.dtype
            )
            named = [
                (name, parameter)
                for name, parameter in _named_parameters(model)
                if name.startswith("decoder.layers.")
            ]

            targets = {}
            for layer_number in LAYERS:
                for tag in tags:
                    x, y = trace.records[(tag, layer_number, "block")]
                    targets[id(x)] = x
                    targets[id(y)] = y
            target_values = tuple(targets.values())
            gradients = torch.autograd.grad(
                logits,
                (*target_values, *(parameter for _, parameter in named)),
                grad_outputs=dy,
                allow_unused=False,
            )
            by_id = dict(zip(targets.keys(), gradients[:len(target_values)], strict=True))

            snapshot = {}
            for layer_number in LAYERS:
                pairs = [trace.records[(tag, layer_number, "block")] for tag in tags]
                xs = [pair[0] for pair in pairs]
                ys = [pair[1] for pair in pairs]
                cat = lambda values: values[0] if len(values) == 1 else torch.cat(values, dim=0)
                snapshot[(layer_number, "x")] = _cpu(cat(xs))
                snapshot[(layer_number, "y")] = _cpu(cat(ys))
                snapshot[(layer_number, "dx")] = _cpu(
                    cat([by_id[id(tensor)] for tensor in xs])
                )
                snapshot[(layer_number, "dy")] = _cpu(
                    cat([by_id[id(tensor)] for tensor in ys])
                )

            expected_calls = len(tags) * len(LAYERS)
            if len(primitive_records["conv"]) != expected_calls:
                raise AssertionError(
                    f"{variant}/{mode}: Conv calls={len(primitive_records['conv'])}, "
                    f"expected={expected_calls}"
                )
            if len(primitive_records["gdr"]) != expected_calls:
                raise AssertionError(
                    f"{variant}/{mode}: GDR calls={len(primitive_records['gdr'])}, "
                    f"expected={expected_calls}"
                )

            if variant == "p3_gdn_scalars" and any(
                record["beta"] != "torch.float32"
                for record in primitive_records["gdr"]
            ):
                raise AssertionError("P3 beta did not reach the GDR reference in FP32")
            if variant == "p4_conv_to_gdr":
                if any(record["output"] != "torch.float32" for record in primitive_records["conv"]):
                    raise AssertionError("P4 Conv output was not retained in FP32")
                if any(
                    record[key] != "torch.float32"
                    for record in primitive_records["gdr"]
                    for key in ("q", "k", "v")
                ):
                    raise AssertionError("P4 Q/K/V did not reach GDR in FP32")
                if any(record["output"] != "torch.bfloat16" for record in primitive_records["gdr"]):
                    raise AssertionError("P4 GDR output should remain BF16")
            if variant == "p5_gdr_to_norm" and any(
                record["output"] != "torch.float32"
                for record in primitive_records["gdr"]
            ):
                raise AssertionError("P5 GDR output was not retained in FP32")

            if variant.startswith("p2_residual_"):
                interval = int(variant.rsplit("_", 1)[1])
                boundaries = {
                    number for number in range(1, len(LAYERS))
                    if number % interval == 0
                }
                for tag in tags:
                    for layer_number in LAYERS:
                        _, layer_output = trace.records[(tag, layer_number, "block")]
                        expected_dtype = (
                            BF16 if layer_number in boundaries else torch.float32
                        )
                        if layer_output.dtype != expected_dtype:
                            raise AssertionError(
                                f"P2 interval={interval} {tag}/layer={layer_number}: "
                                f"expected output {expected_dtype}, got {layer_output.dtype}"
                            )

            if variant == "p1_master_grad":
                if any(parameter.dtype != torch.float32 for _, parameter in named):
                    raise AssertionError("P1 decoder master parameters must all be FP32")
                if any(gradient.dtype != torch.float32 for gradient in gradients[len(target_values):]):
                    raise AssertionError("P1 gradients did not reach FP32 master parameters")
            elif variant == "p3_gdn_scalars":
                for name, parameter in named:
                    expected_dtype = (
                        torch.float32
                        if name.endswith("A_log") or name.endswith("dt_bias")
                        else BF16
                    )
                    if parameter.dtype != expected_dtype:
                        raise AssertionError(
                            f"P3 {name}: expected {expected_dtype}, got {parameter.dtype}"
                        )
            elif any(parameter.dtype != BF16 for _, parameter in named):
                raise AssertionError(
                    f"{variant}: expected BF16 decoder parameters outside P1/P3"
                )

            if logits.dtype not in (BF16, torch.float32):
                raise AssertionError(f"unexpected logits dtype: {logits.dtype}")
            if not torch.isfinite(logits).all().item() or not torch.isfinite(dy).all().item():
                raise AssertionError(f"{variant}/{mode}: non-finite logits or dY")

            for tag in tags:
                for layer_number in LAYERS:
                    x, y = trace.records[(tag, layer_number, "block")]
                    print(
                        f"ABLATION_ACTIVATION_DTYPE/{variant}/{mode}/{tag}/layer={layer_number} "
                        f"x={x.dtype} y={y.dtype}",
                        flush=True,
                    )

            grad_dtype_counts = {}
            for gradient in gradients[len(target_values):]:
                grad_dtype_counts[str(gradient.dtype)] = (
                    grad_dtype_counts.get(str(gradient.dtype), 0) + 1
                )
            print(
                f"ABLATION_CORE/{variant}/{mode} logits={logits.dtype} dY={dy.dtype} "
                f"parameter_dtypes={grad_dtype_counts} "
                f"conv_calls={len(primitive_records['conv'])} "
                f"gdr_calls={len(primitive_records['gdr'])}",
                flush=True,
            )
            print(
                f"ABLATION_PRIMITIVE_DTYPES/{variant}/{mode} "
                f"conv_first={primitive_records['conv'][0]} "
                f"gdr_first={primitive_records['gdr'][0]}",
                flush=True,
            )

            return {
                "logits": _cpu(logits),
                "dy": _cpu(dy),
                "trace": snapshot,
                "params": _grad_map(
                    named, gradients[len(target_values):], f"{variant}/{mode}"
                ),
            }
    finally:
        trace.close()


VARIANTS = [
    pytest.param("p1_master_grad", id="p1_master_grad"),
    pytest.param("p2_residual_4", id="p2_residual_4"),
    pytest.param("p2_residual_8", id="p2_residual_8"),
    pytest.param("p2_residual_24", id="p2_residual_24"),
    pytest.param("p3_gdn_scalars", id="p3_gdn_scalars"),
    pytest.param("p4_conv_to_gdr", id="p4_conv_to_gdr"),
    pytest.param("p5_gdr_to_norm", id="p5_gdr_to_norm"),
]


@pytest.mark.parametrize("variant", VARIANTS)
def test_24_layer_gdn_precision_ablation(runtime, variant):
    """Run one of five precision-boundary experiments (P2 has 4/8/24-layer spans)."""
    interval = None
    residual_mode = variant.startswith("p2_residual_")
    if residual_mode:
        interval = int(variant.rsplit("_", 1)[1])

    model = _build_bf16_model(
        runtime, fp32_residual_connection=residual_mode
    )
    tokens = _make_tokens()
    try:
        residual_scope = (
            _fp32_residual_boundary_scope(model, interval)
            if residual_mode else _null_scope()
        )
        with residual_scope:
            if variant == "p1_master_grad":
                _install_fp32_master_decoder_parameters(model)
            elif variant == "p3_gdn_scalars":
                _install_fp32_gdn_scalars(model)

            if variant == "p5_gdr_to_norm":
                with _fp32_gated_norm_scope(model) as norm_records:
                    full = _run_variant(
                        model, tokens, "full", variant, gdr_output_fp32=True
                    )
                    split = _run_variant(
                        model, tokens, "split", variant, full_dy=full["dy"],
                        gdr_output_fp32=True,
                    )
                if not norm_records["norm_input_dtypes"] or set(
                    norm_records["norm_input_dtypes"]
                ) != {"torch.float32"}:
                    raise AssertionError(
                        f"P5 gated norm did not receive FP32: {norm_records}"
                    )
                if not norm_records["out_proj_input_dtypes"] or set(
                    norm_records["out_proj_input_dtypes"]
                ) != {"torch.float32"}:
                    raise AssertionError(
                        f"P5 out_proj did not receive FP32 before boundary cast: {norm_records}"
                    )
                print(
                    f"P5_NORM_BOUNDARY norm_inputs={len(norm_records['norm_input_dtypes'])} "
                    f"out_proj_inputs={len(norm_records['out_proj_input_dtypes'])} "
                    "out_proj_cast=bf16",
                    flush=True,
                )
            else:
                full = _run_variant(
                    model,
                    tokens,
                    "full",
                    variant,
                    conv_output_fp32=(variant == "p4_conv_to_gdr"),
                )
                split = _run_variant(
                    model,
                    tokens,
                    "split",
                    variant,
                    full_dy=full["dy"],
                    conv_output_fp32=(variant == "p4_conv_to_gdr"),
                )

            _precision_report(f"PRECISION_ABLATION/{variant}", full, split)
            print(
                f"GDN_PRECISION_ABLATION_COMPLETE variant={variant} "
                f"logits_dtype={full['logits'].dtype}",
                flush=True,
            )
    finally:
        del model
        gc.collect()
        torch.npu.empty_cache()


@contextmanager
def _null_scope():
    yield
