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

"""GDN TPR execution matrix on Ascend.

Four-layer matrix:
  * pure GDN: Native Full / Stateful Full / Stateful Split
  * pure FA:  Native Full / Stateful Full / Stateful Split
  * Hybrid 3 GDN + 1 FA: Native Full / Stateful Full / Stateful Split

Twenty-four-layer matrix:
  * Qwen3.5 Hybrid 18 GDN + 6 FA: Stateful Full / Stateful Split

The same TPR-wrapped model instance is reused across execution modes. With no
TPR context, its wrappers delegate to native MindSpeed/Megatron forward paths.
With a TPR context, GDN uses stateful MindSpeed-Ops and FA uses external KV.

The test requires fla_npu so the Native MindSpeed GDN route is explicit and
audited before any numerical comparison. It reports diagnostics; it does not
apply a universal numerical pass threshold.

Run from the verl repository root after installing the A2 fla_npu wheel::

    export TPR_ENABLE_GDN=1
    torchrun --master_addr=127.0.0.1 --master_port=29576 --nproc_per_node=1 \\
      -m pytest -s -v tests/models/mcore/tpr/linear/test_gdn_execution_matrix_npu.py
"""

from __future__ import annotations

from contextlib import contextmanager
import inspect

import pytest
import torch
import torch.nn.functional as F

from verl.utils.device import is_torch_npu_available

from ._gdn_npu_test_utils import (
    VOCAB_SIZE,
    assert_attention_pattern,
    assert_hybrid_architecture,
    make_qwen35_model,
)

if not is_torch_npu_available(check_device=True):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)


SEQUENCE_LENGTH = 128
PREFIX_LENGTH = 64
EXECUTION_MODES = ("native_full", "stateful_full", "stateful_split")


def _seed_model_parallel(seed: int) -> None:
    torch.manual_seed(seed)
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(seed)


def _source_file(function) -> str:
    try:
        function = inspect.unwrap(function)
        return inspect.getsourcefile(function) or inspect.getfile(function)
    except (TypeError, OSError):
        return repr(function)


def _assert_fla_npu_native_route() -> None:
    """Fail fast unless MindSpeed's Native GDN is patched to the fla_npu route."""
    try:
        import fla_npu
    except ImportError as exc:
        raise RuntimeError(
            "This execution matrix requires fla_npu. Install the A2 wheel first; "
            "see the test instructions and the experiment handoff."
        ) from exc

    loader = getattr(fla_npu, "load_ascendc_opapi_libraries", None)
    if callable(loader):
        loader()

    import mindspeed.core.ssm.gated_delta_net as native_gdn

    import importlib.metadata
    import torch
    import torch_npu  # noqa: F401

    conv_source = _source_file(native_gdn.causal_conv1d)
    gdr_source = _source_file(native_gdn.chunk_gated_delta_rule)
    try:
        torch_npu_version = importlib.metadata.version("torch-npu")
    except importlib.metadata.PackageNotFoundError:
        torch_npu_version = "unknown"
    required_ops = (
        "npu_causal_conv1d",
        "npu_recompute_w_u_fwd",
        "npu_chunk_gated_delta_rule_fwd_h",
        "npu_chunk_fwd_o",
        "npu_chunk_bwd_dv_local",
        "npu_chunk_gated_delta_rule_bwd_dhu",
        "npu_chunk_bwd_dqkwg",
        "npu_prepare_wy_repr_bwd_da",
        "npu_prepare_wy_repr_bwd_full",
    )
    missing_ops = []
    for op_name in required_ops:
        try:
            getattr(torch.ops.npu, op_name)
        except AttributeError:
            missing_ops.append(op_name)
    print("\n===== NATIVE MINDSPEED GDN BACKEND ROUTE =====", flush=True)
    print(f"fla_npu={getattr(fla_npu, '__file__', 'unknown')}", flush=True)
    print(f"HAVE_FLA={getattr(native_gdn, 'HAVE_FLA', None)}", flush=True)
    print(f"torch={torch.__version__} torch_npu={torch_npu_version}", flush=True)
    print(f"Native CausalConv={conv_source}", flush=True)
    print(f"Native GDR={gdr_source}", flush=True)
    print(f"Native dispatcher ops={len(required_ops) - len(missing_ops)}/{len(required_ops)}", flush=True)
    if missing_ops:
        raise RuntimeError(
            "Native MindSpeed GDN requires torch.ops.npu operators that are not "
            f"registered: {missing_ops}. Check torch_npu against the FLA-NPU "
            "GDN-fix minimum and the installed CANN version before running."
        )
    if not getattr(native_gdn, "HAVE_FLA", False):
        raise RuntimeError("MindSpeed did not import the installed FLA package")
    if "npu_causal_conv1d.py" not in conv_source:
        raise RuntimeError(
            "Native MindSpeed CausalConv is not patched to "
            "mindspeed.core.ssm.ops.npu_causal_conv1d; refusing to run a "
            "mislabelled fla_npu experiment."
        )
    if "flash_gated_delta_rule.py" not in gdr_source:
        raise RuntimeError(
            "Native MindSpeed GDR is not patched to "
            "mindspeed.core.ssm.ops.flash_gated_delta_rule; refusing to run a "
            "mislabelled fla_npu experiment."
        )


def _tensor_metrics(reference: torch.Tensor, actual: torch.Tensor) -> dict:
    reference = reference.detach().double().cpu().reshape(-1)
    actual = actual.detach().double().cpu().reshape(-1)
    if reference.shape != actual.shape:
        raise AssertionError(
            f"tensor shape mismatch: {tuple(reference.shape)} vs {tuple(actual.shape)}"
        )
    difference = actual - reference
    ref_norm = torch.linalg.vector_norm(reference)
    actual_norm = torch.linalg.vector_norm(actual)
    diff_norm = torch.linalg.vector_norm(difference)
    if ref_norm.item() == 0.0 and actual_norm.item() == 0.0:
        cosine = 1.0
    else:
        cosine = (
            torch.dot(reference, actual)
            / (ref_norm * actual_norm).clamp_min(1e-30)
        ).clamp(-1.0, 1.0).item()
    return {
        "relative_l2": (diff_norm / ref_norm.clamp_min(1e-30)).item(),
        "cosine": cosine,
        "norm_ratio": (actual_norm / ref_norm.clamp_min(1e-30)).item(),
        "max_abs": difference.abs().max().item() if difference.numel() else 0.0,
    }


def _gradient_map_metrics(reference: dict, actual: dict) -> dict:
    if reference.keys() != actual.keys():
        raise AssertionError(
            f"gradient keys differ: missing={reference.keys() - actual.keys()}, "
            f"unexpected={actual.keys() - reference.keys()}"
        )
    ref_sq = actual_sq = diff_sq = dot = 0.0
    worst_name = None
    worst_relative = -1.0
    for name in reference:
        ref = reference[name].detach().double().cpu()
        got = actual[name].detach().double().cpu()
        if ref.shape != got.shape:
            raise AssertionError(f"{name}: gradient shape mismatch")
        ref_sq += torch.sum(ref.square()).item()
        actual_sq += torch.sum(got.square()).item()
        diff_sq += torch.sum((got - ref).square()).item()
        dot += torch.sum(ref * got).item()
        local = (
            torch.linalg.vector_norm(got - ref)
            / torch.linalg.vector_norm(ref).clamp_min(1e-30)
        ).item()
        if local > worst_relative:
            worst_name = name
            worst_relative = local
    ref_norm = ref_sq ** 0.5
    actual_norm = actual_sq ** 0.5
    cosine = (
        1.0
        if ref_norm == 0.0 and actual_norm == 0.0
        else max(-1.0, min(1.0, dot / max(ref_norm * actual_norm, 1e-30)))
    )
    return {
        "relative_l2": diff_sq ** 0.5 / max(ref_norm, 1e-30),
        "cosine": cosine,
        "norm_ratio": actual_norm / max(ref_norm, 1e-30),
        "worst_name": worst_name,
        "worst_relative_l2": worst_relative,
    }


def _print_tensor_pair(label: str, reference, actual) -> None:
    if reference is None or actual is None:
        print(f"{label}=missing", flush=True)
        return
    metrics = _tensor_metrics(reference, actual)
    print(
        f"{label} relative_l2={metrics['relative_l2']:.9e} "
        f"cosine={metrics['cosine']:.9f} "
        f"norm_ratio={metrics['norm_ratio']:.9f} "
        f"max_abs={metrics['max_abs']:.9e}",
        flush=True,
    )


def _print_gradient_pair(label: str, reference: dict, actual: dict) -> None:
    if not reference:
        print(f"{label}=no_parameters", flush=True)
        return
    metrics = _gradient_map_metrics(reference, actual)
    print(
        f"{label} tensors={len(reference)} "
        f"relative_l2={metrics['relative_l2']:.9e} "
        f"cosine={metrics['cosine']:.9f} "
        f"norm_ratio={metrics['norm_ratio']:.9f} "
        f"worst={metrics['worst_name']}:{metrics['worst_relative_l2']:.9e}",
        flush=True,
    )


def _first_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        for item in value.values():
            found = _first_tensor(item)
            if found is not None:
                return found
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _first_tensor(item)
            if found is not None:
                return found
    return None


class _LayerTrace:
    """Capture block, attention and FFN inputs/outputs for every decoder layer."""

    def __init__(self, model):
        self.records = {}
        self.active_tag = None
        self.handles = []
        for layer_index, layer in enumerate(model.decoder.layers, start=1):
            for component, module in (
                ("block", layer),
                ("attention", layer.self_attention),
                ("ffn", layer.mlp),
            ):
                self.handles.append(
                    module.register_forward_hook(
                        self._make_hook(layer_index, component),
                        with_kwargs=True,
                    )
                )

    def _make_hook(self, layer_index, component):
        def hook(module, inputs, kwargs, output):
            if self.active_tag is None:
                return
            input_tensor = _first_tensor(inputs)
            if input_tensor is None:
                input_tensor = _first_tensor(kwargs)
            output_tensor = _first_tensor(output)
            if input_tensor is None or output_tensor is None:
                raise RuntimeError(
                    f"cannot trace layer={layer_index} component={component}: "
                    f"positional_args={len(inputs)}, keyword_args={tuple(kwargs)}"
                )
            key = (self.active_tag, layer_index, component)
            if key in self.records:
                raise RuntimeError(f"duplicate layer trace record: {key}")
            self.records[key] = {"input": input_tensor, "output": output_tensor}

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
        tags = set(tags)
        self.records = {
            key: value for key, value in self.records.items() if key[0] not in tags
        }

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _layer_numbers(model):
    gdn_layers = []
    fa_layers = []
    for layer in model.decoder.layers:
        attention = layer.self_attention
        layer_number = attention.layer_number
        if getattr(attention, "tpr_state_kind", None) == "gdn":
            gdn_layers.append(layer_number)
        else:
            fa_layers.append(layer_number)
    return tuple(gdn_layers), tuple(fa_layers)


def _run_stateful_segment(
    model,
    tokens,
    *,
    tag,
    position_start,
    prefix_length,
    past_key_values,
    initial_gdn_states,
    gdn_layer_numbers,
    fa_layer_numbers,
    trace,
):
    from verl.experimental.tpr.gdn.context import (
        GDNTPRAttentionContext,
        use_tpr_attention_context,
    )
    from verl.models.mcore.tpr.context import TPRAttentionContext
    from verl.workers.engine.megatron.tpr.executor import build_suffix_rotary_pos_emb

    device = next(model.parameters()).device
    tokens = tokens.to(device=device, dtype=torch.long)
    suffix_length = tokens.numel()
    position_ids = (
        torch.arange(suffix_length, device=device, dtype=torch.long)
        .add(position_start)
        .unsqueeze(0)
    )
    context_kwargs = dict(
        prefix_length=prefix_length,
        suffix_length=suffix_length,
        batch_size=1,
        past_key_values=past_key_values,
        suffix_rotary_pos_emb=build_suffix_rotary_pos_emb(
            model.rotary_pos_emb,
            prefix_length=position_start,
            suffix_length=suffix_length,
        ),
        compact_new_kv=False,
    )
    if gdn_layer_numbers:
        context = GDNTPRAttentionContext(
            **context_kwargs,
            initial_gdn_states=initial_gdn_states,
            capture_gdn_final_state=True,
        )
    else:
        context = TPRAttentionContext(**context_kwargs)

    with trace.capture(tag), use_tpr_attention_context(context):
        logits = model(
            input_ids=tokens.unsqueeze(0),
            position_ids=position_ids,
            attention_mask=None,
        )
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise AssertionError(
            f"expected logits [batch, sequence, vocab], got {type(logits).__name__}"
        )
    if tuple(logits.shape[:2]) != (1, suffix_length):
        raise AssertionError(
            f"unexpected segment logits shape {tuple(logits.shape)}, "
            f"expected (1, {suffix_length}, vocab)"
        )
    if gdn_layer_numbers:
        context.assert_new_gdn_layers(gdn_layer_numbers)
    context.assert_new_kv_layers(fa_layer_numbers)
    return context, logits


def _snapshot_context(context, gdn_layer_numbers, fa_layer_numbers):
    gdn = {}
    if gdn_layer_numbers:
        for layer_number in gdn_layer_numbers:
            state = context.new_gdn_states[layer_number]
            gdn[layer_number] = (
                state.conv_state.detach().cpu().clone(),
                state.recurrent_state.detach().cpu().clone(),
            )
    kv = {}
    for layer_number in fa_layer_numbers:
        key, value = context.new_key_values[layer_number]
        kv[layer_number] = (
            key.detach().cpu().clone(),
            value.detach().cpu().clone(),
        )
    return {"gdn": gdn, "kv": kv}


def _snapshot_split_context(
    prefix_context,
    suffix_context,
    gdn_layer_numbers,
    fa_layer_numbers,
):
    gdn = {}
    if gdn_layer_numbers:
        for layer_number in gdn_layer_numbers:
            state = suffix_context.new_gdn_states[layer_number]
            gdn[layer_number] = (
                state.conv_state.detach().cpu().clone(),
                state.recurrent_state.detach().cpu().clone(),
            )
    kv = {}
    for layer_number in fa_layer_numbers:
        prefix_key, prefix_value = prefix_context.new_key_values[layer_number]
        suffix_key, suffix_value = suffix_context.new_key_values[layer_number]
        kv[layer_number] = (
            torch.cat((prefix_key, suffix_key), dim=0).detach().cpu().clone(),
            torch.cat((prefix_value, suffix_value), dim=0).detach().cpu().clone(),
        )
    return {"gdn": gdn, "kv": kv}


def _run_execution_path(
    model,
    tokens,
    mode,
    *,
    gdn_layer_numbers,
    fa_layer_numbers,
    trace,
):
    device = next(model.parameters()).device
    if mode == "native_full":
        tokens_device = tokens.to(device=device, dtype=torch.long)
        position_ids = torch.arange(
            tokens_device.numel(), device=device, dtype=torch.long
        ).unsqueeze(0)
        with trace.capture("native_full"):
            logits = model(
                input_ids=tokens_device.unsqueeze(0),
                position_ids=position_ids,
                attention_mask=None,
            )
        return logits, ("native_full",), None

    if mode == "stateful_full":
        context, logits = _run_stateful_segment(
            model,
            tokens,
            tag="stateful_full",
            position_start=0,
            prefix_length=0,
            past_key_values={},
            initial_gdn_states={},
            gdn_layer_numbers=gdn_layer_numbers,
            fa_layer_numbers=fa_layer_numbers,
            trace=trace,
        )
        return (
            logits,
            ("stateful_full",),
            _snapshot_context(context, gdn_layer_numbers, fa_layer_numbers),
        )

    if mode == "stateful_split":
        prefix_tokens = tokens[:PREFIX_LENGTH]
        suffix_tokens = tokens[PREFIX_LENGTH:]
        prefix_context, prefix_logits = _run_stateful_segment(
            model,
            prefix_tokens,
            tag="split_prefix",
            position_start=0,
            prefix_length=0,
            past_key_values={},
            initial_gdn_states={},
            gdn_layer_numbers=gdn_layer_numbers,
            fa_layer_numbers=fa_layer_numbers,
            trace=trace,
        )
        suffix_context, suffix_logits = _run_stateful_segment(
            model,
            suffix_tokens,
            tag="split_suffix",
            position_start=PREFIX_LENGTH,
            prefix_length=PREFIX_LENGTH,
            past_key_values=dict(prefix_context.new_key_values),
            initial_gdn_states=dict(getattr(prefix_context, "new_gdn_states", {})),
            gdn_layer_numbers=gdn_layer_numbers,
            fa_layer_numbers=fa_layer_numbers,
            trace=trace,
        )
        logits = torch.cat((prefix_logits, suffix_logits), dim=1)
        return (
            logits,
            ("split_prefix", "split_suffix"),
            _snapshot_split_context(
                prefix_context,
                suffix_context,
                gdn_layer_numbers,
                fa_layer_numbers,
            ),
        )

    raise ValueError(f"unknown execution mode: {mode}")


def _collect_path_result(
    model,
    logits,
    tokens,
    trace,
    tags,
    final_state,
    reference_dy,
):
    token_losses = F.cross_entropy(
        logits[0, :-1].float(),
        tokens[1:].to(logits.device),
        reduction="none",
    )
    loss = token_losses.mean()
    logprobs = -token_losses.detach().cpu()

    selected = {
        key: record for key, record in trace.records.items() if key[0] in set(tags)
    }
    expected_records = len(tags) * len(model.decoder.layers) * 3
    if len(selected) != expected_records:
        raise AssertionError(
            f"layer trace incomplete: expected {expected_records}, got {len(selected)}"
        )

    trace_tensors = {}
    for record in selected.values():
        for field in ("input", "output"):
            tensor = record[field]
            if tensor.requires_grad:
                trace_tensors.setdefault(id(tensor), tensor)
    parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    targets = [
        *trace_tensors.values(),
        *(parameter for _, parameter in parameters),
    ]

    if reference_dy is None:
        reference_dy_device = torch.autograd.grad(
            loss, logits, retain_graph=True
        )[0].detach()
    else:
        reference_dy_device = reference_dy.to(
            device=logits.device,
            dtype=logits.dtype,
        )

    natural = torch.autograd.grad(
        loss,
        targets,
        allow_unused=True,
        retain_graph=True,
    )
    fixed = torch.autograd.grad(
        logits,
        targets,
        grad_outputs=reference_dy_device,
        allow_unused=True,
        retain_graph=False,
    )

    natural_by_id = {
        id(tensor): gradient
        for tensor, gradient in zip(targets, natural, strict=True)
        if id(tensor) in trace_tensors
    }
    fixed_by_id = {
        id(tensor): gradient
        for tensor, gradient in zip(targets, fixed, strict=True)
        if id(tensor) in trace_tensors
    }

    trace_snapshot = {}
    for key, record in selected.items():
        trace_snapshot[key] = {}
        for field in ("input", "output"):
            tensor = record[field]
            trace_snapshot[key][field] = tensor.detach().cpu().clone()
            for kind, gradients in (
                ("natural_grad", natural_by_id),
                ("fixed_grad", fixed_by_id),
            ):
                gradient = gradients.get(id(tensor))
                trace_snapshot[key][f"{field}_{kind}"] = (
                    None if gradient is None else gradient.detach().cpu().clone()
                )

    parameter_offset = len(trace_tensors)
    natural_parameters = {}
    fixed_parameters = {}
    natural_unused = []
    fixed_unused = []
    for index, (name, parameter) in enumerate(parameters):
        natural_gradient = natural[parameter_offset + index]
        fixed_gradient = fixed[parameter_offset + index]
        if natural_gradient is None:
            natural_unused.append(name)
            natural_parameters[name] = torch.zeros_like(parameter.detach()).cpu()
        else:
            natural_parameters[name] = natural_gradient.detach().cpu().clone()
        if fixed_gradient is None:
            fixed_unused.append(name)
            fixed_parameters[name] = torch.zeros_like(parameter.detach()).cpu()
        else:
            fixed_parameters[name] = fixed_gradient.detach().cpu().clone()

    return {
        "loss": loss.detach().cpu(),
        "logprobs": logprobs,
        "logits": logits.detach().cpu().clone(),
        "trace": trace_snapshot,
        "natural_parameters": natural_parameters,
        "fixed_parameters": fixed_parameters,
        "natural_unused": natural_unused,
        "fixed_unused": fixed_unused,
        "reference_dy": reference_dy_device.detach().cpu().clone(),
        "final_state": final_state,
    }


def _run_modes(model, tokens, modes, gdn_layer_numbers, fa_layer_numbers):
    trace = _LayerTrace(model)
    results = {}
    reference_dy = None
    try:
        for mode in modes:
            model.zero_grad(set_to_none=True)
            logits, tags, final_state = _run_execution_path(
                model,
                tokens,
                mode,
                gdn_layer_numbers=gdn_layer_numbers,
                fa_layer_numbers=fa_layer_numbers,
                trace=trace,
            )
            result = _collect_path_result(
                model,
                logits,
                tokens,
                trace,
                tags,
                final_state,
                reference_dy,
            )
            if reference_dy is None:
                reference_dy = result["reference_dy"]
            results[mode] = result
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
            del logits
            if hasattr(torch.npu, "synchronize"):
                torch.npu.synchronize()
            if hasattr(torch.npu, "empty_cache"):
                torch.npu.empty_cache()
    finally:
        trace.close()
    return results


def _trace_tensor(result, mode, layer_number, component, field):
    if mode == "stateful_split":
        prefix = result["trace"][("split_prefix", layer_number, component)][field]
        suffix = result["trace"][("split_suffix", layer_number, component)][field]
        if prefix is None or suffix is None:
            return None
        return torch.cat((prefix, suffix), dim=0)
    return result["trace"][(mode, layer_number, component)][field]


def _parameter_subset(parameters, prefix):
    return {
        name: tensor
        for name, tensor in parameters.items()
        if name.startswith(prefix)
    }


def _report_state_pair(label, reference, actual, gdn_layer_numbers, fa_layer_numbers):
    for layer_number in gdn_layer_numbers:
        for state_index, state_name in enumerate(("conv", "recurrent")):
            _print_tensor_pair(
                f"{label}/gdn_layer={layer_number}/{state_name}_state",
                reference["gdn"][layer_number][state_index],
                actual["gdn"][layer_number][state_index],
            )
    for layer_number in fa_layer_numbers:
        for state_index, state_name in enumerate(("key", "value")):
            _print_tensor_pair(
                f"{label}/fa_layer={layer_number}/{state_name}_state",
                reference["kv"][layer_number][state_index],
                actual["kv"][layer_number][state_index],
            )


def _report_pair(
    label,
    reference_mode,
    actual_mode,
    results,
    *,
    num_layers,
    gdn_layer_numbers,
    fa_layer_numbers,
):
    reference = results[reference_mode]
    actual = results[actual_mode]
    print(f"\n===== {label} =====", flush=True)
    loss_abs = abs((actual["loss"] - reference["loss"]).item())
    loss_relative = loss_abs / max(abs(reference["loss"].item()), 1e-30)
    print(
        f"{label}/loss native={reference['loss'].item():.9f} "
        f"actual={actual['loss'].item():.9f} "
        f"abs_diff={loss_abs:.9e} relative_diff={loss_relative:.9e}",
        flush=True,
    )
    _print_tensor_pair(
        f"{label}/target_logprob",
        reference["logprobs"],
        actual["logprobs"],
    )
    _print_tensor_pair(
        f"{label}/logits",
        reference["logits"],
        actual["logits"],
    )
    _print_gradient_pair(
        f"{label}/natural/all_parameters",
        reference["natural_parameters"],
        actual["natural_parameters"],
    )
    _print_gradient_pair(
        f"{label}/fixed_reference_dY/all_parameters",
        reference["fixed_parameters"],
        actual["fixed_parameters"],
    )

    for layer_number in range(1, num_layers + 1):
        attention_type = "GDN" if layer_number in gdn_layer_numbers else "FA"
        for component in ("block", "attention", "ffn"):
            _print_tensor_pair(
                f"{label}/layer={layer_number}/{attention_type}/{component}/output_forward",
                _trace_tensor(
                    reference, reference_mode, layer_number, component, "output"
                ),
                _trace_tensor(
                    actual, actual_mode, layer_number, component, "output"
                ),
            )
            for gradient_kind in ("natural_grad", "fixed_grad"):
                _print_tensor_pair(
                    f"{label}/layer={layer_number}/{attention_type}/{component}/input_{gradient_kind}",
                    _trace_tensor(
                        reference,
                        reference_mode,
                        layer_number,
                        component,
                        f"input_{gradient_kind}",
                    ),
                    _trace_tensor(
                        actual,
                        actual_mode,
                        layer_number,
                        component,
                        f"input_{gradient_kind}",
                    ),
                )

        layer_prefix = f"decoder.layers.{layer_number - 1}."
        ref_layer = _parameter_subset(reference["natural_parameters"], layer_prefix)
        act_layer = _parameter_subset(actual["natural_parameters"], layer_prefix)
        _print_gradient_pair(
            f"{label}/layer={layer_number}/{attention_type}/natural_parameters",
            ref_layer,
            act_layer,
        )
        for component, suffix in (
            ("attention", "self_attention."),
            ("ffn", "mlp."),
        ):
            ref_group = _parameter_subset(ref_layer, layer_prefix + suffix)
            act_group = _parameter_subset(act_layer, layer_prefix + suffix)
            _print_gradient_pair(
                f"{label}/layer={layer_number}/{attention_type}/{component}_parameters",
                ref_group,
                act_group,
            )

    if reference["final_state"] is not None and actual["final_state"] is not None:
        _report_state_pair(
            label,
            reference["final_state"],
            actual["final_state"],
            gdn_layer_numbers,
            fa_layer_numbers,
        )


def _make_tokens():
    return (
        (torch.arange(SEQUENCE_LENGTH, dtype=torch.long) * 31 + 7) % VOCAB_SIZE
    ).contiguous()


def test_four_layer_three_structures_three_execution_paths(runtime):
    """Run 3 execution paths x 3 four-layer attention structures."""
    _assert_fla_npu_native_route()
    structures = (
        ("pure_gdn", (1, 1, 1, 1)),
        ("pure_fa", (0, 0, 0, 0)),
        ("hybrid_3gdn_1fa", (1, 1, 1, 0)),
    )
    tokens = _make_tokens()
    for structure_index, (structure_name, pattern) in enumerate(structures):
        print(
            f"\n\n######## FOUR-LAYER STRUCTURE: {structure_name} "
            f"pattern={pattern} ########",
            flush=True,
        )
        _seed_model_parallel(360400 + structure_index)
        model = make_qwen35_model(
            runtime,
            cp_size=1,
            tpr=True,
            num_layers=4,
            attention_pattern=pattern,
        )
        model.train()
        if getattr(model.config, "deterministic_mode", False):
            raise AssertionError("fla_npu Native GDR route requires deterministic_mode=False")
        if model.config.attention_dropout != 0 or model.config.hidden_dropout != 0:
            raise AssertionError("four-layer execution matrix requires dropout=0")
        assert_attention_pattern(model, pattern)
        gdn_layer_numbers, fa_layer_numbers = _layer_numbers(model)
        if len(gdn_layer_numbers) + len(fa_layer_numbers) != 4:
            raise AssertionError("four-layer attention pattern did not cover all layers")
        results = _run_modes(
            model,
            tokens,
            EXECUTION_MODES,
            gdn_layer_numbers,
            fa_layer_numbers,
        )
        _report_pair(
            f"{structure_name}/Native Full vs Stateful Full",
            "native_full",
            "stateful_full",
            results,
            num_layers=4,
            gdn_layer_numbers=gdn_layer_numbers,
            fa_layer_numbers=fa_layer_numbers,
        )
        _report_pair(
            f"{structure_name}/Stateful Full vs Stateful Split",
            "stateful_full",
            "stateful_split",
            results,
            num_layers=4,
            gdn_layer_numbers=gdn_layer_numbers,
            fa_layer_numbers=fa_layer_numbers,
        )
        _report_pair(
            f"{structure_name}/Native Full vs Stateful Split",
            "native_full",
            "stateful_split",
            results,
            num_layers=4,
            gdn_layer_numbers=gdn_layer_numbers,
            fa_layer_numbers=fa_layer_numbers,
        )
        del results, model
        if hasattr(torch.npu, "empty_cache"):
            torch.npu.empty_cache()

    print(
        "FOUR_LAYER_3_STRUCTURES_3_PATHS_COMPLETE "
        "structures=3 execution_paths=3 sequence=128 prefix=64 suffix=64",
        flush=True,
    )


def test_24_layer_hybrid_18gdn_6fa_stateful_full_vs_split(runtime):
    """Run Stateful Full vs Stateful Split on the normal 18-GDN/6-FA model."""
    _assert_fla_npu_native_route()
    print("\n\n######## 24-LAYER HYBRID: 18 GDN + 6 FA ########", flush=True)
    _seed_model_parallel(360424)
    model = make_qwen35_model(
        runtime,
        cp_size=1,
        tpr=True,
        num_layers=24,
        attention_pattern=None,
    )
    model.train()
    if getattr(model.config, "deterministic_mode", False):
        raise AssertionError("fla_npu Native GDR route requires deterministic_mode=False")
    if model.config.attention_dropout != 0 or model.config.hidden_dropout != 0:
        raise AssertionError("24-layer execution matrix requires dropout=0")
    gdn_layers, fa_layers = assert_hybrid_architecture(model)
    gdn_layer_numbers = tuple(layer.self_attention.layer_number for layer in gdn_layers)
    fa_layer_numbers = tuple(layer.self_attention.layer_number for layer in fa_layers)
    if len(gdn_layer_numbers) != 18 or len(fa_layer_numbers) != 6:
        raise AssertionError(
            f"expected 18 GDN + 6 FA, got {len(gdn_layer_numbers)} GDN + {len(fa_layer_numbers)} FA"
        )
    print(
        f"24-layer pattern GDN={gdn_layer_numbers} FA={fa_layer_numbers}",
        flush=True,
    )

    results = _run_modes(
        model,
        _make_tokens(),
        ("stateful_full", "stateful_split"),
        gdn_layer_numbers,
        fa_layer_numbers,
    )
    _report_pair(
        "24-layer Stateful Full vs Stateful Split",
        "stateful_full",
        "stateful_split",
        results,
        num_layers=24,
        gdn_layer_numbers=gdn_layer_numbers,
        fa_layer_numbers=fa_layer_numbers,
    )
    print(
        "TWENTY_FOUR_LAYER_HYBRID_STATEFUL_FULL_VS_SPLIT_COMPLETE "
        "layers=24 gdn=18 fa=6 sequence=128 prefix=64 suffix=64",
        flush=True,
    )
