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

"""Exercise the real GPTModel, TPR attention and VERL PPO batch adapter."""

import os
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist


def _cpu_attention(q, k, v, *, softmax_scale=None, dropout_p=0.0):
    # Only the CANN rectangular kernel needs substitution on CPU.
    mask = torch.ones(len(q), len(k), dtype=torch.bool).tril(len(k) - len(q))
    y = torch.nn.functional.scaled_dot_product_attention(
        *(x.permute(1, 2, 0, 3) for x in (q, k, v)),
        attn_mask=mask,
        scale=softmax_scale,
        dropout_p=dropout_p,
    )
    return y.permute(2, 0, 1, 3).reshape(len(q), 1, -1)


def _model(pp, device, dtype):
    from megatron.core import parallel_state
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.transformer.transformer_config import TransformerConfig

    from verl.models.mcore.tpr.attention import TPRSelfAttention

    config = TransformerConfig(
        num_layers=4,
        hidden_size=32,
        ffn_hidden_size=64,
        num_attention_heads=2,
        num_query_groups=2,
        kv_channels=16,
        normalization="LayerNorm",
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
        use_cpu_initialization=True,
        params_dtype=dtype,
        pipeline_dtype=dtype,
        autocast_dtype=dtype,
        bf16=dtype == torch.bfloat16,
        pipeline_model_parallel_size=pp,
        apply_rope_fusion=False,
        bias_dropout_fusion=False,
        masked_softmax_fusion=False,
    )
    spec = get_gpt_layer_local_spec(normalization="LayerNorm")
    spec.submodules.self_attention.module = TPRSelfAttention
    rank = parallel_state.get_pipeline_model_parallel_rank()
    return GPTModel(
        config=config,
        transformer_layer_spec=spec,
        vocab_size=64,
        max_sequence_length=64,
        pre_process=rank == 0,
        post_process=rank == pp - 1,
        parallel_output=False,
        share_embeddings_and_output_weights=False,
        position_embedding_type="rope",
    ).to(device=device, dtype=dtype)


def _run(model, batch, ppo):
    from verl.workers.engine.megatron.tpr.adapter import run_tpr_forward_backward_batch

    events = []

    def finish(modules, num_tokens, force_all_reduce=False):
        assert force_all_reduce and num_tokens is None and modules[0] is model
        events.append("finish")

    @contextmanager
    def no_sync():
        events.append("enter")
        yield
        events.append("exit")

    model.config.no_sync_func = no_sync
    model.config.finalize_model_grads_func = finish
    model.config.tpr_enabled = True
    # Isolate the actual adapter from optimizer and DDP. Each rank holds its
    # own independent reference. Only PP communicates during this test.
    engine = SimpleNamespace(
        module=[model],
        engine_config=model.config,
        get_data_parallel_size=lambda: 1,
        get_data_parallel_group=lambda: None,
        model_config=SimpleNamespace(mtp=SimpleNamespace(enable=False)),
        enable_routing_replay=False,
    )
    data = dict(batch)
    data["tpr_trajectory_keys"] = [f"sample_tpr_{i}" for i in range(len(batch["input_ids"]))]
    data["input_ids"] = torch.nested.nested_tensor(batch["input_ids"], layout=torch.jagged)
    result = run_tpr_forward_backward_batch(engine, data, ppo)
    assert events == ["enter", "exit", "finish"]
    return result["loss"][0], engine._tpr_captured_log_probs


def _global_name(model, name):
    if not name.startswith("decoder.layers."):
        return name
    parts = name.split(".")
    layer = model.decoder.layers[int(parts[2])]
    parts[2] = str(layer.layer_number - 1)
    return ".".join(parts)


@contextmanager
def _parallel(pp, device):
    from megatron.core import parallel_state

    parallel_state.initialize_model_parallel(pipeline_model_parallel_size=pp, create_gloo_process_groups=False)
    try:
        if device.type == "npu":
            from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

            model_parallel_cuda_manual_seed(867)
        yield
    finally:
        parallel_state.destroy_model_parallel()


def check_megatron(device, dtypes, make_batch, expanded, ppo):
    if device.type == "npu":
        with patch.object(sys, "argv", [sys.argv[0]]):
            from mindspeed.megatron_adaptor import repatch

        from mindspeed.args_utils import get_full_args

        vars(get_full_args()).pop("", None)
        repatch({"context_parallel_size": 1})
    from megatron.core import tensor_parallel

    from verl.models.mcore.tpr import attention

    size, rank = dist.get_world_size(), dist.get_rank()
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, TPR_MIN_SHARED_PREFIX_TOKENS="2"))
        if device.type == "cpu":
            # Megatron uses the CUDA device for RoPE buffers and forks the
            # CUDA RNG even when attention dropout is disabled.
            stack.enter_context(patch.object(torch.cuda, "current_device", return_value=device))
            stack.enter_context(patch.object(tensor_parallel.get_cuda_rng_tracker(), "fork", side_effect=nullcontext))
            stack.enter_context(patch.object(attention, "rectangular_causal_attention", _cpu_attention))
        for dtype in dtypes:
            torch.manual_seed(867)
            batches = [make_batch(leaves_only)[0] for leaves_only in (False, True)]
            refs = []
            with _parallel(1, device):
                full = _model(1, device, dtype)
                params = dict(full.named_parameters())
                for batch in batches:
                    full.zero_grad(set_to_none=True)
                    target, values = expanded(full, batch, device, 1.0, causal_mask=True)
                    full_grads = {n: p.grad.detach().clone() for n, p in params.items()}
                    full.zero_grad(set_to_none=True)
                    loss, lp = _run(full, batch, ppo)
                    tol = 2e-6 if dtype == torch.float32 else 0.04
                    assert abs(target.item() - loss) <= tol
                    assert lp.keys() == values.keys()
                    assert max(abs(lp[k] - values[k]) for k in lp) <= tol
                    grads = {n: p.grad.detach().clone() for n, p in params.items()}
                    for n, g in grads.items():
                        torch.testing.assert_close(g, full_grads[n], atol=tol, rtol=tol)
                    refs.append((loss, lp, grads, full_grads, target.item()))
            with _parallel(size, device):
                stage = _model(size, device, dtype)
                local = {_global_name(stage, n): p for n, p in stage.named_parameters()}
                optimizer = torch.optim.SGD(stage.parameters(), lr=0.01)
                for batch, (ref, lp, grads, full_grads, target) in zip(batches, refs, strict=True):
                    with torch.no_grad():
                        for n, p in local.items():
                            p.copy_(params[n])
                    optimizer.zero_grad(set_to_none=True)
                    loss, actual = _run(stage, batch, ppo)
                    assert abs(loss - ref) <= 1e-6
                    assert actual == (lp if stage.post_process else {})
                    for n, p in local.items():
                        torch.testing.assert_close(p.grad, grads[n], atol=1e-6, rtol=1e-6)
                    gap = max((p.grad - grads[n]).abs().max().item() for n, p in local.items())
                    delta = torch.cat([(p.grad.float() - full_grads[n].float()).flatten() for n, p in local.items()])
                    original = torch.cat([full_grads[n].float().flatten() for n in local])
                    rel = (delta.norm() / original.norm()).item()
                    assert rel < (1e-5 if dtype == torch.float32 else 0.08), rel
                    optimizer.step()
                    for n, p in local.items():
                        updated = params[n].detach().add(grads[n], alpha=-0.01)
                        torch.testing.assert_close(p, updated, atol=1e-6, rtol=1e-6)
                    print(
                        f"PASS Megatron PP={size} rank={rank} {dtype} tokens={len(lp)} "
                        f"pp1_grad_max={gap:.3e} pp1_loss_gap={abs(loss - ref):.3e} "
                        f"full_loss_gap={abs(loss - target):.3e} full_grad_rel_l2={rel:.3e}",
                        flush=True,
                    )
