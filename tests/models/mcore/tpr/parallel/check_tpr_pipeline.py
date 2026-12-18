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

"""Check TPR PP2/PP4 against full trajectories and TPR PP1.

From the repository root, with the training dependencies installed::

    PYTHONPATH=. torchrun --master-addr 127.0.0.1 --master-port 29541 --nproc-per-node 2 \
        tests/models/mcore/tpr/parallel/check_tpr_pipeline.py --backend gloo --megatron

Repeat with 4 processes. Use hccl on Ascend, or tprstore for a CPU host that
cannot initialize Gloo. The default gate uses a four-layer reference decoder.
--megatron additionally runs the production PPO entry with a small GPTModel.
"""

from __future__ import annotations

import argparse
import copy
import os
from collections import defaultdict
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn

from verl.models.mcore.tpr.context import get_tpr_attention_context
from verl.workers.engine.megatron.tpr.executor import SegmentExecutor, prepare_replay_model
from verl.workers.engine.megatron.tpr.objective import SegmentPPOObjectiveAdapter
from verl.workers.engine.megatron.tpr.pipeline import PipelineSegmentExecutor, PipelineStage
from verl.workers.engine.megatron.tpr.state import KVStack
from verl.workers.engine.megatron.tpr.tree import build_tree_execution_plans
from verl.workers.utils.padding import no_padding_2_padding

LAYERS, HIDDEN, VOCAB = 4, 32, 64


def make_batch(leaves_only):
    # One wide window, a deeper subtree sandwiched between leaves, a duplicate,
    # an internal terminal, a pruned branch and a separate single-node tree.
    rows = [[1, 2, 3, 4, i, *range(30, 30 + i - 4)] for i in range(5, 12)]
    rows += [
        [1, 2, 12, 13],
        [1, 2, 14, 15, 16, 17, 18, 19],
        [1, 2, 14, 15, 16, 17, 20, 21, 22],
        [1, 2, 14, 15, 23, 24],
        [1, 2, 25, 26, 27],
        rows[0],
        [1, 2, 3, 4],
        [1, 2, 28, 29],
        [50, 51, 52, 53],
    ]
    rows = [torch.tensor(row) for row in rows]
    masks = [torch.ones(len(row) - 2, dtype=torch.bool) for row in rows]
    masks[-2].zero_()
    if leaves_only:
        for i, mask in enumerate(masks):
            mask[:-1] = False
            if i == len(masks) - 3:
                mask.zero_()  # Internal terminal.
    batch = {
        "input_ids": rows,
        "prompts": [row[:2] for row in rows],
        "responses": [row[2:] for row in rows],
        "response_mask": masks,
        "old_log_probs": [-4.1 + torch.randn(len(m)) * 0.2 for m in masks],
        "advantages": [torch.randn(len(m)) for m in masks],
        "batch_num_tokens": sum(int(mask.sum()) for mask in masks),
        "tpr_capture_log_probs": True,
        "dp_size": 1,
    }
    forest = build_tree_execution_plans(
        tuple(f"sample_tpr_{i}" for i in range(len(rows))),
        batch,
        min_shared_prefix_tokens=2,
    )
    assert forest.logical_loss_tokens == batch["batch_num_tokens"]
    return batch, forest


def log_probs(logits, labels):
    return logits.float().log_softmax(-1).gather(-1, labels.long().unsqueeze(-1)).squeeze(-1)


def ppo(*, model_output, data, dp_group):
    new = no_padding_2_padding(model_output["log_probs"], data)
    ratio = (new - data["old_log_probs"]).exp()
    adv = data["advantages"]
    loss = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2))
    return (loss * data["response_mask"]).sum() / data["batch_num_tokens"], {}


class Block(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.qkv = nn.Linear(HIDDEN, 3 * HIDDEN)
        self.proj = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, x):
        context = get_tpr_attention_context()
        q, k, v = self.qkv(x).unsqueeze(2).chunk(3, dim=-1)
        if context is not None:
            context.set_new_kv(self.layer, k, v)
            past = context.get_past_kv(self.layer)
            if past is not None:
                k, v = torch.cat((past[0], k)), torch.cat((past[1], v))
        if x.device.type == "npu" and context is not None:
            from verl.models.mcore.tpr.rectangular_attention import rectangular_causal_attention

            y = rectangular_causal_attention(q, k, v)
        else:
            # Explicit bottom-right causal mask, including all prefix keys.
            scores = q[:, 0, 0].float() @ k[:, 0, 0].float().T / HIDDEN**0.5
            mask = torch.ones_like(scores, dtype=torch.bool).triu(1 + len(k) - len(q))
            weights = scores.masked_fill(mask, -torch.inf).softmax(-1)
            y = (weights @ v[:, 0, 0].float()).to(x.dtype).unsqueeze(1)
        return x + self.proj(y)


class Decoder(nn.Module):
    """Use GPT's input/output layout and disjoint parameters on every stage."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, HIDDEN)
        self.blocks = nn.ModuleDict({str(i): Block(i) for i in range(1, LAYERS + 1)})
        self.head = nn.Linear(HIDDEN, VOCAB)
        self.pre_process = self.post_process = True
        self.dh = defaultdict(list)
        self.input_tensor = None

    def partition(self, rank, size):
        self.pre_process, self.post_process = rank == 0, rank == size - 1
        if not self.pre_process:
            del self.embedding
        if not self.post_process:
            del self.head
        for key in list(self.blocks):
            if (int(key) - 1) // (LAYERS // size) != rank:
                del self.blocks[key]
        self.config = SimpleNamespace(
            pipeline_model_parallel_size=size,
            hidden_size=HIDDEN,
            pipeline_dtype=next(self.parameters()).dtype,
        )
        return self

    def set_input_tensor(self, tensor):
        self.input_tensor = tensor

    def rotary_pos_emb(self, length, **kwargs):
        return torch.zeros(length, 1, 1, 2, device=next(self.parameters()).device)

    def forward(self, *, input_ids, position_ids, attention_mask=None):
        assert input_ids.shape[0] == 1
        if self.pre_process:
            x = self.embedding(input_ids) + (position_ids.unsqueeze(-1) * 0.01).to(self.embedding.weight.dtype)
            x = x.transpose(0, 1)
        else:
            x = self.input_tensor
        for key, block in self.blocks.items():
            x = block(x)
            if x.requires_grad and int(key) < LAYERS:
                x.register_hook(lambda grad, key=key: self.dh[key].append(grad.detach().clone()))
        return self.head(x).transpose(0, 1) if self.post_process else x


class TraceStack(KVStack):
    def __init__(self):
        super().__init__()
        self.dkv = {}

    def pop(self, segment_id):
        entry = super().pop(segment_id)
        for layer, pair in entry.gradients.items():
            self.dkv[segment_id, layer] = tuple(g.detach().clone() for g in pair)
        return entry


def expanded(model, batch, device, scale, *, causal_mask=False):
    """Compute the shifted PPO loss directly on each logical row, without tree metadata."""
    loss, values = 0, {}
    for row, ids in enumerate(batch["input_ids"]):
        ids = ids.to(device)
        attention_mask = None
        if causal_mask:
            attention_mask = torch.ones(len(ids), len(ids), dtype=torch.bool, device=device).triu(1)[None, None]
        logits = model(
            input_ids=ids[None], position_ids=torch.arange(len(ids), device=device)[None], attention_mask=attention_mask
        )
        lp = log_probs(logits[0, 1:-1], ids[2:])
        mask = batch["response_mask"][row].to(device)
        for offset in mask.nonzero().flatten().tolist():
            values[row, offset] = lp[offset].item()
        ratio = (lp - batch["old_log_probs"][row].to(device)).exp()
        adv = batch["advantages"][row].to(device)
        loss = loss - torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)[mask].sum()
    loss = loss / batch["batch_num_tokens"]
    (scale * loss).backward()
    return loss.detach(), values


def replay(model, batch, forest, scale, group=None):
    layers = tuple(map(int, model.blocks))
    prepared = prepare_replay_model(model, expected_layer_numbers=layers)
    stage = PipelineStage.prepare(group, prepared, forest) if group is not None else None
    objective = SegmentPPOObjectiveAdapter(batch, ppo, log_prob_fn=log_probs)
    loss, dkv = 0, {}
    for tree in forest.trees:
        if not tree.logical_loss_tokens:
            continue
        callback, counts = objective.bind_tree(tree)
        stack = TraceStack()
        cls = PipelineSegmentExecutor if stage else SegmentExecutor
        executor = cls(
            model,
            tree.segment_plan,
            kv_stack=stack,
            prepared_model=prepared,
            active_segment_ids=tree.active_segment_ids,
            segment_loss_fn=callback,
            segment_loss_term_counts=counts,
            loss_scale_func=lambda x: scale * x,
            **({"stage": stage} if stage else {}),
        )
        loss = loss + executor.run()
        stack.assert_empty()
        assert model.input_tensor is None
        assert executor.grouped_leaf_calls == 0
        assert executor.push_forward_tokens == executor.pop_forward_tokens
        assert executor.model_forward_calls == len(tree.active_segment_ids) + len(stack.dkv) // len(layers)
        dkv.update({(tree.tree_index, *key): pair for key, pair in stack.dkv.items()})
    return loss, objective.debug_new_log_probs, dkv


def check(group, dtype, device, leaves_only):
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    torch.manual_seed(812 + int(leaves_only))
    batch, forest = make_batch(leaves_only)
    full = Decoder().to(device=device, dtype=dtype)
    serial = copy.deepcopy(full)
    local = copy.deepcopy(full).partition(rank, size)
    scale = 8.0 if leaves_only else 1.0
    target, values = expanded(full, batch, device, scale)
    pp1, values1, dkv1 = replay(serial, batch, forest, scale)
    result, actual, dkv = replay(local, batch, forest, scale, group)
    tol = 2e-6 if dtype == torch.float32 else 0.04
    torch.testing.assert_close(result, pp1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(result, target, atol=tol, rtol=tol)
    assert values1.keys() == values.keys()
    if local.post_process:
        assert actual.keys() == values.keys()
        assert max(abs(actual[k] - values1[k]) for k in values) <= 1e-6
    else:
        assert not actual
    lp_gap = max(abs(values1[k] - values[k]) for k in values)
    assert lp_gap <= tol
    assert dkv.keys() == {k for k in dkv1 if str(k[-1]) in local.blocks}
    assert dkv
    for key, pair in dkv.items():
        torch.testing.assert_close(pair, dkv1[key], atol=1e-6, rtol=1e-6)
    for key in local.blocks:
        if int(key) < LAYERS:
            assert local.dh[key]
            torch.testing.assert_close(local.dh[key], serial.dh[key], atol=1e-6, rtol=1e-6)
    params, params1 = dict(full.named_parameters()), dict(serial.named_parameters())
    errors, refs = [], []
    for name, param in local.named_parameters():
        assert param.grad is not None
        torch.testing.assert_close(param.grad, params1[name].grad, atol=1e-6, rtol=1e-6)
        reference = params[name].grad
        if dtype == torch.float32:
            torch.testing.assert_close(param.grad, reference, atol=tol, rtol=tol)
        errors.append((param.grad.float() - reference.float()).flatten())
        refs.append(reference.float().flatten())
    rel = (torch.cat(errors).norm() / torch.cat(refs).norm()).item()
    assert rel < (1e-5 if dtype == torch.float32 else 0.08), rel
    for model in (local, serial, full):
        torch.optim.SGD(model.parameters(), lr=0.01).step()
    for name, param in local.named_parameters():
        torch.testing.assert_close(param, params1[name], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(param, params[name], atol=tol, rtol=tol)
    print(
        f"PASS PP={size} rank={rank} {dtype} leaves_only={leaves_only} tokens={len(values)} "
        f"loss_gap={abs(result.item() - target.item()):.3e} logprob_max={lp_gap:.3e} "
        f"grad_rel_l2={rel:.3e} dkv_pairs={len(dkv)}",
        flush=True,
    )


def check_preflight(device):
    """Different active closures must fail collectively before the first P2P."""
    rank, size = dist.get_rank(), dist.get_world_size()
    model = Decoder().partition(rank, size).to(device)
    prepared = prepare_replay_model(model, expected_layer_numbers=tuple(map(int, model.blocks)))
    _, forest = make_batch(rank == 0)
    try:
        PipelineStage.prepare(dist.group.WORLD, prepared, forest)
    except RuntimeError as exc:
        if "forest or communication layout" not in str(exc):
            raise
    else:
        raise AssertionError("inconsistent PP plans accepted")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("gloo", "tprstore", "hccl"), default="gloo")
    parser.add_argument("--megatron", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu")
    dtypes = (torch.float32, torch.bfloat16)
    if args.backend == "hccl":
        import torch_npu  # noqa: F401

        device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
        torch.npu.set_device(device)
        dtypes = (torch.bfloat16,)
    if args.backend == "tprstore":
        from _pp_store import register_store

        register_store()
    torch.set_num_threads(1)
    dist.init_process_group(args.backend, timeout=timedelta(seconds=90))
    try:
        assert dist.get_world_size() in (2, 4)
        check_preflight(device)
        for dtype in dtypes:
            for leaves_only in (False, True):
                check(dist.group.WORLD, dtype, device, leaves_only)
        if args.megatron:
            from _pp_megatron import check_megatron

            check_megatron(device, dtypes, make_batch, expanded, ppo)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
