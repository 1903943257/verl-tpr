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

"""Non-interleaved TPR pipeline. Only consecutive sibling leaves overlap."""

from __future__ import annotations

import hashlib
import os
from collections import deque
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor

from .executor import PreparedReplayModel, SegmentExecutor, _SegmentGraph
from .ring import SequenceShard
from .tree import ForestExecutionPlan, SegmentId, SegmentSpec, digest_forest_plan


@dataclass(frozen=True)
class PipelineStage:
    """Batch-scoped PP neighbors and wire format, shared by all local trees."""

    group: dist.ProcessGroup
    rank: int
    ranks: tuple[int, ...]
    hidden_size: int
    dtype: torch.dtype
    device: torch.device

    @classmethod
    def prepare(
        cls, group: dist.ProcessGroup, model: PreparedReplayModel, forest: ForestExecutionPlan
    ) -> PipelineStage:
        config = model.model.config
        if group is None:
            raise ValueError("TPR PP requires the Megatron pipeline group")
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        if size < 2:
            raise ValueError("TPR pipeline process group does not match model PP size")
        ranks = tuple(dist.get_global_rank(group, i) for i in range(size))
        dtype = getattr(config, "pipeline_dtype", None) or config.params_dtype
        stage = cls(group, rank, ranks, config.hidden_size, dtype, model.device)
        # Agree before any variable-size P2P. The forest digest includes ordered
        # children, token ids and logical supervision (hence the active closure).
        valid_role = (model.model.pre_process, model.model.post_process) == (stage.first, stage.last)
        signature = (
            digest_forest_plan(forest),
            stage.hidden_size,
            str(dtype),
            config.pipeline_model_parallel_size,
            valid_role,
            getattr(config, "sequence_parallel", False),
            getattr(config, "tensor_model_parallel_size", 1),
            getattr(config, "context_parallel_size", 1),
            os.getenv("TPR_LEAF_BATCH_SIZE", "1"),
        )
        digest = hashlib.sha256(repr(signature).encode()).digest()
        local = torch.tensor(list(digest), dtype=torch.uint8, device=model.device)
        gathered = [torch.empty_like(local) for _ in ranks]
        dist.all_gather(gathered, local, group=group)
        if any(not torch.equal(local, other) for other in gathered):
            raise RuntimeError("TPR PP forest or communication layout differs between stages")
        if not valid_role or size != config.pipeline_model_parallel_size:
            raise ValueError("TPR model partition does not match the pipeline group")
        return stage

    @property
    def first(self) -> bool:
        return self.rank == 0

    @property
    def last(self) -> bool:
        return self.rank == len(self.ranks) - 1

    def exchange(self, direction: int, *, send: Tensor | None = None, receive: int | None = None) -> Tensor | None:
        """Exchange with one neighbor. F and B may have different sequence lengths."""
        peer = self.rank + direction
        if not 0 <= peer < len(self.ranks):
            return None
        ops = []
        if send is not None:
            ops.append(dist.P2POp(dist.isend, send.detach().contiguous(), self.ranks[peer], self.group))
        result = None
        if receive is not None:
            result = torch.empty((receive, 1, self.hidden_size), dtype=self.dtype, device=self.device)
            ops.append(dist.P2POp(dist.irecv, result, self.ranks[peer], self.group))
        # Post both sides of a steady-state exchange before waiting on either.
        for request in dist.batch_isend_irecv(ops):
            request.wait()
        return result


class PipelineSegmentExecutor(SegmentExecutor):
    """Reuse PP1's active DFS, per-layer KV stack and loss normalization."""

    _leaf_group_event = "visit_leaf_window"

    def __init__(self, *args, stage: PipelineStage, **kwargs):
        super().__init__(*args, **kwargs)
        if self.leaf_batch_size != 1:
            raise NotImplementedError("TPR PP requires TPR_LEAF_BATCH_SIZE=1")
        self.stage = stage
        self._prefix_inputs: dict[SegmentId, Tensor] = {}

    def run(self, *, event_profiler=None, tree_index: int = 0) -> Tensor:
        try:
            loss = super().run(event_profiler=event_profiler, tree_index=tree_index)
            if self._prefix_inputs:
                raise RuntimeError("TPR pipeline ended with live prefix inputs")
            # Keep only the last stage's detached objective for diagnostics.
            loss = loss.detach().float().reshape(1)
            dist.broadcast(loss, src=self.stage.ranks[-1], group=self.stage.group)
            return loss.squeeze(0)
        finally:
            self._prefix_inputs.clear()
            if not self.stage.first:
                self.model.set_input_tensor(None)

    def _group_ready_children(self, children: tuple[SegmentSpec, ...]) -> list[SegmentId | tuple[SegmentId, ...]]:
        # A tuple denotes a scheduling window, never a physical batch. Stop at
        # each internal child even if later siblings have the same parent.
        items = []
        leaves = []
        for child in children:
            if not self._children_of(child.segment_id):
                leaves.append(child.segment_id)
                continue
            if leaves:
                items.append(tuple(leaves))
                leaves.clear()
            items.append(child.segment_id)
        if leaves:
            items.append(tuple(leaves))
        return items

    def _wire_length(self, segment: SegmentSpec) -> int:
        return self._segment_shard(segment).local_length // self.sp_tp_size

    def _validate_output(self, output: Tensor, shard: SequenceShard, batch_size: int) -> None:
        if self.stage.last:
            return super()._validate_output(output, shard, batch_size)
        shape = (shard.local_length // self.sp_tp_size, 1, self.stage.hidden_size)
        if not isinstance(output, Tensor) or output.shape != shape or output.dtype != self.stage.dtype:
            raise ValueError(f"TPR PP expected hidden states {shape} of dtype {self.stage.dtype}")

    def push(self, segment_id: SegmentId) -> None:
        segment = self.plan.get(segment_id)
        if not self.stage.first:
            hidden = self.stage.exchange(-1, receive=self._wire_length(segment))
            self._prefix_inputs[segment_id] = hidden
            self.model.set_input_tensor(hidden)
        output = self._push_segment(segment)
        self.stage.exchange(1, send=output)

    def _start(self, segment: SegmentSpec, hidden: Tensor | None, *, leaf: bool) -> _SegmentGraph:
        if hidden is not None:
            self.model.set_input_tensor(hidden.requires_grad_(True))
        return self._start_segment(segment, leaf=leaf)

    def _backward(self, graph, hidden, output_grad, *, relayed_gradients=None):
        loss = self._finish_segment(
            graph,
            leaf=relayed_gradients is None,
            relayed_gradients=relayed_gradients,
            output_grad=output_grad,
            require_input_grad=not self.stage.first,
        )
        if hidden is not None and hidden.grad is None:
            raise RuntimeError(f"TPR PP missing input gradient for segment {graph.segment.segment_id}")
        return loss, None if hidden is None else hidden.grad

    def pop(self, segment_id: SegmentId) -> Tensor:
        segment, gradients = self._pop_prefix(segment_id)
        # Replay the original boundary input locally. The following stage
        # also replays locally, so there is no second forward message.
        hidden = None if self.stage.first else self._prefix_inputs.pop(segment_id)
        graph = self._start(segment, hidden, leaf=False)
        output_grad = self.stage.exchange(1, receive=self._wire_length(segment))
        loss, input_grad = self._backward(graph, hidden, output_grad, relayed_gradients=gradients)
        self.stage.exchange(-1, send=input_grad)
        return loss

    def visit_leaf(self, segment_id: SegmentId) -> Tensor:
        return self._run_leaf_window((segment_id,))[0]

    def _run_leaf_window(self, segment_ids: tuple[SegmentId, ...]) -> list[Tensor]:
        """Run a FIFO 1F1B window, always with one Segment per model call."""
        segments = [self.plan.get(i) for i in segment_ids]
        sizes = [self._wire_length(s) for s in segments]
        warmup = min(len(segments), len(self.stage.ranks) - 1 - self.stage.rank)
        pending = deque()
        losses = []

        def forward(index, hidden):
            graph = self._start(segments[index], hidden, leaf=True)
            pending.append((graph, hidden))
            return graph.output

        def backward(grad):
            graph, hidden = pending.popleft()
            loss, input_grad = self._backward(graph, hidden, grad)
            losses.append(loss)
            return input_grad

        for i in range(warmup):
            hidden = self.stage.exchange(-1, receive=sizes[i])
            self.stage.exchange(1, send=forward(i, hidden))

        if warmup < len(segments):
            hidden = self.stage.exchange(-1, receive=sizes[warmup])
            for i in range(warmup, len(segments)):
                grad = self.stage.exchange(1, send=forward(i, hidden), receive=sizes[i - warmup])
                next_size = sizes[i + 1] if i + 1 < len(segments) else None
                hidden = self.stage.exchange(-1, send=backward(grad), receive=next_size)

        for i in range(len(segments) - warmup, len(segments)):
            grad = self.stage.exchange(1, receive=sizes[i])
            self.stage.exchange(-1, send=backward(grad))
        if pending:
            raise RuntimeError("TPR PP leaf window was not fully drained")
        # Preserve PP1's flat DFS reduction order, including across windows.
        return losses
