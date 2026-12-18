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

"""Test-only CPU transport for torchrun hosts without Gloo interface access.

Use the rendezvous store for small tensors only. A send waits until the peer
has posted the matching receive. This exercises message order and shape, not
the target accelerator transport or its performance.
"""

from collections import Counter

import torch
import torch.distributed as dist


class _Wait(dist.Work):
    def __init__(self, finish):
        super().__init__()
        self.finish = finish

    def wait(self, timeout=None):
        self.finish()
        return True


class _StoreGroup(dist.ProcessGroup):
    def __init__(self, store, rank, world_size, timeout):
        super().__init__(rank, world_size)
        self.store = store
        self.counts = Counter()

    def getBackendName(self):
        return "tprstore"

    def _key(self, stream):
        self.counts[stream] += 1
        return f"{stream}:{self.counts[stream]}"

    def send(self, tensors, dst, tag):
        key = self._key(f"{self.rank()}-{dst}-{tag}")
        (tensor,) = tensors
        self.store.set(key, tensor.detach().contiguous().view(torch.uint8).numpy().tobytes())
        return _Wait(lambda: self.store.get(f"ack:{key}"))

    def recv(self, tensors, src, tag):
        key = self._key(f"{src}-{self.rank()}-{tag}")
        self.store.set(f"ack:{key}", b"1")
        (tensor,) = tensors

        def finish():
            raw = bytearray(self.store.get(key))
            tensor.copy_(torch.frombuffer(raw, dtype=tensor.dtype).reshape(tensor.shape))
            self.store.delete_key(key)

        return _Wait(finish)

    def allgather(self, output, inputs, opts):
        output[0][self.rank()].copy_(inputs[0])
        sends = [self.send(inputs, i, 1) for i in range(self.size()) if i != self.rank()]
        recvs = [self.recv([tensor], i, 1) for i, tensor in enumerate(output[0]) if i != self.rank()]
        return _Wait(lambda: [w.wait() for w in recvs + sends])

    def allreduce(self, tensors, opts):
        # Megatron vocabulary-parallel cross entropy calls this even for TP1.
        if self.size() != 1:
            raise NotImplementedError("The test store only supports TP1")
        return _Wait(lambda: None)

    def broadcast(self, tensors, opts):
        if self.rank() != opts.rootRank:
            return self.recv(tensors, opts.rootRank, 2)
        sends = [self.send(tensors, i, 2) for i in range(self.size()) if i != self.rank()]
        return _Wait(lambda: [w.wait() for w in sends])


def register_store():
    dist.Backend.register_backend("tprstore", _StoreGroup, devices=["cpu"])
