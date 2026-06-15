# Copyright 2023-2026 SGLang Team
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
# ==============================================================================
"""BaseRunner — the surface shared by every phase runner.

Two kinds of runner subclass this:

  - ``BaseCudaGraphRunner`` (and its ``Decode``/``PrefillCudaGraphRunner``
    subclasses) — capture a ``torch.cuda.CUDAGraph`` per shape and replay it.
  - ``EagerRunner`` (upcoming) — no capture; runs ``model.forward`` live each
    iteration over one static batch.

``BaseRunner`` holds only what both share: the shared ``__init__``, the run-once
kernel ``warmup()`` (flashinfer autotune + PP-DeepGEMM warmup), and the abstract
per-iteration entry points (``can_run_graph`` dispatch gate, ``load_batch``
copy-into-static, ``execute`` run). All capture/shape machinery
(``capture`` / ``capture_prepare`` / ``capture_one_shape`` / bucket padding / the
graph-only ``ExecutionBackend``) lives on ``BaseCudaGraphRunner``.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from sglang.srt.batch_overlap.two_batch_overlap import TboCudaGraphRunnerPlugin
from sglang.srt.layers.dp_attention import (
    get_attention_tp_rank,
    get_attention_tp_size,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class BaseRunner(ABC):
    """Abstract base shared by the cuda-graph runners and the eager runner.

    Methods:
      - can_run_graph(forward_batch) — should forward_batch go through cuda
        graph replay (vs eager fallback)? Dispatch gate; the eager runner
        always returns True.
      - warmup() — one-time kernel warmup / flashinfer autotune, run once
        across whichever runners exist (decode + prefill cuda-graph runners,
        or the eager runner).
      - load_batch(forward_batch, ...) — copy the live fb into the runner's
        static buffers and refresh dynamic attention metadata.
      - execute(forward_batch, ...) — run one batch (graph replay for the
        cuda-graph runners; model.forward for eager) and slice to raw size.
    """

    def __init__(self, model_runner: ModelRunner) -> None:
        self.model_runner = model_runner
        self.device = model_runner.device
        self.device_module = torch.get_device_module(self.device)
        self.tp_size = model_runner.server_args.tp_size
        self.dp_size = model_runner.server_args.dp_size
        self.pp_size = model_runner.server_args.pp_size
        self.attn_tp_size = get_attention_tp_size()
        self.attn_tp_rank = get_attention_tp_rank()
        self.tbo_plugin = TboCudaGraphRunnerPlugin()

    def warmup(self) -> None:
        """Warm up + autotune kernels once — part of the Runner lifecycle.

        Shared by every runner: the cuda-graph runners call this from capture()
        (so the autotune runs right before the graph it tunes), and the eager
        runner calls it on its first execute() (no capture step). Run-once
        across whichever runners exist via the _kernel_warmed_up flag on the
        shared ModelRunner: whoever runs first does the warmup; the rest no-op.
        The logic lives on ModelRunner (it uses _dummy_run / _flashinfer_autotune).

        The flashinfer-autotune dummy forward reuses this runner's already-
        allocated static decode buffers (via _autotune_buffers) instead of
        allocating a throwaway set; runners with no reusable decode buffers (the
        prefill cuda-graph runner, the eager runner) return (None, None) and
        kernel_warmup falls back to a freshly-allocated dummy set.
        """
        buffers, batch_size = self._autotune_buffers()
        self.model_runner.kernel_warmup(
            autotune_buffers=buffers, autotune_batch_size=batch_size
        )

    def _autotune_buffers(self) -> Tuple[Optional[Any], Optional[int]]:
        """Static decode buffers + max captured bs for warmup() to hand the
        flashinfer-autotune dummy forward, so it reuses this runner's already-
        allocated buffers instead of allocating a throwaway set.

        Returns (None, None) by default. Only the decode runner overrides this:
        its buffers carry every field the dummy decode forward reads. Prefill
        buffers deliberately do not (no seq_lens / req_pool_indices / logits
        buffer), and the eager runner's grow-on-demand buffers are not sized to
        a single captured bs, so both fall back to a dummy decode set allocated
        in kernel_warmup.
        """
        return None, None

    @abstractmethod
    def can_run_graph(self, forward_batch: ForwardBatch) -> bool: ...

    @abstractmethod
    def load_batch(
        self,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any: ...

    @abstractmethod
    def execute(
        self,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any: ...
