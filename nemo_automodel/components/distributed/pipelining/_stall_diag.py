# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""DIAGNOSTIC ONLY (not for main): per-rank timeline and stack dumps for the first pipeline step."""

import faulthandler
import sys
import time

import torch.distributed as dist

_T0: float | None = None
_WINDOW_S = 300.0
_DUMP_EVERY_S = 45


def _log(msg: str) -> None:
    elapsed = time.monotonic() - _T0
    if elapsed < _WINDOW_S:
        sys.stderr.write(f"[pp-diag] t={elapsed:7.2f} r{dist.get_rank()} {msg}\n")
        sys.stderr.flush()


def _wrap(obj: object, name: str, label: str) -> None:
    original = getattr(obj, name)

    def wrapped(chunk_id, *args, **kwargs):
        _log(f"{label} mb={chunk_id} enter")
        out = original(chunk_id, *args, **kwargs)
        _log(f"{label} mb={chunk_id} exit")
        return out

    setattr(obj, name, wrapped)


def arm(schedule: object) -> None:
    """Start the timeline and the periodic all-thread stack dump on the first call."""
    global _T0
    if _T0 is not None:
        return
    _T0 = time.monotonic()
    for stage in schedule._stages:
        tag = f"s{stage.stage_index}"
        _wrap(stage, "forward_one_chunk", f"{tag} F")
        _wrap(stage, "backward_one_chunk", f"{tag} B")
        _wrap(stage, "get_fwd_recv_ops", f"{tag} RECV_F")
        _wrap(stage, "get_fwd_send_ops", f"{tag} SEND_F")
        _wrap(stage, "get_bwd_recv_ops", f"{tag} RECV_B")
        _wrap(stage, "get_bwd_send_ops", f"{tag} SEND_B")

    import deep_ep

    original_dispatch = deep_ep.Buffer.dispatch

    def dispatch(self, *args, **kwargs):
        start = time.monotonic()
        out = original_dispatch(self, *args, **kwargs)
        took = time.monotonic() - start
        if took > 1.0:
            _log(f"deep_ep.dispatch took {took:.1f}s")
        return out

    deep_ep.Buffer.dispatch = dispatch
    _log(f"armed stages={[s.stage_index for s in schedule._stages]}")
    faulthandler.dump_traceback_later(_DUMP_EVERY_S, repeat=True, file=sys.stderr)


def disarm() -> None:
    """Stop the periodic stack dump once the first step has returned."""
    if _T0 is not None and time.monotonic() - _T0 < _WINDOW_S:
        _log("step returned")
    faulthandler.cancel_dump_traceback_later()
