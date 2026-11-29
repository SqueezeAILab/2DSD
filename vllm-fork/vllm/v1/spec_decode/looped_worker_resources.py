# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""Worker-local target/drafter buffers and captured graphs for batch-one 2DSD."""

from contextlib import contextmanager
from threading import Lock


@contextmanager
def capture_graph(graph, device, *, stream=None, pool=None):
    """Restore the caller's stream even if PyTorch raises while ending a capture."""
    import torch

    with torch.cuda.stream(torch.cuda.current_stream(device)), torch.cuda.graph(graph, stream=stream, pool=pool):
        yield


class WorkerResources:
    def __init__(self):
        self._values = {}

    def get(self, name, build, *args, **kwargs):
        if name not in self._values:
            self._values[name] = build(*args, **kwargs)
        return self._values[name]

    def prewarm(self, name, build, *args):
        """Report the work performed by this RPC. Previously captured graphs remain usable."""
        if name in self._values:
            initial = self._values[name]
            return {"enabled": initial["enabled"], "reused": True, "scope": "earlier_rpc",
                    "seconds": 0.0, "elapsed_seconds": 0.0}
        report = self.get(name, build, *args)
        return {**report, "scope": "once_per_rpc_before_measured_requests"}


class WorkerRuntime:
    """Own at most one configuration and serialize access to its mutable GPU buffers."""

    def __init__(self):
        self.lock = Lock()
        self.resources = None
        self.config = None

    @contextmanager
    def for_call(self, model, options, keep):
        # Sampling distributions, traces and RNGs belong to a fresh per-call executor.
        setup = {k: v for k, v in options.items() if k not in (
            "temperature", "top_p", "proposal_top_p", "record_sampling_check", "record_trace"
        )}
        config = (id(model), setup)
        with self.lock:
            if self.resources is None or self.config != config:
                self.resources = WorkerResources()
                self.config = config
            try:
                yield self.resources
            except BaseException:
                self.resources = None
                raise
            finally:
                if not keep:
                    self.resources = None
