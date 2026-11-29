"""Real CUDA stream invalidation during capture and retry on the original 2DSD runners."""

from collections import Counter

import pytest
import torch

from vllm.model_executor.models.dory_2d import DoryGraphRunner
from vllm.model_executor.models.ouro_2d import NativeOuro2DRunner
from vllm.model_executor.models.ouro_tree import NativeOuroTreeRunner


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")


@pytest.mark.parametrize("runner_type", [NativeOuro2DRunner, NativeOuroTreeRunner])
def test_ouro_capture_restores_the_caller_stream_on_failure(runner_type):
    runner = object.__new__(runner_type)
    runner.device = torch.device("cuda")
    runner._capture_stream = None
    runner.stats = Counter()
    inputs = torch.ones(3, device=runner.device)
    caller = torch.cuda.Stream(device=runner.device)

    def fault(x):
        if torch.cuda.is_current_stream_capturing():
            x[0].item()
        return x.square()

    with torch.cuda.stream(caller):
        runner._forward = fault
        with pytest.raises(RuntimeError):
            runner._capture(inputs)
        assert torch.cuda.current_stream() == caller
        runner._forward = torch.square
        captured = runner._capture(inputs)
        captured.graph.replay()
        assert runner.stats["captures"] == 1


def test_dory_capture_failure_releases_the_phase_pool_and_can_retry():
    runner = object.__new__(DoryGraphRunner)
    runner.device = torch.device("cuda")
    runner.use_cuda_graph = True
    runner.stats = Counter()
    runner._pools = {}
    runner._clock = lambda *args: None
    entry = {"graph": None, "io": torch.ones(3, device=runner.device), "capacity": 3}
    runner._graphs = {("in", 1, 1, 3): entry}
    caller = torch.cuda.Stream(device=runner.device)

    def fault(phase, x, capacity):
        if torch.cuda.is_current_stream_capturing():
            x[0].item()
        return x.square()

    with torch.cuda.stream(caller):
        runner._body = fault
        with pytest.raises(RuntimeError):
            runner._execute("in", entry)
        assert torch.cuda.current_stream() == caller
        assert "in" not in runner._pools
        runner._body = lambda phase, x, capacity: x.square()
        assert torch.equal(runner._execute("in", entry), entry["io"])
    assert runner.stats["graph_captures"] == runner.stats["graph_replays"] == 1
