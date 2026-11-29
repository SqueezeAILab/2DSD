import os
from unittest.mock import patch

import pytest
import torch

from dory_tiny import tiny_model, write_model
from vllm.model_executor.models.dory_2d import DoryGraphRunner, DoryWeights


@pytest.mark.skipif(os.environ.get("TWODSD_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
                    reason="requires TWODSD_CUDA_TESTS=1 and CUDA")
@pytest.mark.parametrize("prewarm", [True, False])
def test_readout_graphs_share_a_buffer_and_return_the_current_full_logits(tmp_path, prewarm):
    write_model(tmp_path, tiny_model())
    weights = DoryWeights.from_checkpoint(tmp_path, "cuda", torch.float32)
    options = dict(max_len=64, max_nodes=8, compile_blocks=False, attention="dense")
    graph = DoryGraphRunner(weights, 4, (1, 2, 4), use_cuda_graph=True, **options)
    eager = DoryGraphRunner(weights, 4, (1, 2, 4), use_cuda_graph=False, **options)
    with torch.inference_mode():
        if prewarm:
            graph.prewarm_graphs(4, width=16, length=16)
            surfaces = [entry["out"]["logits"] for key, entry in graph._graphs.items() if key[0] == "out"]
            assert len(surfaces) > 1
            assert len({x.untyped_storage().data_ptr() for x in surfaces}) == 1
            assert max(x.untyped_storage().nbytes() for x in surfaces) == 4 * weights.head.shape[0] * 4
        prompt = torch.tensor([1, 7, 9, 11, 14, 3], device="cuda")
        for tokens in ((21,), (34, 55, 89), (55,)):
            nodes = list(range(len(tokens)))
            for target in (graph, eager):
                target.reset()
                target.prefill(prompt)
                for node, token in enumerate(tokens):
                    target.register(node, None, token)
            for depth in (0, 1):
                depths = [depth] * len(nodes)
                rows, ids, logits = graph.advance_nodes(nodes, depths)
                eager_rows, eager_ids, expected = eager.advance_nodes(nodes, depths)
                assert rows == eager_rows
                assert torch.equal(ids, eager_ids)
                torch.testing.assert_close(logits, expected)
        if not prewarm:
            buffer = graph._graph_logits
            with patch.object(torch, "empty", side_effect=torch.OutOfMemoryError("insufficient space")):
                with pytest.raises(torch.OutOfMemoryError):
                    graph._logits_buffer(2 * buffer.shape[0])
            assert graph._graph_logits is buffer
        with patch.object(graph, "logits", lambda hidden: eager.logits(hidden).double()):
            assert graph._logits_buffer(1) is None
