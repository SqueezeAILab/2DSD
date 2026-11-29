"""Shared-reader lengths follow the current forward and live graph inputs."""
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
from types import SimpleNamespace

import torch
from helpers import cuda_test
from vllm.forward_context import ForwardContext
from vllm.model_executor.models import shared_attention
from vllm.model_executor.models.shared_attention import _shared_lengths


def context(decode_lengths=None):
    """A forward with a prompt prefill when per-request decode lengths are given."""
    return ForwardContext(
        no_compile_layers={}, attn_metadata=None, slot_mapping={},
        loop_kv_decode_lengths=decode_lengths,
        loop_kv_prefill_active=decode_lengths is not None,
    )


class SharedLengthTests(unittest.TestCase):
    def test_prompt_rows_do_not_read_shared_history_in_mixed_batch(self):
        metadata = SimpleNamespace(seq_lens=torch.tensor([5, 65, 100]))
        forward = context(torch.tensor([-1, 0, 0]))
        old, current, decode = _shared_lengths(forward, metadata, 64)
        self.assertEqual(old.tolist(), [0, 1, 36])
        self.assertEqual(current.tolist(), [0, 65, 100])
        self.assertEqual(decode.tolist(), [False, True, True])
        self.assertIs(_shared_lengths(forward, metadata, 64)[0], old)
        self.assertEqual(_shared_lengths(forward, metadata, 1)[0].tolist(),
                         [0, 64, 99])

    def test_reused_sequence_buffer_is_recomputed_on_next_forward(self):
        metadata = SimpleNamespace(seq_lens=torch.tensor([63, 64, 65]))
        old, _, _ = _shared_lengths(context(), metadata, 64)
        metadata.seq_lens.add_(16)
        updated, _, _ = _shared_lengths(context(), metadata, 64)
        self.assertEqual(old.tolist(), [0, 0, 1])
        self.assertEqual(updated.tolist(), [15, 16, 17])

    def test_prompt_only_marker_follows_reused_batch_metadata(self):
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        class MetadataCopied(Exception):
            pass

        def copied():
            # The inputs below run the actual host scheduling logic. Stop at
            # the first device transfer, before unrelated GPU-runner work.
            raise MetadataCopied

        runner = SimpleNamespace(
            arange_np=np.arange(2), query_pos=SimpleNamespace(np=np.arange(8)),
            loop_kv_decode_lengths=SimpleNamespace(np=np.zeros(2), copy_to_gpu=copied),
            speculative_config=None, _get_cumsum_and_arange=lambda n, _: np.cumsum(n),
        )
        batch = runner.input_batch = SimpleNamespace(
            num_reqs=2, block_table=SimpleNamespace(commit_block_table=lambda _: None),
            num_prompt_tokens=np.array([3, 4]),
        )
        for computed, scheduled, flags in (
            ([0, 0], [3, 4], (True, True)),
            ([3, 0], [1, 4], (True, False)),
            ([4, 4], [1, 1], (False, False)),
            ([0, 4], [3, 0], (True, True)),
        ):
            with self.subTest(computed=computed, scheduled=scheduled):
                batch.num_computed_tokens_cpu = np.array(computed)
                output = SimpleNamespace(total_num_scheduled_tokens=sum(scheduled))
                with self.assertRaises(MetadataCopied):
                    GPUModelRunner._prepare_inputs(runner, output, np.array(scheduled))
                self.assertEqual((runner.loop_kv_prefill_active, runner.loop_kv_prefill_only), flags)

    def test_prompt_only_uses_native_result_and_preserves_cached_rows(self):
        # Two completely scheduled prompts, with and without padded output rows.
        for pad in (0, 2):
            with self.subTest(pad=pad):
                n, heads, dim = 5, 2, 4
                q = torch.arange((n + pad) * heads * dim).view(n + pad, -1).bfloat16()
                k, v = q[:, :dim].clone(), q[:, :dim].clone() + 1
                layout = SimpleNamespace(num_actual_tokens=n, query_start_loc=torch.tensor([0, 2, 5]),
                                         seq_lens=torch.tensor([2, 3]), max_query_len=3,
                                         slot_mapping=torch.arange(n))
                layer = SimpleNamespace(head_size=dim, num_heads=heads, num_kv_heads=1,
                                        impl=SimpleNamespace(scale=.5))
                cache = torch.full((2, 1, 4, 2 * dim), -1, dtype=q.dtype)
                state = context(torch.full((2,), -1))
                state.loop_kv_prefill_only = True
                from vllm.v1.attention.backends import fa_utils

                def attention(**kwargs):
                    self.assertTrue(kwargs["causal"])
                    self.assertTrue(kwargs["return_softmax_lse"])
                    self.assertTrue(torch.equal(kwargs["cu_seqlens_q"], layout.query_start_loc))
                    return kwargs["q"].clone() + 1, torch.zeros((heads, n))

                def store(_layer, bank, slots, keys, values):
                    bank.view(-1, 2 * dim)[slots] = torch.cat([keys, values], -1).flatten(1)

                with ExitStack() as stack:
                    stack.enter_context(patch.object(shared_attention, "get_forward_context", return_value=state))
                    stack.enter_context(patch.object(shared_attention, "get_attention_context",
                                                     return_value=(layout, layer, cache)))
                    stack.enter_context(patch.object(shared_attention, "_write", side_effect=store))
                    stack.enter_context(patch.object(fa_utils, "get_flash_attn_version", return_value=3))
                    stack.enter_context(patch.object(fa_utils, "flash_attn_varlen_func", side_effect=attention))
                    stack.enter_context(patch.object(shared_attention, "_shared_lengths",
                                                     side_effect=AssertionError("empty history reached")))
                    actual = shared_attention.shared_last_attention(q, k, v, "lower|final", 0, 64, 128, 0)
                expected = torch.zeros_like(q)
                expected[:n] = q[:n] + 1
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(cache.view(-1, 2 * dim)[:n], torch.cat([k[:n], v[:n]], -1)))
                self.assertTrue((cache.view(-1, 2 * dim)[n:] == -1).all())

    @cuda_test
    def test_graph_replay_updates_shared_lengths_after_ring_boundary(self):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            lengths = torch.tensor([63, 64, 65], device="cuda", dtype=torch.int32)
            metadata = SimpleNamespace(seq_lens=lengths)
            _shared_lengths(context(), metadata, 64)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            forward = context()
            old, current, _ = _shared_lengths(forward, metadata, 64)
            reused = _shared_lengths(forward, metadata, 64)[0]
        self.assertIs(reused, old)
        lengths.copy_(torch.tensor([127, 15, 0], device="cuda"))
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(old.tolist(), [63, 0, 0])
        self.assertEqual(current.tolist(), [127, 15, 0])


if __name__ == "__main__":
    unittest.main()
