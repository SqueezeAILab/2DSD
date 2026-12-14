"""The DFlash-2 baseline (--method dflash): the draft model's grouped convolution and candidate selector
against the 2D runner's drafter (looped_dflash_context._DFlash2, torch paths), and how the proposer's greedy
drafts reach the selector."""

import unittest
from types import SimpleNamespace

import torch
from vllm.model_executor.models.qwen3_dflash import (DFlash2CandidateSelector, DFlash2GroupedConv,
                                                     DFlashQwen3ForCausalLM)
from vllm.v1.spec_decode.dflash import DFlashProposer
from vllm.v1.spec_decode.looped_dflash_context import _DFlash2

# hidden, channel group, taps, vocabulary, selector rank, selector top k, blocks, rows per block
H, G, TAPS, V, R, K, B, S = 64, 16, 2, 500, 12, 16, 3, 16


def selector():
    module = DFlash2CandidateSelector(V, H, R, K, torch.float32)
    with torch.no_grad():
        module.predecessor_codebook.normal_()
        module.successor_codebook.normal_()
        module.hidden_projection.weight.normal_(std=0.3)
    return module


class DFlash2Parts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.conv = DFlash2GroupedConv(H, TAPS, G, torch.float32)
        with torch.no_grad():
            self.conv.base_kernel.normal_()
            self.conv.kernel_projection.weight.normal_(std=0.2)
        weights = (self.conv.base_kernel, self.conv.kernel_projection.weight)
        self.reference = _DFlash2(TAPS, G, K, ((weights, weights),), torch.zeros(V, R), torch.zeros(V, R),
                                  torch.zeros(R, H), native=False)
        self.slots = torch.arange(B * S) % S  # request-major rows, S per block

    def test_the_convolution_is_the_2d_drafters_over_several_blocks(self):
        x, update = torch.randn(B * S, H), torch.randn(B * S, H)
        expected_in, kernels = self.reference.prepare(0, 0, x, self.slots)
        expected_out = self.reference.finish(0, 0, update, kernels, self.slots)
        mine = self.conv.kernels(x)
        self.assertTrue(torch.equal(mine, kernels))
        torch.testing.assert_close(self.conv(x, mine, self.slots, 0), expected_in, atol=1e-5, rtol=0)
        torch.testing.assert_close(self.conv(update, mine, self.slots, 1), expected_out, atol=1e-5, rtol=0)

    def test_a_blocks_first_row_does_not_read_the_block_before(self):
        x = torch.randn(B * S, H)
        changed = x.clone()
        changed[S - 1] += 10.0  # the last row of block 0
        self.assertTrue(torch.equal(self.conv(changed, self.conv.kernels(changed), self.slots, 0)[S],
                                    self.conv(x, self.conv.kernels(x), self.slots, 0)[S]))

    def test_the_selector_is_the_2d_drafters_walk(self):
        mine = selector()
        self.reference.predecessor, self.reference.successor = mine.predecessor_codebook, mine.successor_codebook
        self.reference.projection = mine.hidden_projection.weight.float()
        logits, hidden, heads = torch.randn(B, S - 1, V), torch.randn(B, S - 1, H), torch.randint(0, V, (B,))
        values, ids, projected = (t.view(B, S - 1, -1)
                                  for t in self.reference.candidates(logits.view(-1, V), hidden.view(-1, H)))
        expected, _ = self.reference.walk(values, ids, projected, heads)
        got = mine(logits, hidden, heads)
        self.assertTrue(torch.equal(got, expected))
        self.assertTrue((got != logits.argmax(-1)).any())  # not the head's argmax, so the check tells them apart


class GreedyDrafts(unittest.TestCase):
    def test_the_draft_model_selects_the_drafted_tokens_of_each_request(self):
        """select_draft_tokens takes the drafted slots' states request-major and each request's given token."""
        torch.manual_seed(1)
        mine, unembed = selector(), torch.randn(V, H)
        model = SimpleNamespace(draft_id_to_target_id=None, compute_logits=lambda h: h @ unembed.T,
                                model=SimpleNamespace(candidate_selector=mine))
        hidden, heads = torch.randn(B * (S - 1), H), torch.randint(0, V, (B,))
        got = DFlashQwen3ForCausalLM.select_draft_tokens(model, hidden, heads)
        blocks = hidden.view(B, S - 1, H)
        self.assertEqual(tuple(got.shape), (B * (S - 1),))
        self.assertTrue(torch.equal(got, mine(blocks @ unembed.T, blocks, heads).reshape(-1)))
        model.draft_id_to_target_id = torch.arange(V)
        with self.assertRaisesRegex(ValueError, "target's vocabulary"):
            DFlashQwen3ForCausalLM.select_draft_tokens(model, hidden, heads)

    def test_the_proposer_starts_a_dflash2_draft_from_the_given_token(self):
        calls = []
        proposer = DFlashProposer.__new__(DFlashProposer)
        proposer._dflash_anchor_ids = torch.tensor([3, 4], dtype=torch.int32)
        proposer.model = SimpleNamespace(selects_draft_tokens=True,
                                         select_draft_tokens=lambda h, heads: calls.append(heads) or "selected")
        self.assertEqual(proposer._greedy_sample(torch.zeros(4, H)), "selected")
        self.assertEqual(calls[0].dtype, torch.long)
        self.assertEqual(calls[0].tolist(), [3, 4])
        # A DFlash draft keeps the base proposer's argmax.
        proposer.use_local_argmax_reduction = True
        proposer.model = SimpleNamespace(selects_draft_tokens=False, get_top_tokens=lambda h: "argmax")
        self.assertEqual(proposer._greedy_sample(torch.zeros(4, H)), "argmax")


if __name__ == "__main__":
    unittest.main()
