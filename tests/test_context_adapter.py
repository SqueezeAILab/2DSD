"""The loop-context adapter computes the trained drafter's block logits (CPU, FP32).

Training reads a packed document through drafter.blocks' loop-context mask; the
adapter reads a verified-prefix cache plus a per-request loop-d span. Both must
give the same logits for every depth, in-flight length and block length, also
when several requests share one weight pass. A DSpark drafter decides its drafted
tokens left to right with its heads, in the same block or in the DSpark paper's,
whose anchor slot drafts the first token; the adapter's drafts, logits and
confidences are the training module's.
"""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_mask

from vllm.v1.spec_decode.looped_dflash_context import ContextDFlashAdapter

from training.drafter.blocks import Blocks, Packed, build_context_inputs, context_mask_mod
from training.drafter.model import DepthDFlash, drafter_config

R, K, T, V, H = 4, 8, 48, 32, 16


class ContextAdapter(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        target = SimpleNamespace(hidden_size=H, intermediate_size=32, num_attention_heads=2, num_key_value_heads=1,
                                 head_dim=8, rms_norm_eps=1e-6, rope_theta=10000.0)
        cfg = drafter_config(2, target)
        cfg._attn_implementation = "sdpa"  # noqa: SLF001  dense reference of the flex mask
        self.module = DepthDFlash(cfg, 2).eval()
        with torch.no_grad():
            self.module.mask_emb.normal_()
            for parameter in self.module.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
        self.embedding, self.head = nn.Embedding(V, H), nn.Linear(H, V, bias=False)
        ids = torch.randint(0, V, (T,))
        self.packed = Packed(ids, torch.zeros(T, dtype=torch.long), torch.arange(T), [(0, 6, T, "math")],
                             torch.randn(R, T, 2 * H), torch.randint(0, V, (T,)))
        config = {"hidden_size": H, "intermediate_size": 32, "num_hidden_layers": 2, "vocab_size": V,
                  "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8, "rms_norm_eps": 1e-6,
                  "rope_theta": 10000.0, "block_size": K, "layer_types": ["full_attention"] * 2,
                  "loopedtf_drafter": {"input_format": "loop-context"}}
        self.adapter = ContextDFlashAdapter(
            config, self.module.state_dict(), self.module.mask_emb.detach(), embed=self.embedding,
            lm_head=self.head, max_len=64, device="cpu", dtype=torch.float32, use_native_ops=False)

    def trained_logits(self, blocks):
        """[(d, a, L_if, k)] -> per block [k - 1, V] logits of the training forward."""
        column = lambda j: torch.tensor([x[j] for x in blocks])
        b = Blocks(a=column(1), d=column(0), lif=column(2), k=column(3), doc=torch.zeros(len(blocks), dtype=torch.long),
                   valid=torch.ones(len(blocks), dtype=torch.bool))
        inp = build_context_inputs(self.packed, b, R, K)
        mask_mod, q_len, kv_len = context_mask_mod(self.packed, b, R, K)
        mask = create_mask(mask_mod, None, None, q_len, kv_len, "cpu")
        with torch.no_grad():
            hidden = self.module(self.packed.feats.reshape(-1, 2 * H)[None], self.embedding(inp["q_tok"])[None],
                                 inp["q_is_mask"], torch.cat([self.packed.pos.repeat(R), inp["q_pos"]])[None], mask)[0]
            logits = self.head(hidden[inp["q_index"]])
        return [logits[i, : x[3] - 1] for i, x in enumerate(blocks)]

    def request(self, d, a, lif, k):
        prefix_len = a + 1 if d == R else a - lif
        return {"prefix_features": self.packed.feats[R - 1], "prefix_len": prefix_len,
                "span_features": None if d == R else self.packed.feats[d - 1, prefix_len : a + 1],
                "head": int(self.packed.input_ids[a + 1]), "k": k}

    def test_every_depth_and_in_flight_length_matches_training(self):
        blocks = [(1, 20, 5, 8), (2, 25, 0, 6), (R, 30, 0, 8), (3, 33, 10, 4), (1, 40, 12, 8), (2, 12, 3, 2)]
        expected = self.trained_logits(blocks)
        for block, reference in zip(blocks, expected):
            self.adapter.reset()
            actual = self.adapter.context_logits([self.request(*block)])[0]
            torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)

    def test_requests_sharing_a_prefix_match_separate_passes(self):
        # Same verified prefix (a - L_if = 20), different depths, spans and block lengths.
        blocks = [(1, 26, 6, 8), (2, 23, 3, 5), (3, 20, 0, 8), (1, 21, 1, 1)]
        expected = self.trained_logits(blocks)
        self.adapter.reset()
        batched = self.adapter.context_logits([self.request(*block) for block in blocks])
        for block, actual, reference in zip(blocks, batched, expected):
            if block[3] == 1:
                self.assertIsNone(actual)
                continue
            torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)

    def test_prefix_cache_follows_growth_and_truncation(self):
        first, later = (1, 20, 5, 8), (2, 30, 4, 8)
        self.adapter.reset()
        self.adapter.context_logits([self.request(*first)])
        grown = self.adapter.context_logits([self.request(*later)])[0]
        self.adapter.truncate(10)
        request = self.request(*later)
        request["prefix_features"] = request["prefix_features"][10:]
        request["prefix_feature_start"] = 10
        regrown = self.adapter.context_logits([request])[0]
        self.adapter.truncate(9)
        with self.assertRaisesRegex(ValueError, "Missing unprojected"):
            self.adapter.context_logits([request])
        reference = self.trained_logits([later])[0]
        torch.testing.assert_close(grown, reference, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(regrown, reference, atol=1e-4, rtol=1e-4)

    def test_exports_of_other_input_formats_are_rejected(self):
        import json
        import tempfile

        from safetensors.torch import save_file

        weights = {k: v.contiguous() for k, v in self.module.state_dict().items() if k != "mask_emb"}
        for fmt, ok in (("loop-context", True), ("inflight-embedding", False)):
            with tempfile.TemporaryDirectory() as directory:
                config = dict(self.adapter.config, dflash_config={"mask_token_id": 3},
                              loopedtf_drafter={"input_format": fmt})
                Path(directory, "config.json").write_text(json.dumps(config))
                save_file(weights, str(Path(directory, "model.safetensors")))
                load = lambda: ContextDFlashAdapter.from_export(
                    directory, embed=self.embedding, lm_head=self.head, max_len=64, device="cpu",
                    dtype=torch.float32, use_native_ops=False)
                if ok:
                    self.assertIsInstance(load(), ContextDFlashAdapter)
                else:
                    with self.assertRaises(ValueError):
                        load()


class DSparkContextAdapter(ContextAdapter):
    """An exported DSpark drafter. ANCHOR_PREDICTS: K - 1 slots per block, the anchor's slot drafting the
    first token, instead of the anchor and K - 1 masks."""

    RANK = 6
    ANCHOR_PREDICTS = False

    def setUp(self):
        import json
        import tempfile

        from safetensors.torch import save_file

        super().setUp()
        torch.manual_seed(7)
        self.module = DepthDFlash(self.module.cfg, 2, heads={"vocab": V, "rank": self.RANK, "type": self.KIND}).eval()
        with torch.no_grad():
            self.module.mask_emb.normal_()
            for parameter in self.module.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
            for weight in (self.module.markov_head.markov_w1.weight, self.module.markov_head.markov_w2.weight):
                weight.normal_()  # a bias large enough to change drafts
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        config = dict(self.adapter.config, block_size=K - self.ANCHOR_PREDICTS, dflash_config={"mask_token_id": 3},
                      loopedtf_drafter={"input_format": "loop-context",
                                        "dspark": {"markov_rank": self.RANK, "markov_head_type": self.KIND,
                                                   "confidence_head_with_markov": True,
                                                   "sample_from_anchor": self.ANCHOR_PREDICTS}})
        Path(self.directory.name, "config.json").write_text(json.dumps(config))
        save_file({k: v.contiguous() for k, v in self.module.state_dict().items() if k != "mask_emb"},
                  str(Path(self.directory.name, "model.safetensors")))
        torch.save({"mask_token_id": 3, "embedding": self.module.mask_emb.detach()},
                   Path(self.directory.name, "mask_embedding.pt"))
        self.adapter = ContextDFlashAdapter.from_export(
            self.directory.name, embed=self.embedding, lm_head=self.head, max_len=64, device="cpu",
            dtype=torch.float32, use_native_ops=False)

    def trained_states(self, blocks):
        """[(d, a, L_if, k)] -> per block the [k - 1, H] backbone states of the slots that draft its tokens
        in the training forward."""
        column = lambda j: torch.tensor([x[j] for x in blocks])
        b = Blocks(a=column(1), d=column(0), lif=column(2), k=column(3), doc=torch.zeros(len(blocks), dtype=torch.long),
                   valid=torch.ones(len(blocks), dtype=torch.bool))
        inp = build_context_inputs(self.packed, b, R, K, anchor_predicts=self.ANCHOR_PREDICTS)
        first = 0 if self.ANCHOR_PREDICTS else 1
        self.assertEqual((inp["S"], inp["q_index"][0].tolist()), (K - 1 + first, list(range(first, K - 1 + first))))
        mask_mod, q_len, kv_len = context_mask_mod(self.packed, b, R, K, anchor_predicts=self.ANCHOR_PREDICTS)
        mask = create_mask(mask_mod, None, None, q_len, kv_len, "cpu")
        with torch.no_grad():
            hidden = self.module(self.packed.feats.reshape(-1, 2 * H)[None], self.embedding(inp["q_tok"])[None],
                                 inp["q_is_mask"], torch.cat([self.packed.pos.repeat(R), inp["q_pos"]])[None], mask)[0]
        return [hidden[inp["q_index"][i, : x[3] - 1]] for i, x in enumerate(blocks)]

    def trained_logits(self, blocks):
        """The training heads decided left to right on those states: logits [k - 1, V] per block."""
        return [rows for rows, _, _ in self.trained_drafts(blocks)]

    def test_requests_sharing_a_prefix_match_separate_passes(self):
        blocks = [(1, 26, 6, 8), (2, 23, 3, 5), (3, 20, 0, 8), (1, 21, 1, 1)]
        self.adapter.reset()
        batched = self.adapter.context_logits([self.request(*block) for block in blocks])
        self.assertIsNone(batched[3])
        for actual, reference in zip(batched, self.trained_logits(blocks[:3])):
            torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)

    def trained_drafts(self, blocks):
        results = []
        for block, states in zip(blocks, self.trained_states(blocks)):
            tokens, rows, confidences = [], [], []
            for slot in range(states.shape[0]):
                previous = torch.tensor([[int(self.packed.input_ids[block[1] + 1]), *tokens]])
                with torch.no_grad():
                    logits, confidence = self.module.head_outputs(states[None, : slot + 1], previous, self.head)
                rows.append(logits[0, slot])
                tokens.append(int(logits[0, slot].argmax()))
                confidences.append(torch.sigmoid(confidence[0, slot]))
            results.append((torch.stack(rows), tokens, torch.stack(confidences)))
        return results

    def test_drafts_and_confidences_match_training(self):
        blocks = [(1, 26, 6, 8), (2, 23, 3, 5), (3, 20, 0, 8), (1, 21, 1, 2)]
        self.adapter.reset()
        drafts = self.adapter.draft_context_many([self.request(*block) for block in [*blocks, (1, 21, 1, 1)]])
        self.assertEqual((drafts[-1].token_ids.numel(), drafts[-1].confidence), (0, None))  # nothing to draft
        changed = []
        for draft, (rows, tokens, confidences), states in zip(drafts, self.trained_drafts(blocks),
                                                              self.trained_states(blocks)):
            self.assertEqual(draft.token_ids.tolist(), tokens)
            torch.testing.assert_close(draft.confidence, confidences, atol=1e-4, rtol=1e-4)
            changed.append(self.head(states).argmax(-1).tolist() != tokens)
        self.assertTrue(any(changed))  # the Markov bias changes drafts

    def test_a_greedy_draft_sums_in_the_heads_dtype(self):
        """Training adds a BF16 bias to BF16 logits. Two tokens whose logits differ by less than BF16 keeps
        are then a tie, which the first one wins; an FP32 sum would draft the second."""
        from vllm.v1.spec_decode.looped_dflash_context import _DSparkHeads

        base = torch.tensor([[1.001953125, 1.00390625]])
        heads = _DSparkHeads("vanilla", torch.zeros(2, 1), torch.zeros(2, 1, dtype=torch.bfloat16), None, None)
        self.assertEqual(int(base.argmax(-1)), 1)
        drafted = heads.draft_base(base)
        self.assertEqual((drafted.dtype, drafted.tolist(), int(drafted.argmax(-1))), (torch.bfloat16, [[1.0, 1.0]], 0))
        self.assertIs(self.adapter.dspark.draft_base(base), base)  # FP32 heads on the CPU: unchanged
        # A head that scales its logits in FP32 (Dory's) trained on the FP32 sum: its logits stay as they are.
        heads.wide_base = True
        self.assertIs(heads.draft_base(base), base)

    def test_slots_per_block(self):
        """Blocks of 8 and 5 draft 7 and 4 tokens: with the anchor and that many masks, or with one slot
        per drafted token when the anchor's slot predicts. A block is at most the anchor and K - 1 tokens."""
        blocks = [(1, 26, 6, 8), (2, 23, 3, 5)]
        before = dict(self.adapter.stats)
        self.adapter.reset()
        self.adapter.draft_context_many([self.request(*block) for block in blocks])
        delta = {k: self.adapter.stats[k] - before.get(k, 0) for k in ("flops_query_rows", "flops_readout_rows")}
        rows = 7 + 4 if self.ANCHOR_PREDICTS else 8 + 5
        self.assertEqual(delta, {"flops_query_rows": rows, "flops_readout_rows": 7 + 4})
        with self.assertRaisesRegex(ValueError, "block length"):
            self.adapter.draft_context_many([self.request(1, 20, 5, K + 1)])
        self.adapter.draft_context_many([self.request(1, 20, 5, K)])

    def test_exports_of_other_input_formats_are_rejected(self):
        self.skipTest("covered by the DFlash export")


class VanillaDSparkContextAdapter(DSparkContextAdapter):
    KIND = "vanilla"


class RnnDSparkContextAdapter(DSparkContextAdapter):
    KIND = "rnn"


class AnchorSlotDSparkContextAdapter(DSparkContextAdapter):
    KIND, ANCHOR_PREDICTS = "vanilla", True


del DSparkContextAdapter  # abstract: its subclasses name the head


class DFlash2ContextAdapter(ContextAdapter):
    """A DFlash-2 drafter: speculators' layers, whose convolutions read the rows before a row in its block, and
    its candidate selector. The inherited tests compare the selector's logits, so the backbone's states, for
    every depth, for blocks shorter than the trained one and for blocks drafted side by side."""

    TAPS = 2

    def setUp(self):
        super().setUp()
        torch.manual_seed(11)
        self.module = DepthDFlash(self.module.cfg, 2, dflash2={
            "vocab": V, "slots": K, "selector_rank": 6, "selector_top_k": 4, "conv_kernel": self.TAPS,
            "conv_group": 8}).eval()
        with torch.no_grad():
            self.module.mask_emb.normal_()
            for parameter in self.module.parameters():  # the convolutions start as the identity
                parameter.add_(0.05 * torch.randn_like(parameter))
            for layer in self.module.layers:  # far from the identity, in the static and the dynamic kernels
                for conv in (layer.attention_conv, layer.mlp_conv):
                    conv.base_kernel.add_(0.3 * torch.randn_like(conv.base_kernel))
                    conv.kernel_projection.weight.normal_(std=0.1)
            selector = self.module.candidate_selector
            for weight in (selector.predecessor_codebook, selector.successor_codebook,
                           selector.hidden_projection.weight):
                weight.normal_(std=0.7)  # transition scores large enough to change drafts
        self.config = dict(self.adapter.config, loopedtf_drafter={
            "input_format": "loop-context",
            "dflash2": {"conv_kernel_size": self.TAPS, "conv_group_size": 8, "selector_rank": 6, "selector_top_k": 4,
                        "block_rows": K}})
        self.adapter = ContextDFlashAdapter(
            self.config, self.module.state_dict(), self.module.mask_emb.detach(), embed=self.embedding,
            lm_head=self.head, max_len=64, device="cpu", dtype=torch.float32, use_native_ops=False)

    def trained_states(self, blocks):
        """[(d, a, L_if, k)] -> per block the [k - 1, H] backbone states of its drafted slots in the training
        forward, which lays out every block as K rows."""
        column = lambda j: torch.tensor([x[j] for x in blocks])
        b = Blocks(a=column(1), d=column(0), lif=column(2), k=column(3), doc=torch.zeros(len(blocks), dtype=torch.long),
                   valid=torch.ones(len(blocks), dtype=torch.bool))
        inp = build_context_inputs(self.packed, b, R, K, chain=False)
        mask_mod, q_len, kv_len = context_mask_mod(self.packed, b, R, K)
        mask = create_mask(mask_mod, None, None, q_len, kv_len, "cpu")
        with torch.no_grad():
            hidden = self.module(self.packed.feats.reshape(-1, 2 * H)[None], self.embedding(inp["q_tok"])[None],
                                 inp["q_is_mask"], torch.cat([self.packed.pos.repeat(R), inp["q_pos"]])[None], mask)[0]
        return [hidden[inp["q_index"][i, : x[3] - 1]] for i, x in enumerate(blocks)]

    def trained_drafts(self, blocks):
        """speculators' selector decided left to right on those states: per block the selector's logits
        [k - 1, V] (-inf outside a slot's candidates) and the tokens."""
        selector, results = self.module.candidate_selector, []
        for block, states in zip(blocks, self.trained_states(blocks)):
            previous, tokens, rows = int(self.packed.input_ids[block[1] + 1]), [], [torch.empty(0, V)]
            for state in states:
                with torch.no_grad():
                    ids, scores = selector.select(self.head(state[None]), state[None], torch.tensor([previous]))
                rows.append(torch.full((1, V), float("-inf")).scatter(1, ids, scores))
                previous = int(ids[0, scores[0].argmax()])
                tokens.append(previous)
            results.append((torch.cat(rows), tokens))
        return results

    def trained_logits(self, blocks):
        return [rows for rows, _ in self.trained_drafts(blocks)]

    def test_drafts_are_the_selectors_walk_over_the_heads_candidates(self):
        blocks = [(1, 26, 6, 8), (2, 23, 3, 5), (3, 20, 0, 8), (1, 21, 1, 2)]
        self.adapter.reset()
        drafts = self.adapter.draft_context_many([self.request(*block) for block in [*blocks, (1, 21, 1, 1)]])
        self.assertEqual((drafts[-1].token_ids.numel(), drafts[-1].confidence), (0, None))  # nothing to draft
        changed = []
        for draft, (_, tokens), states in zip(drafts, self.trained_drafts(blocks), self.trained_states(blocks)):
            self.assertEqual((draft.token_ids.tolist(), draft.confidence), (tokens, None))
            changed.append(self.head(states).argmax(-1).tolist() != tokens)
        self.assertTrue(any(changed))  # the selector changes drafts
        with self.assertRaisesRegex(ValueError, "block length"):
            self.adapter.draft_context_many([self.request(1, 20, 5, K + 1)])

    def test_the_convolutions_shape_the_states(self):
        """The fixture's convolutions are far from the identity: without them the states move by a hundred
        times the tolerance of the comparisons with training."""
        blocks = [(1, 26, 6, 8), (2, 23, 3, 5)]
        with_convolutions = self.trained_states(blocks)
        for layer in self.module.layers:
            layer.reset_convolutions()
        for a, b in zip(with_convolutions, self.trained_states(blocks)):
            self.assertGreater(float((a - b).abs().max()), 0.01)

    def test_exports_of_other_input_formats_are_rejected(self):
        self.skipTest("covered by the DFlash export")

    def test_an_export_loads_with_its_convolutions_and_selector(self):
        import json
        import tempfile

        from safetensors.torch import save_file

        blocks = [(1, 26, 6, 8), (2, 23, 3, 5), (3, 20, 0, 8)]
        requests = [self.request(*block) for block in blocks]
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(json.dumps(dict(self.config, dflash_config={"mask_token_id": 3})))
            save_file({k: v.contiguous() for k, v in self.module.state_dict().items() if k != "mask_emb"},
                      str(Path(directory, "model.safetensors")))
            torch.save({"mask_token_id": 3, "embedding": self.module.mask_emb.detach()},
                       Path(directory, "mask_embedding.pt"))
            loaded = ContextDFlashAdapter.from_export(directory, embed=self.embedding, lm_head=self.head, max_len=64,
                                                      device="cpu", dtype=torch.float32, use_native_ops=False)
        self.assertEqual((loaded.dflash2.taps, loaded.dflash2.group, loaded.dflash2.top_k, loaded.first_slot),
                         (self.TAPS, 8, 4, 1))
        self.adapter.reset()
        for draft, reference in zip(loaded.draft_context_many(requests), self.adapter.draft_context_many(requests)):
            self.assertEqual(draft.token_ids.tolist(), reference.token_ids.tolist())
        broken = dict(self.config, loopedtf_drafter={"input_format": "loop-context",
                                                     "dflash2": dict(self.config["loopedtf_drafter"]["dflash2"],
                                                                     conv_group_size=4)})
        with self.assertRaisesRegex(ValueError, "Unsupported DFlash-2 export"):
            ContextDFlashAdapter(broken, self.module.state_dict(), self.module.mask_emb.detach(),
                                 embed=self.embedding, lm_head=self.head, max_len=64, device="cpu",
                                 dtype=torch.float32, use_native_ops=False)


class ThreeTapDFlash2ContextAdapter(DFlash2ContextAdapter):
    TAPS = 3


class ContextFlopsCounters(ContextAdapter):
    def test_counters_follow_the_request_layout(self):
        blocks = [(4, 20, 3, 8), (2, 30, 5, 4), (R, 25, 0, 8), (1, 40, 7, 1)]
        requests = [self.request(*b) for b in blocks]
        # One shared prefix per drafting call: use the first request's prefix for all.
        prefix_len = requests[0]["prefix_len"]
        requests = [dict(r, prefix_len=prefix_len,
                         span_features=self.packed.feats[d - 1, prefix_len : prefix_len + lif] if lif else None)
                    for r, (d, a, lif, k) in zip(requests, blocks)]
        before = dict(self.adapter.stats)
        self.adapter.context_logits(requests)
        delta = {k: self.adapter.stats[k] - before.get(k, 0) for k in self.adapter.stats if k.startswith("flops_")}
        drafted = [(lif, k) for (_, _, lif, k) in blocks if k > 1]
        self.assertEqual(delta["flops_query_rows"], sum(k for _, k in drafted))
        self.assertEqual(delta["flops_span_rows"], sum(n for n, _ in drafted))
        self.assertEqual(delta["flops_readout_rows"], sum(k - 1 for _, k in drafted))
        self.assertEqual(delta["flops_prefix_pairs"], sum(k for _, k in drafted) * prefix_len)
        self.assertEqual(delta["flops_local_pairs"], sum(k * (n + k) for n, k in drafted))
        for name in ("query_rows", "span_rows", "readout_rows", "prefix_pairs", "local_pairs"):
            self.assertEqual(delta[f"flops_{name}_padded"], delta[f"flops_{name}"])  # no grid on CPU


@unittest.skipUnless(
    os.environ.get("TWODSD_CUDA_TESTS") == "1" and torch.cuda.is_available(),
    "Requires TWODSD_CUDA_TESTS=1 and a GPU",
)
class ContextAdapterCUDA(unittest.TestCase):
    """BF16 FA2/merge path against the FP32 reference path with identical weights."""

    def test_corrected_argmax_gathers_the_same_embedding_as_the_rounded_score_sum(self):
        from vllm.v1.spec_decode.looped_dflash_ops import corrected_argmax_embedding

        table = torch.randn(2073, 33, dtype=torch.bfloat16, device="cuda")
        vocabulary = torch.empty(len(table), 2, dtype=torch.long, device="cuda")[:, 0]
        vocabulary.copy_(torch.arange(len(table) - 1, -1, -1, device="cuda"))
        for dtype in (torch.bfloat16, torch.float32):
            for width in (1, 1024, 1025, len(table)):
                with self.subTest(dtype=dtype, width=width):
                    # Real slot matrices can have a stride between the vocabulary rows of adjacent leaves.
                    logits = torch.zeros(4, 3, 2 * width, device="cuda", dtype=dtype)[:, 1, ::2]
                    bias = torch.zeros_like(logits, dtype=torch.bfloat16)
                    logits[0].fill_(-torch.inf)
                    logits[1, -1] = torch.nan
                    logits[1, width // 2] = torch.nan
                    logits[2].fill_(1)
                    bias[2, -1] = 0.0015  # BF16 addition rounds to a tie, whereas FP32 keeps the difference.
                    logits[3].normal_()
                    bias[3].normal_()
                    for ids in (None, vocabulary[:width]):
                        expected = (logits + bias.to(dtype)).argmax(-1)
                        if ids is not None:
                            expected = ids[expected]
                        token, embedding = corrected_argmax_embedding(logits, bias, table, ids)
                        self.assertTrue(torch.equal(token, expected))
                        self.assertTrue(torch.equal(embedding, table[expected]))

    def test_native_flash_matches_fp32_reference(self):
        torch.manual_seed(7)
        hidden, vocab = 256, 512
        target = SimpleNamespace(hidden_size=hidden, intermediate_size=512, num_attention_heads=4,
                                 num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, rope_theta=10000.0)
        module = DepthDFlash(drafter_config(2, target), 2)
        with torch.no_grad():
            module.mask_emb.normal_()
            for parameter in module.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
        weights = {k: v.to(torch.bfloat16) for k, v in module.state_dict().items()}
        embedding = nn.Embedding(vocab, hidden).to(device="cuda", dtype=torch.bfloat16)
        head = nn.Linear(hidden, vocab, bias=False).to(device="cuda", dtype=torch.bfloat16)
        config = {"hidden_size": hidden, "intermediate_size": 512, "num_hidden_layers": 2, "vocab_size": vocab,
                  "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "rms_norm_eps": 1e-6,
                  "rope_theta": 10000.0, "block_size": 16, "layer_types": ["full_attention"] * 2,
                  "loopedtf_drafter": {"input_format": "loop-context"}}
        native = ContextDFlashAdapter(config, weights, weights["mask_emb"], embed=embedding, lm_head=head,
                                      max_len=256, device="cuda", dtype=torch.bfloat16, use_native_ops=True,
                                      use_cuda_graph=False)
        embedding_fp32, head_fp32 = embedding.weight.float(), head.weight.float()
        reference = ContextDFlashAdapter(
            config, {k: v.float() for k, v in weights.items()}, weights["mask_emb"].float(),
            embed=lambda ids: F.embedding(ids, embedding_fp32), lm_head=lambda h: F.linear(h, head_fp32),
            max_len=256, device="cuda", dtype=torch.float32, use_native_ops=False, use_cuda_graph=False)
        features = torch.randn(200, 2 * hidden, device="cuda").to(torch.bfloat16)
        features32 = features.float()
        for prefix_len, shapes in ((70, ((0, 16), (5, 8), (23, 4), (63, 16), (1, 2))), (130, ((12, 16), (0, 3)))):
            requests = [
                {"prefix_features": features, "prefix_len": prefix_len,
                 "span_features": torch.randn(n, 2 * hidden, device="cuda").to(torch.bfloat16) if n else None,
                 "head": 7 + i, "k": k}
                for i, (n, k) in enumerate(shapes)
            ]
            fp32 = [dict(r, prefix_features=features32,
                         span_features=None if r["span_features"] is None else r["span_features"].float())
                    for r in requests]
            for actual, expected in zip(native.context_logits(requests), reference.context_logits(fp32)):
                # BF16 rounding stays below 0.015 here; a span shifted by one position moves logits by 0.04+.
                torch.testing.assert_close(actual.float(), expected, atol=0.025, rtol=0)


@unittest.skipUnless(
    os.environ.get("TWODSD_CUDA_TESTS") == "1" and torch.cuda.is_available(),
    "Requires TWODSD_CUDA_TESTS=1 and a GPU",
)
class ContextGraphsCUDA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        h = 256
        target = SimpleNamespace(hidden_size=h, intermediate_size=512, num_attention_heads=4,
                                 num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, rope_theta=10000.)
        module = DepthDFlash(drafter_config(2, target), 2)
        with torch.no_grad():
            module.mask_emb.normal_()
        self.weights = {k: v.to(torch.bfloat16) for k, v in module.state_dict().items()}
        self.embedding = nn.Embedding(512, h).to(device="cuda", dtype=torch.bfloat16)
        self.head = nn.Linear(h, 512, bias=False).to(device="cuda", dtype=torch.bfloat16)
        self.config = dict(hidden_size=h, intermediate_size=512, num_hidden_layers=2, vocab_size=512,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6,
                           rope_theta=10000., block_size=16, layer_types=["full_attention"] * 2,
                           loopedtf_drafter={"input_format": "loop-context"})
        self.features = torch.randn(240, 2 * h, device="cuda", dtype=torch.bfloat16)
        self.eager = self.adapter(False)

    def adapter(self, graph, **kwargs):
        return ContextDFlashAdapter(
            self.config, self.weights, self.weights["mask_emb"], embed=self.embedding, lm_head=self.head,
            max_len=256, device="cuda", dtype=torch.bfloat16, use_native_ops=True,
            use_cuda_graph=graph, batched_graph_min_calls=2, **kwargs)

    def requests(self, prefix, shapes=((0, 16), (5, 8), (23, 4)), seed=0):
        return [dict(prefix_features=self.features, prefix_len=prefix,
                     span_features=self.features[seed:seed + n] if n else None, head=7 + i + seed, k=k)
                for i, (n, k) in enumerate(shapes)]

    def test_replay_is_bitwise_with_live_prefix_spans_and_heads(self):
        graph = self.adapter(True)
        retained = None
        for index, prefix in enumerate((70, 70, 130, 130, 31, 31, 100, 100)):
            if index == 4:
                graph.truncate(10)
                self.eager.truncate(10)
            if index == 6:
                graph.reset()
                self.eager.reset()
            req = self.requests(prefix, seed=index)
            expected, actual = self.eager.context_logits(req), graph.context_logits(req)
            for a, b in zip(actual, expected):
                self.assertTrue(torch.equal(a, b), (index, (a - b).abs().max().item()))
            if retained:
                for a, b in zip(*retained):
                    self.assertTrue(torch.equal(a, b), "Replay overwrote a public logits result")
            retained = (actual, [a.clone() for a in actual])
        self.assertEqual(graph.stats["context_graph_captures"], 1)
        self.assertEqual(graph.stats["context_graph_replays"], 7)
        self.assertGreater(graph.stats["context_graph_cache_bytes"], 0)
        shapes = ((12, 8), (0, 4), (1, 1))
        for _ in range(3):
            req = self.requests(80, shapes)
            expected = self.eager.draft_context_many(req)
            actual = graph.draft_context_many(req)
            for a, b in zip(actual, expected):
                self.assertTrue(torch.equal(a.token_ids, b.token_ids))
        self.assertEqual(graph.stats["context_graph_captures"], 2)
        self.assertEqual(graph.context_logits([]), [])
        self.assertEqual(graph.context_logits(self.requests(80, ((0, 1),))), [None])

    def test_shape_and_memory_budget_fallbacks_preserve_logits(self):
        for limits, reason in ((dict(batched_graph_max_shape_bytes=1), "oversize"),
                               (dict(batched_graph_max_bytes=1), "budget")):
            graph = self.adapter(True, **limits)
            for _ in range(3):
                req = self.requests(70)
                for a, b in zip(graph.context_logits(req), self.eager.context_logits(req)):
                    self.assertTrue(torch.equal(a, b))
            self.assertEqual(graph.stats["context_graph_captures"], 0)
            self.assertEqual(graph.stats[f"context_graph_{reason}_fallbacks"], 2)


@unittest.skipUnless(
    os.environ.get("TWODSD_CUDA_TESTS") == "1" and torch.cuda.is_available(),
    "Requires TWODSD_CUDA_TESTS=1 and a GPU",
)
class ContextGridCUDA(unittest.TestCase):
    """Startup drafting grid: padded calls replay prewarmed graphs instead of layout-keyed ones."""

    setUp = ContextGraphsCUDA.setUp
    adapter = ContextGraphsCUDA.adapter
    requests = ContextGraphsCUDA.requests
    layouts = (((0, 16),), ((5, 8), (23, 4)), ((3, 16), (0, 16), (17, 9)), ((24, 16),), ((1, 2), (8, 16)))

    def test_worker_grid_uses_the_supplied_head_and_respects_explicit_graph_settings(self):
        import json
        import tempfile

        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as directory:
            config = dict(self.config, dflash_config={"mask_token_id": 3})
            Path(directory, "config.json").write_text(json.dumps(config))
            save_file({k: v.cpu().contiguous() for k, v in self.weights.items() if k != "mask_emb"},
                      str(Path(directory, "model.safetensors")))

            def load(**options):
                return ContextDFlashAdapter.from_export(directory, embed=self.embedding, lm_head=self.head,
                    max_len=256, device="cuda", dtype=torch.bfloat16, **options)

            optimized = load(ordinary_dflash_grid=True)
            self.assertIs(optimized.lm_head, self.head)
            self.assertTrue(optimized._fast.defer_logits)
            self.assertIsNone(optimized._fast.head)
            self.assertFalse(optimized._fast.fused_kernels)
            self.assertIsNone(load()._fast)
            self.assertIsNone(load(ordinary_dflash_grid=True, fast_grid=False)._fast)
            self.assertIsNone(load(ordinary_dflash_grid=True, use_cuda_graph=False)._fast)

    def test_argmax_honors_strided_logits_and_scale(self):
        from vllm.v1.spec_decode.looped_dflash_ops import scaled_argmax

        vocab = 4103
        # A sliced vocabulary can have padding before, between, and after its real columns.
        storage = torch.full((6, 2 * vocab + 5), 200., device="cuda", dtype=torch.bfloat16)
        logits = storage[1::2, 1:2 * vocab + 1:2]
        logits.zero_()
        logits[0, [4000, 4100]] = 8.  # Equal maxima in different reduction chunks.
        logits[1, [5, 4101]] = 4.
        logits[2, [30, 4102]] = 2.
        scale = torch.full((2 * vocab + 5,), 100., device="cuda")[3:2 * vocab + 3:2]
        scale.fill_(1.)
        scale[4101:] = 3.
        for values in (logits, logits.contiguous()):
            for gains in (None, scale, scale.contiguous()):
                with self.subTest(logit_stride=values.stride(), scale_stride=None if gains is None else gains.stride()):
                    expected = values.float() if gains is None else values.float() * gains
                    self.assertTrue(torch.equal(scaled_argmax(values, gains), expected.argmax(-1)))

    def grid(self, **kwargs):
        adapter = self.adapter(True, **kwargs)
        report = adapter.prewarm_grid(16, (1, 2, 4), (0, 8, 24))
        self.assertTrue(report["enabled"])
        self.assertEqual(report["graphs"], 9)
        return adapter

    def test_token_graphs_materialize_logits_only_for_the_shape_requested(self):
        from unittest.mock import patch

        reference = self.adapter(True)
        lean = self.adapter(True)
        for adapter, deferred in ((reference, False), (lean, True)):
            cache_addresses = (adapter.k_cache.data_ptr(), adapter.v_cache.data_ptr())
            adapter.configure_fast_grid(fused_kernels=False, defer_logits=deferred)
            adapter.prewarm_grid(16, (1, 2), (0, 8))
            self.assertEqual((adapter.k_cache.data_ptr(), adapter.v_cache.data_ptr()), cache_addresses)
        self.assertTrue(all(g.logits is None for g in lean._grid_graphs.values()))
        self.assertTrue(all(g.logits is not None for g in reference._grid_graphs.values()))
        req = self.requests(48, ((5, 8),))
        expected = reference.context_logits(req)[0]
        saved = lean.draft_context_many(req)[0].token_ids
        self.assertTrue(torch.equal(saved, expected.argmax(-1)))
        with patch.object(lean, "lm_head", side_effect=RuntimeError("capture failed")):
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                lean.context_logits(req)
        self.assertTrue(torch.equal(lean.draft_context_many(req)[0].token_ids, saved))
        saved_logits = lean.context_logits(req)[0]
        self.assertTrue(torch.equal(saved_logits, expected))

        self.assertEqual([s for s, g in lean._grid_graphs.items() if g.logits is not None], [(1, 8)])
        captures = lean.stats["graph_captures"]
        for shapes in (((0, 8), (3, 7)), ((0, 16),), ((5, 8),), ((9, 8),)):
            other = self.requests(50, shapes, seed=3)
            for one, two in zip(lean.draft_context_many(other), reference.draft_context_many(other)):
                self.assertTrue(torch.equal(one.token_ids, two.token_ids))
        self.assertTrue(torch.equal(lean.context_logits(req)[0], expected))
        self.assertEqual(lean.stats["graph_captures"], captures)
        self.assertTrue(torch.equal(saved, expected.argmax(-1)))
        self.assertTrue(torch.equal(saved_logits, expected))

    def test_deferred_logits_keep_the_head_transform_and_strided_vocabulary(self):
        original = self.head
        scale = torch.arange(1, 513, device="cuda", dtype=torch.float32) / 512

        def transformed(hidden):
            logits = 3 * (original(hidden).float() / 3).tanh() * scale
            packed = torch.stack((torch.full_like(logits, 1000), logits), dim=-1)
            return packed.flatten(1)[:, 1::2]

        self.head = transformed
        adapter = self.adapter(True)
        adapter.configure_fast_grid(fused_kernels=False, defer_logits=True)
        adapter.prewarm_grid(16, (1,), (0, 8))
        requests = self.requests(64, ((3, 12),))
        ids = adapter.draft_context_many(requests)[0].token_ids.clone()
        logits = adapter.context_logits(requests)[0]
        self.assertEqual(logits.dtype, torch.float32)
        self.assertTrue(torch.equal(ids, logits.argmax(-1)))
        adapter.grid_eager = True
        self.assertTrue(torch.equal(adapter.context_logits(requests)[0], logits))

    def test_callable_argmax_preserves_precision_and_nonfinite_ordering(self):
        # A user-supplied logits processor may keep double-precision scores or mark invalid rows.
        def readout(hidden):
            logits = torch.zeros((len(hidden), 512), dtype=torch.float64, device=hidden.device)
            logits[:, 0] = 1.
            logits[:, 1] = 1. + 1e-12
            logits[::2, 0] = torch.inf
            logits[::2, 2] = torch.nan
            return logits

        self.head = readout
        adapter = self.adapter(True)
        adapter.configure_fast_grid(fused_kernels=False)
        adapter.prewarm_grid(16, (1,), (0,))
        req = self.requests(32, ((0, 8),))
        logits = adapter.context_logits(req)[0]
        self.assertTrue(torch.equal(adapter.draft_context_many(req)[0].token_ids, logits.argmax(-1)))

    def test_scaled_argmax_prefers_the_first_nan_across_chunks(self):
        from vllm.v1.spec_decode.looped_dflash_ops import scaled_argmax

        logits = torch.full((4, 4111), -torch.inf, device="cuda")
        logits[1, [34, 4107]] = torch.inf
        logits[2, [7, 4097]] = torch.nan
        logits[3, 8] = torch.inf
        logits[3, 4097] = torch.nan
        for scale in (None, torch.ones(4111, device="cuda")):
            expected = logits if scale is None else logits * scale
            self.assertTrue(torch.equal(scaled_argmax(logits, scale), expected.argmax(-1)))

    def test_grid_replay_is_bitwise_with_the_padded_eager_layout(self):
        graph, eager = self.grid(), self.grid()
        eager.grid_eager = True
        retained = None
        for index, (prefix, shapes) in enumerate(zip((70, 70, 130, 31, 100), self.layouts)):
            req = self.requests(prefix, shapes, seed=index)
            actual = graph.context_logits(req)
            for a, b in zip(actual, eager.context_logits(req)):
                self.assertTrue(torch.equal(a, b), (index, (a.float() - b.float()).abs().max().item()))
            if retained:
                for a, b in zip(*retained):
                    self.assertTrue(torch.equal(a, b), "Replay overwrote a public logits result")
            retained = (actual, [a.clone() for a in actual])
        self.assertEqual(graph.stats["grid_graph_replays"], len(self.layouts))
        self.assertEqual(graph.stats["context_graph_captures"], 0)
        self.assertEqual(graph.stats["grid_outside_calls"], 0)

    def test_grid_matches_the_unpadded_layout_path(self):
        graph = self.grid()
        for index, (prefix, shapes) in enumerate(zip((70, 70, 130, 31, 100), self.layouts)):
            req = self.requests(prefix, shapes, seed=index)
            for a, b in zip(graph.context_logits(req), self.eager.context_logits(req)):
                # Padding changes GEMM shapes and key order only; BF16 rounding, as against FP32 above.
                torch.testing.assert_close(a.float(), b.float(), atol=0.025, rtol=0)
                self.assertTrue(torch.equal(a.argmax(-1), b.argmax(-1)))

    def test_calls_outside_the_grid_take_the_layout_path(self):
        graph = self.grid()
        for shapes in (((25, 16),), ((0, 16),) * 5):
            req = self.requests(70, shapes)
            for a, b in zip(graph.context_logits(req), self.eager.context_logits(req)):
                self.assertTrue(torch.equal(a, b))
        self.assertEqual(graph.stats["grid_outside_calls"], 2)
        self.assertEqual(graph.stats["grid_graph_replays"], 0)


@unittest.skipUnless(
    os.environ.get("TWODSD_CUDA_TESTS") == "1" and torch.cuda.is_available(),
    "Requires TWODSD_CUDA_TESTS=1 and a GPU",
)
class DFlash2CUDA(unittest.TestCase):
    """A DFlash-2 drafter on the GPU: its two kernels against the tensor code, and every drafting path (layout,
    padded grid, fast grid, each eager and as graphs) against the others."""

    layouts = ContextGridCUDA.layouts
    requests = ContextGraphsCUDA.requests

    def setUp(self):
        torch.manual_seed(23)
        h = 256
        target = SimpleNamespace(hidden_size=h, intermediate_size=512, num_attention_heads=4,
                                 num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6, rope_theta=10000.)
        module = DepthDFlash(drafter_config(2, target), 2, dflash2={
            "vocab": 512, "slots": 16, "selector_rank": 32, "selector_top_k": 8, "conv_kernel": 2, "conv_group": 16})
        with torch.no_grad():
            module.mask_emb.normal_()
            for layer in module.layers:
                for conv in (layer.attention_conv, layer.mlp_conv):
                    conv.base_kernel.add_(0.3 * torch.randn_like(conv.base_kernel))
                    conv.kernel_projection.weight.normal_(std=0.02)
            selector = module.candidate_selector
            for weight in (selector.predecessor_codebook, selector.successor_codebook,
                           selector.hidden_projection.weight):
                weight.normal_(std=0.3)
        self.weights = {k: v.to(torch.bfloat16) for k, v in module.state_dict().items()}
        self.embedding = nn.Embedding(512, h).to(device="cuda", dtype=torch.bfloat16)
        self.head = nn.Linear(h, 512, bias=False).to(device="cuda", dtype=torch.bfloat16)
        self.config = dict(hidden_size=h, intermediate_size=512, num_hidden_layers=2, vocab_size=512,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=64, rms_norm_eps=1e-6,
                           rope_theta=10000., block_size=16, layer_types=["full_attention"] * 2,
                           loopedtf_drafter={"input_format": "loop-context", "dflash2": {
                               "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 32,
                               "selector_top_k": 8, "block_rows": 16}})
        self.features = torch.randn(240, 2 * h, device="cuda", dtype=torch.bfloat16)
        self.eager = self.adapter(False)

    def adapter(self, graph, **kwargs):
        return ContextDFlashAdapter(
            self.config, self.weights, self.weights["mask_emb"], embed=self.embedding, lm_head=self.head,
            max_len=256, device="cuda", dtype=torch.bfloat16, use_native_ops=True,
            use_cuda_graph=graph, batched_graph_min_calls=2, **kwargs)

    def test_failed_slot_capture_preserves_stream_and_can_retry(self):
        from unittest.mock import patch

        adapter = self.adapter(True)
        caller = torch.cuda.Stream(device=adapter.device)
        original = adapter._dflash2_slots
        def fail_in_capture(hidden, heads, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                heads[0].item()
            return original(hidden, heads, *args, **kwargs)

        with torch.cuda.stream(caller):
            with patch.object(adapter, "_dflash2_slots", fail_in_capture):
                with self.assertRaises(RuntimeError):
                    adapter._slot_loop(1, 3)
            self.assertEqual(torch.cuda.current_stream(), caller)
            self.assertNotIn((1, 3), adapter._dspark_loops)
            loop = adapter._slot_loop(1, 3)
            loop.graph.replay()
            self.assertEqual(loop.tokens.shape, (1, 3))

    def test_failed_grid_capture_discards_its_pool_and_partial_grid(self):
        from unittest.mock import patch

        adapter = self.adapter(True)
        original = adapter._grid_forward
        def fail_second_shape(inputs, count, rows, block):
            if rows and torch.cuda.is_current_stream_capturing():
                inputs.heads[0].item()
            return original(inputs, count, rows, block)

        caller = torch.cuda.Stream(device=adapter.device)
        with torch.cuda.stream(caller):
            with patch.object(adapter, "_grid_forward", fail_second_shape):
                with self.assertRaises(RuntimeError):
                    adapter.prewarm_grid(4, (1,), (0, 2))
            self.assertEqual(torch.cuda.current_stream(), caller)
            self.assertFalse(adapter._grid_graphs)
            self.assertIsNone(adapter._grid_pool)
            self.assertEqual(adapter.prewarm_grid(4, (1,), (0, 2))["graphs"], 2)

    def grid(self, **kwargs):
        adapter = self.adapter(True, **kwargs)
        self.assertEqual(adapter.prewarm_grid(16, (1, 2, 4), (0, 8, 24))["graphs"], 9)
        return adapter

    def states(self, adapter, requests):
        """The backbone states of the drafted slots, per request: what the selector reads."""
        with torch.inference_mode():
            return [x.clone() for x in adapter._context_outputs(requests, owned=False)[0]]  # noqa: SLF001

    def test_the_kernels_are_the_tensor_code(self):
        from vllm.v1.spec_decode.looped_dflash_context import _DFlash2

        torch.manual_seed(1)
        rows, width, group = 37, 96, 16
        slots = (torch.arange(rows, device="cuda") % 5)
        # BF16: the kernel sums in FP32 and rounds once, so it is the FP32 result of its BF16 inputs, rounded.
        for taps, dtype, tolerance in ((2, torch.float32, 1e-5), (3, torch.float32, 1e-5), (2, torch.bfloat16, 5e-3)):
            base = (torch.randn(2, taps, width, device="cuda")).to(dtype)
            projection = (0.1 * torch.randn(2 * taps * (width // group), width, device="cuda")).to(dtype)
            x = torch.randn(rows, width, device="cuda").to(dtype)
            native = _DFlash2(taps, group, 4, (((base, projection),) * 2,), None, None, None, True)
            reference = _DFlash2(taps, group, 4, (((base.float(), projection.float()),) * 2,), None, None, None, False)
            for part in (0, 1):
                prepared, kernels = native.prepare(0, part, x, slots)
                expected = reference._conv(x.float(), kernels.float(), base[0].float(), slots, 0)  # noqa: SLF001
                torch.testing.assert_close(prepared.float(), expected, atol=tolerance, rtol=tolerance)
                torch.testing.assert_close(
                    native.finish(0, part, x, kernels, slots).float(),
                    reference.finish(0, part, x.float(), kernels.float(), slots), atol=tolerance, rtol=tolerance)
            self.assertGreater(float((prepared.float() - x.float() * base[0, 0].float()).abs().max()), 0.5)
            # A block's first row reads itself only; the others the rows before them.
            alone = x.float() * (base[0, 0].float() + kernels.float().view(rows, 2, taps, -1)[:, 0, 0]
                                 .repeat_interleave(group, -1))
            torch.testing.assert_close(prepared[::5].float(), alone[::5], atol=tolerance, rtol=tolerance)
            self.assertGreater(float((prepared[1::5].float() - alone[1::5]).abs().max()), 0.5)
        for vocab, rank, top, dtype in ((300, 6, 5, torch.float32), (512, 32, 8, torch.bfloat16)):
            blocks, length = 7, 9
            codebooks = [torch.randn(vocab, rank, device="cuda").to(dtype) for _ in range(2)]
            values = torch.randn(blocks, length, top, device="cuda")
            ids = torch.stack([torch.randperm(vocab, device="cuda")[:top] for _ in range(blocks * length)]).view(
                blocks, length, top)
            projected = torch.randn(blocks, length, rank, device="cuda")
            heads = torch.randint(0, vocab, (blocks,), device="cuda")
            native, reference = (_DFlash2(2, 16, top, (), *codebooks, None, flag) for flag in (True, False))
            tokens, _ = native.walk(values, ids, projected, heads)
            expected, scores = reference.walk(values, ids, projected, heads, scores=True)
            self.assertTrue(torch.equal(tokens, expected))
            self.assertFalse(torch.equal(expected, ids.gather(-1, values.argmax(-1, keepdim=True))[..., 0]))
            self.assertEqual(tuple(scores.shape), (blocks, length, top))

    def test_native_states_are_the_fp32_reference(self):
        embedding, head = self.embedding.weight.float(), self.head.weight.float()
        reference = ContextDFlashAdapter(
            self.config, {k: v.float() for k, v in self.weights.items()}, self.weights["mask_emb"].float(),
            embed=lambda ids: F.embedding(ids, embedding), lm_head=lambda h: F.linear(h, head),
            max_len=256, device="cuda", dtype=torch.float32, use_native_ops=False, use_cuda_graph=False)
        features = self.features.float()
        plain = ContextDFlashAdapter(
            dict(self.config, loopedtf_drafter={"input_format": "loop-context"}), self.weights,
            self.weights["mask_emb"], embed=self.embedding, lm_head=lambda h: h, max_len=256, device="cuda",
            dtype=torch.bfloat16, use_native_ops=True, use_cuda_graph=False)
        for index, (prefix, shapes) in enumerate(zip((70, 70, 130, 31, 100), self.layouts)):
            req = self.requests(prefix, shapes, seed=index)
            fp32 = [dict(r, prefix_features=features,
                         span_features=None if r["span_features"] is None else r["span_features"].float())
                    for r in req]
            without = self.states(plain, req)
            for a, b, c in zip(self.states(self.eager, req), self.states(reference, fp32), without):
                # BF16 rounding through two layers: a couple of BF16 steps of a state.
                torch.testing.assert_close(a.float(), b, atol=0.02, rtol=0.02)
                self.assertGreater(float((a.float() - c.float()).abs().max()), 0.1)  # the convolutions matter

    def test_graphs_replay_the_eager_paths(self):
        """Layout graphs and the selector's graph: the same states and tokens as without graphs, and the
        selector's kernel names the tokens of the tensor code (the logits path)."""
        from vllm.v1.spec_decode.looped_dflash_ops import add_rms_norm

        graph = self.adapter(True)
        for index, prefix in enumerate((70, 70, 130, 130, 31, 31)):
            for shapes in (((0, 16), (5, 8), (23, 4)), ((3, 16), (0, 16))):
                req = self.requests(prefix, shapes, seed=index)
                for a, b in zip(self.states(graph, req), self.states(self.eager, req)):
                    self.assertTrue(torch.equal(a, b))
                drafts, expected = graph.draft_context_many(req), self.eager.draft_context_many(req)
                logits = self.eager.context_logits(req)
                for a, b, rows, r in zip(drafts, expected, logits, req):
                    self.assertTrue(torch.equal(a.token_ids, b.token_ids))
                    self.assertTrue(torch.equal(a.token_ids, rows.argmax(-1)))
                    self.assertEqual((a.token_ids.numel(), int(torch.isfinite(rows).sum())), (r["k"] - 1, 8 * (r["k"] - 1)))
        self.assertGreater(graph.stats["context_graph_replays"], 0)
        self.assertEqual(len(graph._dspark_loops), 1)  # noqa: SLF001  two blocks of 16; other lengths decide eagerly
        fused, separate = self.eager, self.adapter(False)
        separate._finish_residual = lambda layer, part, update, kernels, slots, hidden, weight: add_rms_norm(  # noqa: SLF001
            hidden, separate.dflash2.finish(layer, part, update, kernels, slots), weight, separate.eps)
        req = self.requests(70)
        for a, b in zip(self.states(fused, req), self.states(separate, req)):
            self.assertTrue(torch.equal(a, b))  # one kernel for the output side, the residual sum and the norm

    def test_the_grid_paths_are_the_layout_path(self):
        """Padded grid calls (blocks shorter than the grid's stand in front of placeholder rows): bitwise the
        same eagerly and replayed, and the layout path's states up to BF16 rounding, for the default grid and
        the fast one; the fast grid without fused kernels is bitwise the default grid."""
        grids = {"default": self.grid(), "plain fast": self.grid(fast_grid={"fused_kernels": False}),
                 "fast": self.grid(fast_grid=True)}
        eager = {name: self.grid(fast_grid=options) for name, options in
                 (("default", None), ("fast", True))}
        for adapter in eager.values():
            adapter.grid_eager = True
        agree = total = 0
        for index, (prefix, shapes) in enumerate(zip((70, 70, 130, 31, 100), self.layouts)):
            req = self.requests(prefix, shapes, seed=index)
            reference = self.states(self.eager, req)
            tokens = self.eager.draft_context_many(req)
            states = {name: self.states(adapter, req) for name, adapter in grids.items()}
            for name, adapter in eager.items():
                for a, b in zip(states[name], self.states(adapter, req)):
                    self.assertTrue(torch.equal(a, b), name)
            for a, b in zip(states["default"], states["plain fast"]):
                self.assertTrue(torch.equal(a, b))
            for name, adapter in grids.items():
                for a, b in zip(states[name], reference):
                    torch.testing.assert_close(a.float(), b.float(), atol=0.02, rtol=0.02)
                # The selector inside the graph decides what the tensor code decides on the graph's states.
                for a, b, rows in zip(adapter.draft_context_many(req), tokens, adapter.context_logits(req)):
                    self.assertTrue(torch.equal(a.token_ids, rows.argmax(-1)), name)
                    agree += int((a.token_ids == b.token_ids).sum())
                    total += a.token_ids.numel()
        for adapter in grids.values():
            self.assertEqual((adapter.stats["grid_graph_replays"], adapter.stats["grid_outside_calls"]),
                             (3 * len(self.layouts), 0))
            self.assertEqual(len(adapter._dspark_loops), 0)  # noqa: SLF001  no second graph for the selector
        self.assertGreater(agree / total, 0.97)  # BF16 rounding moves a near-tie at most


if __name__ == "__main__":
    unittest.main()
