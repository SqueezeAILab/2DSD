"""Trace generation helpers (CPU): online loop stopping, KV-policy selection and admission."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from training.drafter.traces import LOOP_STRIDE, LoopWatch, loop_onset, reserved_blocks, target_policy


def online(ids, rng):
    """Feed ids in random-sized deltas, as engine steps do, and return the first reported onset."""
    watch, i = LoopWatch(), 0
    while i < len(ids):
        step = rng.randint(1, 40)
        onset = watch.extend(ids[i:i + step])
        i += step
        if onset is not None:
            return onset
    return None


class RegenerationTests(unittest.TestCase):
    """launch --regenerate: the loop-stopped responses of a trace directory are generated again without the
    loop stop and take their old places."""

    def row(self, number, pool, reason, sampling=None):
        return {"pool": pool, "source": "s", "domain": "chat", "origin": "o", "prompt_id": f"p{number}",
                "prompt_ids": [1, 2, number], "id": f"p{number}" + ("#sampled" if sampling else ""),
                "sampling": sampling, "model": "ouro-1.4b-thinking", "output_ids": [5] * 10,
                "finish_reason": reason, "loop_onset": 10 if reason == "loop" else None, "degenerate": False}

    def test_the_cut_responses_are_queued_as_they_were_and_put_back_in_place(self):
        from training.drafter import traces

        sampled = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "seed": 7}
        pools = {"train": [self.row(0, "train", "stop"), self.row(1, "train", "loop"),
                           self.row(1, "train", "loop", sampled), self.row(2, "train", "length")],
                 "dev": [self.row(3, "dev", "loop"), self.row(4, "dev", "stop")]}
        with tempfile.TemporaryDirectory() as root:
            source, out = Path(root) / "source", Path(root) / "out"
            source.mkdir()
            for pool, rows in pools.items():
                (source / f"{pool}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            settings = {"model": "ouro-1.4b-thinking", "variant": "w64", "target_path": "/unused", "target": "t",
                        "prompts": None, "budget": 64, "pools": ["dev", "train"], "sampled_fraction": 0.25,
                        "kv_policy": "auto", "window": 64, "ouro_tokenizer": "x", "gpu_lock_dir": "",
                        "regenerate": str(source), "loop_stop": False}
            traces.init(out, settings)
            pending = [json.loads(line) for line in (out / "queue" / "pending.jsonl").read_text().splitlines()]
            self.assertEqual([(r["id"], r["pool"], r["prompt_ids"], r["sampling"]) for r in pending],
                             [("p3", "dev", [1, 2, 3], None), ("p1", "train", [1, 2, 1], None),
                              ("p1#sampled", "train", [1, 2, 1], sampled)])
            self.assertNotIn("output_ids", pending[0])
            recorded = json.loads((out / "queue" / "init.json").read_text())
            self.assertEqual((recorded["loop_stop"], recorded["pending"], recorded["pending_sampled"]), (None, 3, 1))
            with self.assertRaisesRegex(RuntimeError, "no finished trace"):
                traces.collect(out)
            # Two of the three have run to the budget; the long one ends in repetition.
            done = [{**pending[0], "model": "ouro-1.4b-thinking", "output_ids": [7, 8] * 5, "finish_reason": "stop",
                     "loop_onset": None},
                    {**pending[1], "model": "ouro-1.4b-thinking", "output_ids": [9] * 600, "finish_reason": "length",
                     "loop_onset": None}]
            (out / "raw").mkdir()
            (out / "raw" / "gpu0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in done))
            traces.collect(out, allow_missing=True)
            train = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
            self.assertEqual([(r["id"], r["finish_reason"], len(r["output_ids"]), r["degenerate"]) for r in train],
                             [("p0", "stop", 10, False), ("p1", "length", 600, True), ("p1#sampled", "loop", 10, False),
                              ("p2", "length", 10, False)])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual({k: manifest["train"][k] for k in ("traces", "missing", "regenerated", "loop_stopped",
                                                                "degenerate", "sampled")},
                             {"traces": 4, "missing": 1, "regenerated": 1, "loop_stopped": 1, "degenerate": 1,
                              "sampled": 1})
            self.assertEqual({k: manifest["dev"][k] for k in ("traces", "missing", "regenerated", "loop_stopped")},
                             {"traces": 2, "missing": 0, "regenerated": 1, "loop_stopped": 0})
            # A restart queues what is left.
            traces.init(out, settings)
            self.assertEqual([json.loads(line)["id"] for line in
                              (out / "queue" / "pending.jsonl").read_text().splitlines()], ["p1#sampled"])
            with self.assertRaisesRegex(RuntimeError, "traces of ouro-1.4b-thinking, not of dory1.0-4b"):
                traces.init(Path(root) / "other", dict(settings, model="dory1.0-4b"))

    def test_regeneration_checks_original_variant_config_and_budget(self):
        from training.drafter import traces

        with tempfile.TemporaryDirectory() as root:
            source = Path(root)
            settings = dict(model="ouro-1.4b-thinking", variant="w64", target_path=root,
                            target_config_sha256="selected", pools=["train"], budget=64, regenerate=root)
            for field, wrong in (("variant", "original"), ("target_config_sha256", "other"),
                                 ("max_total_tokens", 32)):
                with self.subTest(field=field):
                    row = {**self.row(0, "train", "loop"), field: wrong}
                    (source / "train.jsonl").write_text(json.dumps(row) + "\n")
                    with self.assertRaisesRegex(RuntimeError, field):
                        traces.loop_stopped_items(settings)

    def test_launch_takes_a_prompt_pool_or_a_trace_directory(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from training.drafter import traces

        base = ["launch", "--model", "ouro-1.4b-thinking", "--out", "/unused", "--gpus", "0"]
        for extra in ([], ["--prompts", "/a", "--regenerate", "/b"]):
            error = StringIO()
            with self.assertRaises(SystemExit), redirect_stderr(error):
                traces.main([*base, *extra])
            self.assertIn("--prompts or --regenerate", error.getvalue())


class LoopStopTests(unittest.TestCase):
    def test_no_loop_in_varied_text(self):
        rng = random.Random(0)
        ids = [rng.randrange(50000) for _ in range(9000)]
        self.assertIsNone(loop_onset(ids))
        self.assertIsNone(online(ids, rng))

    def test_paragraph_loop_is_cut_near_its_start(self):
        rng = random.Random(1)
        paragraph = [rng.randrange(50000) for _ in range(250)]
        ids = [rng.randrange(50000) for _ in range(3000)] + paragraph * 16
        onset = loop_onset(ids)
        self.assertIsNotNone(onset)
        self.assertEqual(onset % LOOP_STRIDE, 0)
        self.assertGreaterEqual(onset, 3000 - 512)
        self.assertLessEqual(onset, 3000 + LOOP_STRIDE)
        self.assertEqual(online(ids, rng), onset)


class PolicyTests(unittest.TestCase):
    def checkpoint(self, root, name, **keys):
        path = Path(root) / name
        path.mkdir()
        (path / "config.json").write_text(json.dumps({"model_type": "ouro", **keys}))
        (path / "model.safetensors").write_bytes(b"")
        return path

    def test_checkpoint_keys_are_used_without_overrides(self):
        with tempfile.TemporaryDirectory() as root:
            shared = self.checkpoint(root, "w64", loopedtf_kv_policy="shared_last", loopedtf_kv_window=64)
            original = self.checkpoint(root, "original")
            policy = {"loopedtf_kv_policy": "shared_last", "loopedtf_kv_window": 64}
            self.assertEqual(target_policy(shared, "w64"), (policy, None))
            self.assertEqual(target_policy(original, "original"), ({"loopedtf_kv_policy": "full"}, None))
            with self.assertRaisesRegex(ValueError, "fix_config"):
                target_policy(original, "w64")
            with self.assertRaisesRegex(ValueError, "needs"):
                target_policy(shared, "original")
            with self.assertRaisesRegex(ValueError, "needs"):
                target_policy(shared, "w64", window=32)

    def test_forced_policy_overrides_only_a_checkpoint_without_keys(self):
        with tempfile.TemporaryDirectory() as root:
            shared = self.checkpoint(root, "w64", loopedtf_kv_policy="shared_last", loopedtf_kv_window=64)
            old = self.checkpoint(root, "old-export", loopedtf_kd_policy={"train_window": 64})
            policy = {"loopedtf_kv_policy": "shared_last", "loopedtf_kv_window": 64}
            self.assertEqual(target_policy(old, "w64", "shared_last"), (policy, policy))
            self.assertEqual(target_policy(shared, "w64", "shared_last"), (policy, None))
            with self.assertRaisesRegex(ValueError, "contradicts"):
                target_policy(shared, "w64", "full")
            w32 = self.checkpoint(root, "w32", loopedtf_kv_policy="shared_last", loopedtf_kv_window=32)
            with self.assertRaisesRegex(ValueError, "refusing"):
                target_policy(w32, "w64", "shared_last")

    def test_full_budget_admission_counts_every_cache_group(self):
        layout = [{"kind": "FullAttentionSpec", "block_size": 16, "window": None, "layers": 6},
                  {"kind": "SlidingWindowSpec", "block_size": 16, "window": 64, "layers": 18}]
        request = {"prompt_tokens": 100, "max_new_tokens": 900}
        self.assertEqual(reserved_blocks(request, layout, 16), 63 + max(7, 4 + 2))
        with self.assertRaises(ValueError):
            reserved_blocks(request, [{"kind": "MambaSpec", "block_size": 16, "window": None, "layers": 1}], 16)


if __name__ == "__main__":
    unittest.main()
