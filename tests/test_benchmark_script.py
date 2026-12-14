"""scripts/benchmark.py on CPU: pure helpers, registry names, and resuming --out with fake vLLM engines."""

import hashlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("benchmark_script", ROOT / "scripts" / "benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)
MODELS = json.loads((ROOT / "configs" / "models.json").read_text())["models"]


def default_drafter(entry, target):
    """The drafter a registry target runs without --drafter-type: DFlash-2 where the target has one, else DFlash."""
    return (entry.get("dflash2_drafters") or {}).get(target) or entry["drafters"][target]


class Helpers(unittest.TestCase):
    def test_request_seed_is_the_paper_rule(self):
        # sha256("0:gsm8k/main/test/row:0:0")[:4], little endian.
        self.assertEqual(benchmark.request_seed(0, "gsm8k/main/test/row:0"), 1523373996)
        self.assertNotEqual(benchmark.request_seed(0, "a"), benchmark.request_seed(1, "a"))

    def test_repetition_needs_a_capped_response(self):
        loop = [1, 2, 3, 4] * 1000
        self.assertTrue(benchmark.repetitive(loop, capped=True))
        self.assertFalse(benchmark.repetitive(loop, capped=False))
        self.assertFalse(benchmark.repetitive(list(range(4000)), capped=True))

    def test_capped_means_budget_without_eos(self):
        self.assertTrue(benchmark.capped({"output_ids": [1] * 8, "max_new": 8, "stopped_by_eos": False}))
        self.assertFalse(benchmark.capped({"output_ids": [1] * 8, "max_new": 8, "stopped_by_eos": True}))
        self.assertFalse(benchmark.capped({"output_ids": [1] * 5, "max_new": 8, "stopped_by_eos": False}))

    def test_summary_pools_tokens_over_decode_time(self):
        rows = [{"id": "a", "benchmark": "x", "output_ids": [0] * 11, "decode_seconds": 1.0, "max_new": 99,
                 "stopped_by_eos": True},
                {"id": "b", "benchmark": "x", "output_ids": [0] * 31, "decode_seconds": 3.0, "max_new": 99,
                 "stopped_by_eos": True}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"torn')
            self.assertEqual(len(benchmark.read_jsonl(path)), 2)
            out = io.StringIO()
            with redirect_stdout(out):
                benchmark.summarize([path])
        line = [l for l in out.getvalue().splitlines() if " all " in l][0]
        self.assertIn("10.0", line)  # (10 + 30) tokens / (1 + 3) s

    def test_summary_reports_aime24_and_aime25_together(self):
        rows = [{"id": "a", "benchmark": "aime24", "output_ids": [0] * 11, "decode_seconds": 1.0, "max_new": 99,
                 "stopped_by_eos": True},
                {"id": "b", "benchmark": "aime25", "output_ids": [0] * 31, "decode_seconds": 1.0, "max_new": 99,
                 "stopped_by_eos": True}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            out = io.StringIO()
            with redirect_stdout(out):
                benchmark.summarize([path])
        lines = out.getvalue().splitlines()
        self.assertFalse(any(" aime24 " in l or " aime25 " in l for l in lines))
        line = [l for l in lines if " aime24/25 " in l][0]
        self.assertIn("    2 ", line)
        self.assertIn("20.0", line)  # (10 + 30) tokens / (1 + 1) s

    def test_prepare_append_drops_a_torn_tail_and_ends_the_last_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            for before, after in (('{"a": 1}\n{"a": 2}', '{"a": 1}\n{"a": 2}\n'),
                                  ('{"a": 1}\n{"a": 2', '{"a": 1}\n'),
                                  ('{"a', ''),
                                  ('{"a": 1}\n', '{"a": 1}\n')):
                path.write_text(before)
                benchmark.prepare_append(path)
                self.assertEqual(path.read_text(), after)

    def test_a_malformed_line_before_the_last_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text('{"a": 1}\n{"a": \n{"a": 3}\n')
            with self.assertRaisesRegex(ValueError, "line 2 is not a valid JSON record"):
                benchmark.read_jsonl(path)
            with self.assertRaisesRegex(ValueError, "line 2"):
                benchmark.prepare_append(path)
            self.assertEqual(path.read_text(), '{"a": 1}\n{"a": \n{"a": 3}\n')


class FakeEngines:
    """vllm modules for scripts/benchmark.py: TwoDSD journals each result with its metadata, as the worker
    extension does, and LLM returns the whole budget; generated records each engine call (ids for TwoDSD,
    the number of prompts for LLM) and eos the EOS ids each TwoDSD call was given (None: the engine's)."""

    def __init__(self, model_type="ouro"):
        self.generated, self.constructed, self.model_types, self.eos, self.engine_kwargs = [], [], [], [], []
        self.runtime = {}  # the defaults of twodsd.inkling2_runtime; empty: only what the command line asks
        self.expert_backend = "eager"  # twodsd.inkling2_expert_backend of that runtime
        self.best, self.schedules = {}, []  # twodsd.best_schedule; the stage and depths each engine was given
        self.proposal_top_p = []
        self.speculative = []  # the speculative_config of each LLM (None: plain decoding)
        engines = self

        class TwoDSD:
            def __init__(self, model, drafter, **options):
                engines.constructed.append({"model": model, "drafter": drafter, "revision": options["revision"],
                                            "kv_policy": options["kv_policy"]})
                engines.schedules.append({name: options.get(name) for name in ("stage", "d1", "d2")})
                engines.engine_kwargs.append({name: options[name]
                                              for name in ("plain", "experts", "loops", "runner",
                                                           "tensor_cores", "drafter_cuda_graph")
                                              if name in options})

            def generate(self, prompts, *, max_new_tokens, metadata, journal_path, **options):
                engines.generated.append([m["id"] for m in metadata])
                engines.eos.append(options.get("eos_token_ids"))
                engines.proposal_top_p.append(options.get("proposal_top_p", "engine default"))
                with open(journal_path, "a") as journal:
                    for budget, extra in zip(max_new_tokens, metadata):
                        result = {"output_ids": [5] * budget, "prefill_seconds": 0.1, "decode_seconds": 1.0,
                                  "max_new": budget, "stopped_by_eos": False, "stats": {"calls": 1}}
                        result.update(extra)
                        journal.write(json.dumps(result) + "\n")

        class LLM:
            def __init__(self, **options):
                engines.constructed.append({"model": options["model"], "revision": options["revision"],
                                            "kv_policy": options["kv_policy"]})
                engines.speculative.append(options.get("speculative_config"))
                self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace()))

            def get_tokenizer(self):
                return SimpleNamespace(eos_token_id=2)

            def generate(self, prompts, params, use_tqdm):
                engines.generated.append(len(prompts))
                metrics = SimpleNamespace(scheduled_ts=0.0, first_token_ts=0.1, last_token_ts=1.1)
                return [SimpleNamespace(metrics=metrics, outputs=[SimpleNamespace(token_ids=[5] * params.max_tokens)])]

        twodsd = types.ModuleType("vllm.v1.spec_decode.twodsd")
        twodsd.TwoDSD = TwoDSD
        # Use the actual dependency-free arithmetic resolver with the fake GPU engines.
        api_spec = importlib.util.spec_from_file_location(
            "test_twodsd_api", ROOT / "vllm-fork/vllm/v1/spec_decode/twodsd.py")
        api = importlib.util.module_from_spec(api_spec)
        api_spec.loader.exec_module(api)
        twodsd._config = api._config
        twodsd.preset = api.preset

        def fake_model_type(model, revision=None):
            engines.model_types.append(model)
            return model_type

        twodsd.model_type = fake_model_type
        twodsd.engine_options = lambda model, revision, kv_policy: {"kv_policy": kv_policy}
        twodsd.inkling2_runtime = lambda chosen: dict(self.runtime, **chosen)
        twodsd.inkling2_expert_backend = lambda runtime: self.expert_backend
        twodsd.best_schedule = lambda model, revision=None, loops=None: dict(self.best)
        vllm = types.ModuleType("vllm")
        vllm.LLM, vllm.SamplingParams = LLM, lambda **params: SimpleNamespace(**params)
        self.modules = {"vllm": vllm, "vllm.v1.spec_decode.twodsd": twodsd}


class BenchmarkRun(unittest.TestCase):
    """A prompts file of four questions, and scripts/benchmark.py runs on fake vLLM engines."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.prompts = self.root / "core.prompts.jsonl"
        self.prompts.write_text("".join(json.dumps({"id": f"q{i}", "benchmark": "x", "prompt_ids": [i, 1, 2],
                                                    "max_total_tokens": 8}) + "\n" for i in range(4)))
        self.out = self.root / "runs" / "core.jsonl"
        self.engines = FakeEngines()

    def run_benchmark(self, *extra, method="2dsd", out=None, model="m", drafter="d"):
        argv = ["--method", method, "--model", model, "--prompts", str(self.prompts), "--out", str(out or self.out),
                "--warmup", "0", *(["--drafter", drafter] if method in ("2dsd", "dflash") and drafter else []),
                *extra]
        self.stderr = io.StringIO()
        with (patch.dict(sys.modules, self.engines.modules), patch.dict(os.environ),
              patch.object(benchmark, "eos_ids", return_value=[2]),
              redirect_stdout(io.StringIO()), redirect_stderr(self.stderr)):
            benchmark.main(argv)

    def lines(self, path=None):
        return [json.loads(line) for line in (path or self.out).read_text().splitlines()]


class Resume(BenchmarkRun):
    def test_invalid_pending_prompt_preserves_the_journal(self):
        rows = benchmark.read_jsonl(self.prompts)
        rows[-1]["max_total_tokens"] = len(rows[-1]["prompt_ids"])
        self.prompts.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.out.parent.mkdir()
        self.out.write_bytes(b'{"interrupted"')
        with self.assertRaises(SystemExit):
            self.run_benchmark()
        self.assertIn("q3", self.stderr.getvalue())
        self.assertEqual(self.out.read_bytes(), b'{"interrupted"')

    def test_resume_after_a_torn_tail_reads_every_record(self):
        self.run_benchmark("--limit", "2")
        with self.out.open("a") as handle:
            handle.write('{"output_ids": [5, 5')
        self.run_benchmark()
        rows = self.lines()  # every line is a whole record
        self.assertEqual(sorted(r["id"] for r in rows), ["q0", "q1", "q2", "q3"])
        self.assertEqual(len(benchmark.read_jsonl(self.out)), 4)
        self.assertEqual([len(ids) for ids in self.engines.generated], [2, 2])

    def test_resume_after_a_record_without_newline(self):
        self.run_benchmark("--limit", "1")
        self.out.write_text(self.out.read_text().rstrip("\n"))
        self.run_benchmark("--limit", "3")
        self.assertEqual(len(self.lines()), 3)

    def test_a_malformed_middle_line_stops_the_resume(self):
        self.run_benchmark("--limit", "2")
        first, second = self.out.read_text().splitlines()
        self.out.write_text(first[:-1] + "\n" + second + "\n")
        with self.assertRaisesRegex(ValueError, "line 1 is not a valid JSON record"):
            self.run_benchmark()
        self.assertEqual(len(self.engines.generated), 1)

    def test_another_run_identity_is_rejected(self):
        self.run_benchmark("--limit", "2")
        before = self.out.read_bytes()
        for extra, method, field in ((("--temperature", "0.6"), "2dsd", "temperature"),
                                     (("--block-size", "8"), "2dsd", "block_size"),
                                     (("--model", "other"), "2dsd", "model"),
                                     ((), "ar", "method")):
            with self.subTest(field=field), self.assertRaises(SystemExit):
                self.run_benchmark(*extra, method=method)
            self.assertIn(field, self.stderr.getvalue())
            self.assertIn("choose a new --out", self.stderr.getvalue())
        with self.prompts.open("a") as handle:  # another prompts file
            handle.write(json.dumps({"id": "q4", "benchmark": "x", "prompt_ids": [4, 1, 2],
                                     "max_total_tokens": 8}) + "\n")
        with self.assertRaises(SystemExit):
            self.run_benchmark()
        self.assertIn("prompts_sha256", self.stderr.getvalue())
        self.assertEqual(self.out.read_bytes(), before)
        self.assertEqual(len(self.engines.generated), 1)

    def test_rows_without_a_run_identity_are_rejected(self):
        self.out.parent.mkdir()
        self.out.write_text(json.dumps({"id": "q0", "benchmark": "x", "output_ids": [5], "decode_seconds": 1.0,
                                        "max_new": 5, "stopped_by_eos": True}) + "\n")
        with self.assertRaises(SystemExit):
            self.run_benchmark()
        self.assertIn("rows without a run identity", self.stderr.getvalue())

    def test_the_same_run_with_a_larger_limit_resumes(self):
        self.run_benchmark("--limit", "2")
        self.run_benchmark("--limit", "4", "--warmup", "3", "--gpu-memory-utilization", "0.7")
        first, second = self.engines.generated
        self.assertEqual(sorted(first + second), ["q0", "q1", "q2", "q3"])
        self.assertEqual(len(second), 2)
        self.assertEqual(len(self.lines()), 4)
        self.run_benchmark()  # nothing pending
        self.assertEqual(len(self.engines.generated), 2)

    def test_another_spelling_of_the_same_local_checkpoint_resumes(self):
        checkpoint = self.root / "ckpt"
        checkpoint.mkdir()
        self.run_benchmark("--limit", "2", model=f"{checkpoint}/")
        self.run_benchmark(model=str(self.root / "ckpt" / ".." / "ckpt"))
        self.assertEqual(len(self.lines()), 4)
        self.assertEqual({row["run_identity"]["model"] for row in self.lines()}, {str(checkpoint.resolve())})

    def test_ar_and_2dsd_rows_carry_the_run_identity(self):
        sha = hashlib.sha256(self.prompts.read_bytes()).hexdigest()
        for method, drafter in (("2dsd", "d"), ("ar", None)):
            out = self.root / f"{method}.jsonl"
            self.run_benchmark("--temperature", "0.6", "--top-p", "0.95", "--seed", "3", method=method, out=out)
            expected = {"model": "m", "revision": None, "drafter": drafter, "method": method, "temperature": 0.6,
                        "top_p": 0.95, "seed": 3, "stage": None, "block_size": None, "d1": None, "d2": None,
                        "kv_policy": None, "prompts_sha256": sha}
            rows = self.lines(out)
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(row["run_identity"], expected)
                self.assertEqual((row["method"], row["temperature"], row["top_p"]), (method, 0.6, 0.95))
                self.assertEqual(row["prompt_tokens"], 3)


class RegistryNames(BenchmarkRun):
    """--model as a registry name of configs/models.json, with --target and explicit overrides."""

    def identity(self, out=None):
        rows = self.lines(out)
        identity = rows[0]["run_identity"]
        self.assertTrue(all(row["run_identity"] == identity for row in rows))
        return {key: identity[key] for key in ("model", "revision", "drafter", "kv_policy")}

    def expect(self, model, target, method="2dsd"):
        """The resolved model, revision, drafter and kv_policy of a registry name: the base model at its
        pinned revision, or the shared-KV target, a plain repo id (revision None)."""
        entry = MODELS[model]
        repo, revision = ((entry["repo_id"], entry["revision"]) if target == "original" or entry["w64"] is None
                          else (entry["w64"], None))
        drafter = default_drafter(entry, target) if method == "2dsd" else None
        kv_policy = {"w64": "w64", "original": "native"}[target] if entry["family"] == "dory" else None
        return {"model": repo, "revision": revision, "drafter": drafter, "kv_policy": kv_policy}

    def test_ouro_targets_resolve_to_their_pins(self):
        for target, extra in (("w64", ()), ("w64", ("--target", "w64")), ("original", ("--target", "original"))):
            for method in ("2dsd", "ar"):
                with self.subTest(target=target, extra=extra, method=method):
                    out = self.root / f"{method}-{target}-{len(extra)}.jsonl"
                    self.run_benchmark(*extra, method=method, model="ouro-1.4b-thinking", drafter=None, out=out)
                    expected = self.expect("ouro-1.4b-thinking", target, method)
                    self.assertEqual(self.identity(out), expected)
                    built = dict(expected)
                    if method == "ar":
                        del built["drafter"]
                    self.assertEqual(self.engines.constructed[-1], built)
        self.assertEqual(self.engines.model_types, [])  # the registry gives the family
        self.assertEqual(self.expect("ouro-1.4b-thinking", "w64")["model"], "minseo25/2dsd-ouro-1.4b-thinking-shared-kv")
        self.assertEqual(self.expect("ouro-1.4b-thinking", "original")["model"], "ByteDance/Ouro-1.4B-Thinking")

    def test_dory_runs_its_pinned_checkpoint_with_the_target_kv_policy(self):
        entry = MODELS["dory1.0-4b"]
        for target, kv_policy in (("w64", "w64"), ("original", "native")):
            for method in ("2dsd", "ar"):
                with self.subTest(target=target, method=method):
                    out = self.root / f"dory-{method}-{target}.jsonl"
                    self.run_benchmark("--target", target, method=method, model="dory1.0-4b", drafter=None, out=out)
                    drafter = entry["dflash2_drafters"]["w64"] if method == "2dsd" else None
                    self.assertEqual(self.identity(out), {"model": entry["repo_id"], "revision": entry["revision"],
                                                          "drafter": drafter, "kv_policy": kv_policy})
                    self.assertEqual(self.engines.constructed[-1]["kv_policy"], kv_policy)
                    self.assertEqual(self.lines(out)[0]["kv_policy"], kv_policy)
        for kind in ("drafters", "dflash2_drafters"):  # one drafter, both targets
            self.assertEqual(entry[kind]["w64"], entry[kind]["original"])
        self.assertEqual(self.engines.model_types, [])

    def test_block_size_one_runs_no_drafter(self):
        self.run_benchmark("--block-size", "1", model="nanbeige4.2-3b", drafter=None)
        self.assertEqual(self.identity(), dict(self.expect("nanbeige4.2-3b", "w64"), drafter=None))
        self.assertIsNone(self.engines.constructed[-1]["drafter"])
        # A drafter that does not run is not part of the run: the same run resumes with or without it.
        self.prompts.write_text(self.prompts.read_text() + json.dumps(
            {"id": "q4", "benchmark": "x", "prompt_ids": [4, 1, 2], "max_total_tokens": 8}) + "\n")
        for extra, method, out in ((("--block-size", "1"), "2dsd", "block1.jsonl"), ((), "ar", "ar.jsonl")):
            with self.subTest(method=method):
                out = self.root / out
                self.run_benchmark(*extra, "--limit", "2", method=method, model="nanbeige4.2-3b", drafter=None,
                                   out=out)
                self.run_benchmark(*extra, "--drafter", "me/drafter@1", method=method, model="nanbeige4.2-3b",
                                   drafter=None, out=out)
                self.assertEqual(len(self.lines(out)), 5)
                self.assertIsNone(self.identity(out)["drafter"])
        self.assertIsNone(self.engines.constructed[-1].get("drafter"))

    def test_explicit_flags_override_the_registry(self):
        expected = self.expect("ouro-2.6b-thinking", "w64")
        for extra, changed in ((("--revision", "abc"), {"revision": "abc"}),
                               (("--drafter", "me/drafter@1"), {"drafter": "me/drafter@1"}),
                               (("--target", "original", "--revision", "abc"),
                                dict(self.expect("ouro-2.6b-thinking", "original"), revision="abc"))):
            with self.subTest(extra=extra):
                out = self.root / f"override-{len(self.engines.constructed)}.jsonl"
                self.run_benchmark(*extra, model="ouro-2.6b-thinking", drafter=None, out=out)
                self.assertEqual(self.identity(out), dict(expected, **changed))
        out = self.root / "dory-override.jsonl"
        self.run_benchmark("--kv-policy", "native", model="dory1.0-4b", drafter=None, out=out)
        self.assertEqual(self.identity(out), dict(self.expect("dory1.0-4b", "original")))

    def test_a_kv_policy_for_a_model_other_than_dory_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.run_benchmark("--kv-policy", "w64", model="ouro-1.4b-thinking", drafter=None)
        self.assertIn("applies to Dory only", self.stderr.getvalue())
        self.assertEqual(self.engines.constructed, [])

    def test_a_target_for_a_model_outside_the_registry_is_rejected(self):
        for model in ("m", "ByteDance/Ouro-1.4B-Thinking"):
            with self.subTest(model=model), self.assertRaises(SystemExit):
                self.run_benchmark("--target", "w64", model=model)
            self.assertIn("--target applies to registry names", self.stderr.getvalue())
        self.assertEqual(self.engines.constructed, [])
        self.assertFalse(self.out.exists())

    def test_a_model_outside_the_registry_runs_as_given(self):
        self.run_benchmark("--revision", "r1", model="org/looped")
        self.assertEqual(self.identity(), {"model": "org/looped", "revision": "r1", "drafter": "d", "kv_policy": None})
        self.assertEqual(self.engines.constructed[-1], self.identity())
        self.assertEqual(self.engines.model_types, ["org/looped"])
        with self.assertRaises(SystemExit):  # no drafter outside the registry
            self.run_benchmark(model="org/looped", drafter=None, out=self.root / "no-drafter.jsonl")
        self.assertIn("2DSD needs --drafter", self.stderr.getvalue())

    def test_a_dory_checkpoint_outside_the_registry_needs_a_kv_policy(self):
        self.engines = FakeEngines(model_type="dory")
        with self.assertRaises(SystemExit):
            self.run_benchmark(model="local/dory")
        self.assertIn("--kv-policy is required for Dory", self.stderr.getvalue())
        self.run_benchmark("--kv-policy", "native", method="ar", model="local/dory")
        self.assertEqual(self.identity()["kv_policy"], "native")

    def test_a_run_given_by_explicit_pins_resumes_by_name(self):
        for name, target, model_type in (("ouro-2.6b-thinking", "w64", "ouro"),
                                         ("ouro-2.6b-thinking", "original", "ouro"),
                                         ("dory1.0-4b", "w64", "dory"), ("dory1.0-4b", "original", "dory")):
            for method in ("2dsd", "ar"):
                with self.subTest(name=name, target=target, method=method):
                    self.engines = FakeEngines(model_type=model_type)
                    expected = self.expect(name, target, method)
                    explicit = ["--revision", expected["revision"]] if expected["revision"] else []
                    if expected["kv_policy"]:
                        explicit += ["--kv-policy", expected["kv_policy"]]
                    out = self.root / f"explicit-{name}-{target}-{method}.jsonl"
                    self.run_benchmark("--limit", "2", *explicit, method=method, model=expected["model"],
                                       drafter=expected["drafter"], out=out)
                    self.assertEqual(self.engines.model_types, [expected["model"]])  # family from config.json
                    self.run_benchmark("--target", target, method=method, model=name, drafter=None, out=out)
                    self.assertEqual([len(ids) if method == "2dsd" else ids for ids in self.engines.generated],
                                     [2, 2] if method == "2dsd" else [1, 1, 1, 1])
                    self.assertEqual(len(self.lines(out)), 4)
                    self.assertEqual(self.identity(out), expected)

    def test_a_run_given_by_name_resumes_with_the_explicit_pins(self):
        expected = self.expect("ouro-1.4b-thinking", "w64")
        self.run_benchmark("--limit", "2", model="ouro-1.4b-thinking", drafter=None)
        self.assertIsNone(expected["revision"])
        self.run_benchmark("--limit", "3", model=expected["model"], drafter=expected["drafter"])
        self.run_benchmark("--target", "w64", model="ouro-1.4b-thinking", drafter=None)
        self.assertEqual([len(ids) for ids in self.engines.generated], [2, 1, 1])
        self.assertEqual(self.identity(), expected)
        with self.assertRaises(SystemExit):  # the original target is another run
            self.run_benchmark("--target", "original", model="ouro-1.4b-thinking", drafter=None)
        self.assertIn("different drafter, model, revision", self.stderr.getvalue())


class DFlashBaseline(BenchmarkRun):
    """--method dflash: vLLM's engine of --method ar with the drafter attached (the DFlash-2 baseline)."""

    def test_rows_carry_the_method_drafter_and_block(self):
        sha = hashlib.sha256(self.prompts.read_bytes()).hexdigest()
        self.run_benchmark("--temperature", "0.6", "--top-p", "0.95", method="dflash")
        expected = {"model": "m", "revision": None, "drafter": "d", "method": "dflash", "temperature": 0.6,
                    "top_p": 0.95, "seed": 0, "stage": None, "block_size": 16, "d1": None, "d2": None,
                    "kv_policy": None, "prompts_sha256": sha}
        rows = self.lines()
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["run_identity"] == expected and row["method"] == "dflash" for row in rows))
        self.assertEqual(self.engines.speculative, [{"method": "dflash", "model": "d", "num_speculative_tokens": 15,
                                                     "max_model_len": 8, "draft_sample_method": "greedy"}])
        self.assertEqual(self.engines.generated, [1, 1, 1, 1])  # one request at a time, as --method ar
        # Another block or another drafter is another run.
        for extra, drafter in ((("--block-size", "8"), "d"), ((), "other")):
            with self.subTest(extra=extra, drafter=drafter), self.assertRaises(SystemExit):
                self.run_benchmark(*extra, method="dflash", drafter=drafter)
            self.assertIn("holds results of another run", self.stderr.getvalue())
        self.run_benchmark("--block-size", "8", method="dflash", out=self.root / "k8.jsonl")
        self.assertEqual(self.engines.speculative[-1]["num_speculative_tokens"], 7)
        self.assertEqual(self.lines(self.root / "k8.jsonl")[0]["run_identity"]["block_size"], 8)
        self.run_benchmark(method="ar", out=self.root / "ar.jsonl")
        self.assertIsNone(self.engines.speculative[-1])  # plain decoding has no drafter

    def test_registry_names_run_the_drafter_of_the_target(self):
        """DFlash-2 by default and DFlash with --drafter-type dflash; Nanbeige's base model has DFlash only. Dory
        runs its one drafter on both targets with the target's KV policy."""
        ouro, nanbeige, dory = (MODELS[name] for name in ("ouro-1.4b-thinking", "nanbeige4.2-3b", "dory1.0-4b"))
        cases = (("ouro-1.4b-thinking", ("--target", "original"), ouro["dflash2_drafters"]["original"], None),
                 ("ouro-1.4b-thinking", ("--target", "original", "--drafter-type", "dflash"),
                  ouro["drafters"]["original"], None),
                 ("ouro-1.4b-thinking", (), ouro["dflash2_drafters"]["w64"], None),
                 ("nanbeige4.2-3b", ("--target", "original"), nanbeige["drafters"]["original"], None),
                 ("nanbeige4.2-3b", (), nanbeige["dflash2_drafters"]["w64"], None),
                 ("dory1.0-4b", ("--target", "original"), dory["dflash2_drafters"]["original"], "native"),
                 ("dory1.0-4b", ("--target", "w64"), dory["dflash2_drafters"]["w64"], "w64"))
        for model, extra, drafter, kv_policy in cases:
            with self.subTest(model=model, extra=extra):
                out = self.root / f"{model}-{len(self.engines.speculative)}.jsonl"
                self.run_benchmark(*extra, "--limit", "1", method="dflash", model=model, drafter=None, out=out)
                identity = self.lines(out)[0]["run_identity"]
                self.assertEqual((identity["drafter"], identity["kv_policy"], identity["method"]),
                                 (drafter, kv_policy, "dflash"))
                self.assertEqual(self.engines.speculative[-1]["model"], drafter)
                self.assertEqual(self.engines.constructed[-1]["kv_policy"], kv_policy)

    def test_unsupported_runs_fail_before_engine_startup(self):
        cases = ((("--drafter-type", "dspark"), "ouro-1.4b-thinking", None, "DFlash and DFlash-2 drafters only"),
                 (("--block-size", "1"), "m", "d", "blocks of at least 2"),
                 (("--stage", "stage1"), "m", "d", "--stage applies to --method 2dsd"),
                 (("--d1", "2"), "m", "d", "--d1 applies to --method 2dsd"),
                 ((), "m", None, "--method dflash needs --drafter"),
                 ((), "inkling-2-mini-varloop", None, "no Inkling2 model"),
                 ((), "inkling-2-mini", "d", "no Inkling2 model"))
        for extra, model, drafter, message in cases:
            with self.subTest(extra=extra, model=model), self.assertRaises(SystemExit):
                self.run_benchmark(*extra, method="dflash", model=model, drafter=drafter)
            self.assertIn(message, self.stderr.getvalue())
        self.engines = FakeEngines(model_type="inkling2_loop")  # an Inkling2 checkpoint outside the registry
        with self.assertRaises(SystemExit):
            self.run_benchmark(method="dflash", model="org/varloop")
        self.assertIn("no Inkling2 model", self.stderr.getvalue())
        self.assertEqual(self.engines.constructed, [])
        self.assertFalse(self.out.exists())


class Inkling2(BenchmarkRun):
    def test_nucleus_policy_follows_the_checkpoint_and_effective_cutoffs(self):
        self.engines = FakeEngines(model_type="inkling2_loop")
        fixed = self.root / "local-varloop-name"
        variable = self.root / "other-checkpoint"
        for folder, is_varloop in ((fixed, False), (variable, True)):
            folder.mkdir()
            (folder / "config.json").write_text(json.dumps({
                "model_type": "inkling2_loop",
                "text_config": {"loop_config": {"is_varloop": is_varloop, "num_passes": 3}},
            }))
        mini = MODELS["inkling-2-mini"]
        var = MODELS["inkling-2-mini-varloop"]
        pins = {(mini["repo_id"], mini["revision"]): fixed, (var["repo_id"], var["revision"]): variable,
                (mini["repo_id"], "another-revision"): variable, ("other/repo", "fixed"): fixed}

        def download(repo, filename, revision=None):
            self.assertEqual(filename, "config.json")
            return str(pins[(repo, revision)] / filename)

        self.engines.modules["huggingface_hub"] = SimpleNamespace(hf_hub_download=download)
        field = "inkling_nucleus_policy"
        old = "canonical_final_loop_bounded_proposals_v1"
        new = "row_local_top256_full_fallback_v1"
        incompatible = {None: (), old: (None,), new: (None, old)}
        proposal = ("--proposal-top-p", ".9")
        for i, (model, method, temp, p, extra, expected) in enumerate((
            ("inkling-2-mini", "2dsd", .6, .95, (), old),
            ("inkling-2-mini", "ar", .6, .95, (), old),
            ("inkling-2-mini-varloop", "ar", .6, .95, (), new),
            ("inkling-2-mini-varloop", "2dsd", .6, .95, (), new),
            ("inkling-2-mini-varloop", "2dsd", .6, 1., proposal, new),
            ("inkling-2-mini-varloop", "2dsd", .6, 1., ("--stage", "stage1", "--d1", "3", *proposal), None),
            ("inkling-2-mini-varloop", "2dsd", .6, 1., ("--loops", "4", "--stage", "stage1", "--d1", "3", *proposal), new),
            ("inkling-2-mini-varloop", "2dsd", 0., .95, (), None),
            ("inkling-2-mini-varloop", "2dsd", .6, 1., (), None),
            ("inkling-2-mini-varloop", "2dsd", .6, 1., ("--proposal-top-p", "1"), None),
            ("inkling-2-mini-varloop", "ar", .6, 1., (), None),
            ("inkling-2-mini", "2dsd", .6, 1., proposal, None),
            ("inkling-2-mini", "ar", .6, .95, ("--revision", "another-revision"), new),
            (str(variable), "ar", .6, .95, (), new),
            (str(fixed), "ar", .6, .95, (), old),
            ("other/repo", "ar", .6, .95, ("--revision", "fixed"), old),
            ("ouro-1.4b-thinking", "2dsd", .6, .95, (), None),
            ("ouro-1.4b-thinking", "ar", .6, .95, (), None),
        )):
            out = self.root / f"run-{i}.jsonl"
            flags = ("--temperature", str(temp), "--top-p", str(p), *extra)
            opts = dict(model=model, method=method, out=out)
            with self.subTest(model=model, method=method, temperature=temp, top_p=p, extra=extra):
                self.run_benchmark(*flags, "--limit", "1", **opts)
                first = self.lines(out)[0]
                identity = first["run_identity"]
                self.assertEqual(field in identity, expected is not None)
                self.assertEqual(identity.get(field), expected)
                before = out.read_bytes()
                for prior in incompatible[expected]:
                    if prior is None:
                        identity.pop(field)
                    else:
                        identity[field] = prior
                    out.write_text(json.dumps(first) + "\n")
                    journal = out.read_bytes()
                    with self.assertRaises(SystemExit):
                        self.run_benchmark(*flags, "--limit", "2", **opts)
                    self.assertIn(field, self.stderr.getvalue())
                    self.assertEqual(out.read_bytes(), journal)
                out.write_bytes(before)
                self.run_benchmark(*flags, "--limit", "2", **opts)
                self.assertEqual(len(self.lines(out)), 2)

    """inkling-2-mini and checkpoints of model_type inkling2_loop: the pinned checkpoint, fixed EOS ids,
    per-loop KV unless sharing is asked for, no registry drafter, and its own runner for --method ar."""

    PIN = {"model": MODELS["inkling-2-mini"]["repo_id"], "revision": MODELS["inkling-2-mini"]["revision"],
           "drafter": None, "kv_policy": "native"}

    def identity(self, out):
        identity = self.lines(out)[0]["run_identity"]
        return {key: identity[key] for key in ("model", "revision", "drafter", "kv_policy")}

    def test_the_name_runs_its_pinned_original_target_with_fixed_eos_ids(self):
        """The default target is the only one it has, and the run passes EOS [200006] to the engine."""
        for extra in ((), ("--target", "original")):
            with self.subTest(extra=extra):
                out = self.root / f"inkling-{len(extra)}.jsonl"
                self.run_benchmark("--block-size", "1", *extra, model="inkling-2-mini", drafter=None, out=out)
                self.assertEqual(self.identity(out), self.PIN)
                self.assertEqual(self.engines.constructed[-1], self.PIN)
                self.assertEqual(self.engines.eos[-1], [200006])
                self.assertIn("kv_policy native", self.stderr.getvalue())
        self.assertEqual(self.engines.model_types, [])  # the registry gives the family
        self.assertEqual(self.PIN["revision"], "1fb4134b9a74f9681054f4ef82e4bf1f458a2337")

    def test_the_other_families_leave_eos_to_the_engine(self):
        """Guards their EOS rule (the union read from the checkpoint): the script passes no list."""
        for index, model in enumerate(("ouro-1.4b-thinking", "nanbeige4.2-3b", "dory1.0-4b", "m")):
            self.run_benchmark(model=model, drafter="d" if model == "m" else None, out=self.root / f"{index}.jsonl")
        self.assertEqual(self.engines.eos, [None] * 4)

    def test_fixed_mini_drafts_with_an_explicit_export_only(self):
        """The registry has no drafter for the fixed checkpoint: a drafting run fails with that reason,
        native AR records none and an explicit --drafter runs."""
        with self.assertRaises(SystemExit):
            self.run_benchmark(model="inkling-2-mini", drafter=None, out=self.root / "fixed-mini.jsonl")
        self.assertIn("inkling-2-mini has no published drafter", self.stderr.getvalue())
        self.assertEqual(self.engines.constructed, [])
        ar = self.root / "fixed-mini-native-ar.jsonl"
        self.run_benchmark(method="ar", model="inkling-2-mini", drafter=None, out=ar)
        self.assertIsNone(self.lines(ar)[0]["run_identity"]["drafter"])
        self.run_benchmark(model="inkling-2-mini", drafter="me/export", out=self.root / "explicit.jsonl")
        self.assertEqual(self.engines.constructed[-1]["drafter"], "me/export")

    def test_inkling2_has_no_kv_sharing(self):
        """By registry name and for a checkpoint outside the registry: the per-loop policy reaches the engine
        and the run identity, a shared target or policy is refused before an engine is built, and
        --kv-policy still does not apply to other families."""
        out = self.root / "native.jsonl"
        self.run_benchmark("--block-size", "1", "--kv-policy", "native", model="inkling-2-mini", drafter=None, out=out)
        self.assertEqual(self.identity(out), dict(self.PIN, kv_policy="native"))
        self.assertEqual(self.engines.constructed[-1]["kv_policy"], "native")
        built = len(self.engines.constructed)
        for model, extra in (("inkling-2-mini", ("--target", "w64")), ("inkling-2-mini", ("--kv-policy", "w64"))):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.run_benchmark("--block-size", "1", *extra, model=model, drafter=None, out=self.root / "shared.jsonl")
            self.assertIn("per-loop KV only", self.stderr.getvalue())
        self.assertEqual(len(self.engines.constructed), built)
        self.engines = FakeEngines(model_type="inkling2_loop")
        with self.assertRaises(SystemExit):
            self.run_benchmark("--kv-policy", "w64", model="local/inkling")
        self.assertIn("per-loop KV only", self.stderr.getvalue())
        self.assertEqual(self.engines.constructed, [])
        self.run_benchmark(model="local/inkling")
        self.assertEqual(self.identity(self.out)["kv_policy"], "native")
        self.engines = FakeEngines(model_type="ouro")
        with self.assertRaises(SystemExit):
            self.run_benchmark("--kv-policy", "w64", model="local/ouro", out=self.root / "ouro.jsonl")
        self.assertIn("--kv-policy applies to Dory only", self.stderr.getvalue())
        self.assertEqual(self.engines.constructed, [])

    def test_another_backend_does_not_resume_a_run(self):
        """The expert backend and the drafter's graphs change the arithmetic or the drafts: a run started
        under one runtime of the engine is not continued under another."""
        base = dict(model="inkling-2-mini", drafter="me/drafter@1")
        self.run_benchmark(**base)
        before = self.out.read_bytes()
        for field, value in (("experts", "packed"), ("drafter_cuda_graph", True)):
            self.engines.runtime = {field: value}
            with self.subTest(field=field), self.assertRaises(SystemExit):
                self.run_benchmark(**base)
            self.assertIn(field, self.stderr.getvalue())
        self.assertEqual(self.out.read_bytes(), before)

    def test_the_top_p_of_the_proposals_reaches_the_engine_and_names_the_run(self):
        """--proposal-top-p is an argument of a sampling 2DSD run; without it the engine keeps its default, and
        a run resumes only with the same value."""
        sampling = ("--temperature", "0.6", "--top-p", "0.95")
        self.run_benchmark(*sampling, "--limit", "1")
        self.assertEqual(self.engines.proposal_top_p, ["engine default"])
        self.assertNotIn("proposal_top_p", self.lines()[0]["run_identity"])
        with self.assertRaises(SystemExit):
            self.run_benchmark(*sampling, "--proposal-top-p", "0.95")
        self.assertIn("proposal_top_p", self.stderr.getvalue())
        out = self.root / "cut.jsonl"
        self.run_benchmark(*sampling, "--proposal-top-p", "0.95", out=out)
        self.assertEqual(self.engines.proposal_top_p[-1], 0.95)
        self.assertEqual(self.lines(out)[0]["run_identity"]["proposal_top_p"], 0.95)
        for extra, method in ((("--proposal-top-p", "0.95"), "2dsd"), ((*sampling, "--proposal-top-p", "0.95"), "ar")):
            with self.subTest(method=method), self.assertRaises(SystemExit):
                self.run_benchmark(*extra, method=method, out=self.root / "other.jsonl")
            self.assertIn("--proposal-top-p applies to 2DSD sampling", self.stderr.getvalue())

    def test_the_number_of_passes_reaches_the_engine_and_names_the_run(self):
        """--loops runs an Inkling2 checkpoint with another number of passes, which gives other outputs: it is
        an engine argument of 2DSD and of plain decoding, a run resumes only at the same count, and a run
        without the flag records nothing (earlier results resume)."""
        base = dict(model="inkling-2-mini-varloop", drafter="me/drafter@1")
        self.run_benchmark("--limit", "1", **base)
        self.assertEqual(self.engines.engine_kwargs[-1], {})
        self.assertNotIn("loops", self.lines()[0]["run_identity"])
        self.run_benchmark("--loops", "3", **base)  # the registry's own count is the same run: it resumes
        self.assertEqual(self.engines.engine_kwargs[-1], {})
        self.assertNotIn("loops", self.lines()[-1]["run_identity"])
        with self.assertRaises(SystemExit):  # another count is another run
            self.run_benchmark("--loops", "4", **base)
        self.assertIn("loops", self.stderr.getvalue())
        out = self.root / "four.jsonl"
        self.run_benchmark("--loops", "4", "--limit", "1", out=out, **base)
        self.assertEqual(self.engines.engine_kwargs[-1], {"loops": 4})
        self.assertEqual(self.lines(out)[0]["run_identity"]["loops"], 4)
        plain = self.root / "four-ar.jsonl"
        self.run_benchmark("--loops", "4", method="ar", out=plain, **base)
        self.assertEqual(self.engines.engine_kwargs[-1], {"plain": True, "loops": 4})
        self.assertEqual(self.lines(plain)[0]["run_identity"]["loops"], 4)
        with self.assertRaises(SystemExit):
            self.run_benchmark("--loops", "4", model="ouro-1.4b-thinking", drafter=None, out=self.root / "ouro.jsonl")
        self.assertIn("--loops applies to Inkling2 only", self.stderr.getvalue())

    def test_a_run_without_a_schedule_names_the_engine_s_best_one(self):
        """Where the engine's default is not its family's preset (Ouro-1.4B, Inkling2 at another number of
        passes), a run that names no stage and no depth passes that schedule on and records it: such a run
        and one that names the same schedule are one run, and a results file of the preset is not continued
        on another schedule. A named stage or depth, and plain decoding, are left as given."""
        base = dict(model="inkling-2-mini-varloop", drafter="me/drafter@1")
        self.run_benchmark("--limit", "1", **base)
        self.assertEqual(self.engines.schedules[-1], {"stage": None, "d1": None, "d2": None})
        self.engines.best = {"stage": "stage1", "d1": 2}
        with self.assertRaises(SystemExit):  # the file above is of the preset
            self.run_benchmark(**base)
        best = self.root / "best.jsonl"
        self.run_benchmark("--limit", "1", out=best, **base)
        self.assertEqual(self.engines.schedules[-1], {"stage": "stage1", "d1": 2, "d2": None})
        identity = self.lines(best)[0]["run_identity"]
        self.assertEqual((identity["stage"], identity["d1"], identity["d2"]), ("stage1", 2, None))
        self.run_benchmark("--stage", "stage1", "--d1", "2", out=best, **base)  # the same run: it resumes
        named = self.root / "named.jsonl"
        self.run_benchmark("--stage", "stage2b", "--limit", "1", out=named, **base)
        self.assertEqual(self.engines.schedules[-1], {"stage": "stage2b", "d1": None, "d2": None})
        plain = self.root / "plain.jsonl"
        self.run_benchmark("--limit", "1", method="ar", out=plain, **base)
        self.assertIsNone(self.lines(plain)[0]["run_identity"]["stage"])

    def test_block_size_one_runs_the_family_s_loopspec_schedule(self):
        """--block-size 1 alone runs LoopSpec: the family's preset, named and recorded, also where a drafting
        run takes a faster schedule (Ouro-1.4B). So it is the same run as one that names that schedule."""
        self.engines.best = {"stage": "stage1", "d1": 2}  # Ouro-1.4B's default with a drafter
        for model, named in (("ouro-1.4b-thinking", ("--stage", "stage2b", "--d1", "1", "--d2", "2")),
                             ("nanbeige4.2-3b", ("--stage", "stage1", "--d1", "1"))):
            with self.subTest(model=model):
                schedule = dict(stage=named[1], d1=int(named[3]), d2=int(named[5]) if len(named) > 4 else None)
                out = self.root / f"loopspec-{model}.jsonl"
                self.run_benchmark("--block-size", "1", "--limit", "1", model=model, drafter=None, out=out)
                self.assertEqual(self.engines.schedules[-1], schedule)
                identity = self.lines(out)[0]["run_identity"]
                self.assertEqual({key: identity[key] for key in schedule}, schedule)
                self.run_benchmark("--block-size", "1", *named, model=model, drafter=None, out=out)  # it resumes
                self.assertEqual(len(self.lines(out)), 4)
        out = self.root / "drafting.jsonl"  # with a drafter, the faster schedule stays the default
        self.run_benchmark("--limit", "1", model="ouro-1.4b-thinking", out=out)
        self.assertEqual(self.engines.schedules[-1], {"stage": "stage1", "d1": 2, "d2": None})

    def test_the_drafter_type_chooses_a_registry_drafter(self):
        """The paper's models default to DFlash-2, and Nanbeige's base model, which has none, to DFlash.
        Unsupported and conflicting named choices fail before engine startup."""
        entry = MODELS["ouro-1.4b-thinking"]
        for extra, drafter in (((), entry["dflash2_drafters"]["w64"]),
                               (("--drafter-type", "dflash2"), entry["dflash2_drafters"]["w64"]),
                               (("--drafter-type", "dflash"), entry["drafters"]["w64"])):
            with self.subTest(extra=extra):
                out = self.root / f"kind-{len(self.engines.constructed)}.jsonl"
                self.run_benchmark(*extra, "--limit", "1", model="ouro-1.4b-thinking", drafter=None, out=out)
                self.assertEqual(self.engines.constructed[-1]["drafter"], drafter)
        nanbeige = MODELS["nanbeige4.2-3b"]
        for target, drafter in (("w64", nanbeige["dflash2_drafters"]["w64"]), ("original", nanbeige["drafters"]["original"])):
            with self.subTest(target=target):
                self.run_benchmark("--target", target, "--limit", "1", model="nanbeige4.2-3b", drafter=None,
                                   out=self.root / f"nanbeige-{target}.jsonl")
                self.assertEqual(self.engines.constructed[-1]["drafter"], drafter)
        built = len(self.engines.constructed)
        for extra, drafter, message in ((("--target", "original", "--drafter-type", "dflash2"), None,
                                         "no published dflash2 drafter for its original target"),
                                        (("--drafter-type", "dspark"), "me/export", "read from the drafter's config.json file")):
            with self.subTest(drafter=drafter), self.assertRaises(SystemExit):
                self.run_benchmark(*extra, model="nanbeige4.2-3b", drafter=drafter, out=self.root / "kind.jsonl")
            self.assertIn(message, self.stderr.getvalue())
        self.assertEqual(len(self.engines.constructed), built)

    def test_named_exports_reach_the_benchmark_engine(self):
        cases = (
            ("inkling-2-mini-varloop", "original", "dflash", "2dsd-inkling-2-mini-varloop-dflash-drafter"),
            ("inkling-2-mini-varloop", "original", "dflash2", "2dsd-inkling-2-mini-varloop-dflash2-drafter"),
        )
        for model, target, kind, slug in cases:
            with self.subTest(model=model, target=target, kind=kind):
                out = self.root / f"{kind}.jsonl"
                self.run_benchmark("--target", target, "--drafter-type", kind, "--limit", "1",
                                   model=model, drafter=None, out=out)
                self.assertEqual(self.engines.constructed[-1]["drafter"], f"minseo25/{slug}")
                self.assertEqual(self.lines(out)[0]["run_identity"]["drafter"], f"minseo25/{slug}")

    def test_inkling2_records_the_runtime_of_the_engine_defaults(self):
        """An Inkling2 run takes the engine's default runtime (on a GPU the measured one: static runner,
        tensor cores, packed experts, drafter graphs), which is part of the run identity; plain decoding has
        no drafter graphs."""
        base = dict(model="inkling-2-mini", drafter="me/drafter@1")
        measured = {"runner": "static", "tensor_cores": True, "experts": "packed", "drafter_cuda_graph": True}
        self.engines.runtime = dict(measured)
        self.run_benchmark("--limit", "1", **base)
        self.assertEqual(self.engines.engine_kwargs[-1], {})  # the engine resolves its own defaults (and warns)
        identity = self.lines()[0]["run_identity"]
        self.assertEqual({name: identity[name] for name in measured}, measured)
        plain = self.root / "plain.jsonl"
        self.run_benchmark(method="ar", out=plain, **base)
        self.assertEqual(self.engines.engine_kwargs[-1], {"plain": True})
        identity = self.lines(plain)[0]["run_identity"]
        self.assertEqual((identity["runner"], identity["experts"]), ("static", "packed"))
        self.assertNotIn("drafter_cuda_graph", identity)
        # Humming's expert GEMM is part of the identity when it runs.
        self.assertNotIn("humming", identity)
        self.engines.expert_backend = "humming"
        installed = self.root / "installed.jsonl"
        self.run_benchmark("--limit", "1", out=installed, **base)
        self.assertTrue(self.lines(installed)[0]["run_identity"]["humming"])
        with self.assertRaises(SystemExit):  # the run without it does not continue with it
            self.run_benchmark(**base)

    def test_a_checkpoint_outside_the_registry_is_inkling2_by_its_model_type(self):
        self.engines = FakeEngines(model_type="inkling2_loop")
        self.run_benchmark("--revision", "r1", model="local/inkling")
        self.assertEqual(self.identity(self.out),
                         {"model": "local/inkling", "revision": "r1", "drafter": "d", "kv_policy": "native"})
        self.assertEqual(self.engines.eos, [[200006]])
        self.assertEqual(self.engines.model_types, ["local/inkling"])

    def test_the_ar_reference_is_its_own_runner_decoding_one_token_at_a_time(self):
        """This vLLM build has no Inkling2 engine model: --method ar runs the 2DSD engine in its plain mode,
        without a drafter, and is recorded as method ar."""
        for index, (model, model_type) in enumerate((("inkling-2-mini", "ouro"), ("local/inkling", "inkling2_loop"))):
            self.engines = FakeEngines(model_type=model_type)
            out = self.root / f"ar-{index}.jsonl"
            with self.subTest(model=model):
                self.run_benchmark(method="ar", model=model, out=out)
                self.assertEqual(self.engines.constructed[-1]["drafter"], None)
                self.assertEqual(self.engines.constructed[-1]["kv_policy"], "native")
                self.assertEqual(self.engines.engine_kwargs, [{"plain": True}])
                identity = self.lines(out)[0]["run_identity"]
                self.assertEqual((identity["method"], identity["kv_policy"], identity["drafter"]),
                                 ("ar", "native", None))
        self.engines = FakeEngines(model_type="inkling2_loop")
        self.run_benchmark("--block-size", "1", model="local/inkling", drafter=None, out=self.root / "2dsd.jsonl")
        self.assertEqual(self.engines.engine_kwargs, [{}])  # 2DSD keeps its schedule

    def test_an_unknown_model_type_is_rejected(self):
        """Guards the old default: a checkpoint of an unsupported model_type (or one whose config.json
        declares none) ran with Ouro's settings."""
        for model_type in ("qwen3", "inkling2", None):
            self.engines = FakeEngines(model_type=model_type)
            for method in ("2dsd", "ar"):
                with self.subTest(model_type=model_type, method=method), self.assertRaises(SystemExit):
                    self.run_benchmark(method=method, model="org/other")
                self.assertIn(f"unsupported model_type {model_type!r}", self.stderr.getvalue())
                self.assertEqual(self.engines.constructed, [])


if __name__ == "__main__":
    unittest.main()
