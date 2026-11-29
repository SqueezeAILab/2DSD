# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""scripts/inkling2 on CPU: the journal conventions of scripts/benchmark.py and serve_rollout.sh with
nvidia-smi and docker replaced through PATH. Nothing starts a container or a GPU job."""

import importlib.util
import io
import json
import os
import random
import shlex
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "inkling2"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


benchmark = load("benchmark_script", ROOT / "scripts" / "benchmark.py")
common = load("inkling2_common", SCRIPTS / "common.py")

LOOP = [1, 2, 3, 4] * 1000  # a response that repeats itself


def result_row(row_id, benchmark_name, output_ids, seconds, max_new=10 ** 6, eos=True, **extra):
    return {"id": row_id, "benchmark": benchmark_name, "output_ids": output_ids, "decode_seconds": seconds,
            "max_new": max_new, "stopped_by_eos": eos, **extra}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def printed(function, *args):
    out = io.StringIO()
    with redirect_stdout(out):
        function(*args)
    return out.getvalue()


class Conventions(unittest.TestCase):
    """common.py must stay the stdlib copy of scripts/benchmark.py's definitions, not a second definition."""

    def test_repetition_filter_seed_and_cap_are_those_of_benchmark_py(self):
        self.assertEqual((common.LOOP_TAIL, common.LOOP_NGRAM, common.LOOP_DISTINCT),
                         (benchmark.LOOP_TAIL, benchmark.LOOP_NGRAM, benchmark.LOOP_DISTINCT))
        self.assertEqual(common.TABLE_BENCHMARK, benchmark.TABLE_BENCHMARK)
        rng = random.Random(0)
        half = list(range(1024)) + [7] * 1024  # about half of the tail's 16-grams are distinct
        cases = [LOOP, list(range(4000)), [], [3] * 15, [3] * 16, half, half[1:], LOOP[:2047] + [9],
                 *([rng.randrange(period) for _ in range(3000)] for period in (1, 2, 3, 50))]
        for output_ids in cases:
            for capped in (True, False):
                self.assertEqual(common.repetitive(output_ids, capped), benchmark.repetitive(output_ids, capped))
        self.assertTrue(common.repetitive(LOOP, True))
        self.assertFalse(common.repetitive(LOOP, False))
        for row in ({"output_ids": [1] * 8, "max_new": 8, "stopped_by_eos": False},
                    {"output_ids": [1] * 8, "max_new": 8, "stopped_by_eos": True},
                    {"output_ids": [1] * 5, "max_new": 8, "stopped_by_eos": False}):
            self.assertEqual(common.capped(row), benchmark.capped(row))
        self.assertEqual(common.request_seed(3, "gsm8k/main/test/row:0"),
                         benchmark.request_seed(3, "gsm8k/main/test/row:0"))


class Journal(unittest.TestCase):
    def test_torn_tail_is_dropped_and_appends_stay_whole_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path, twin = Path(directory) / "run.jsonl", Path(directory) / "twin.jsonl"
            for before, after in (('{"a": 1}\n{"a": 2}', '{"a": 1}\n{"a": 2}\n'),
                                  ('{"a": 1}\n{"a": 2', '{"a": 1}\n'),
                                  ('{"a', ''),
                                  ('{"a": 1}\n', '{"a": 1}\n')):
                path.write_text(before)
                twin.write_text(before)
                common.prepare_append(path)
                benchmark.prepare_append(twin)
                self.assertEqual(path.read_text(), after)
                self.assertEqual(path.read_text(), twin.read_text())
                with path.open("a") as handle:
                    handle.write(json.dumps({"b": [1, 2]}) + "\n")
                self.assertEqual(path.read_text(), after + '{"b": [1, 2]}\n')
                self.assertEqual(common.read_jsonl(path)[-1], {"b": [1, 2]})

    def test_a_malformed_line_before_the_last_is_an_error_not_a_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            path.write_text('{"a": 1}\n{"a": \n{"a": 3}\n')
            with self.assertRaisesRegex(ValueError, "line 2 is not a valid JSON record"):
                common.prepare_append(path)
            self.assertEqual(path.read_text(), '{"a": 1}\n{"a": \n{"a": 3}\n')

    def test_identity_mismatch_names_what_changed(self):
        identity = {"method": "ar", "engine": {"image": "a"}}
        rows = [{"run_identity": {"method": "ar", "engine": {"image": "a"}}}]
        self.assertIsNone(common.identity_mismatch(rows, identity))
        self.assertEqual(common.identity_mismatch(rows, {**identity, "engine": {"image": "b"}}), "different engine")
        self.assertEqual(common.identity_mismatch(rows, {**identity, "seed": 0}), "different seed")
        self.assertEqual(common.identity_mismatch([{}], identity), "rows without a run identity")
        self.assertEqual(common.identity_mismatch(rows, identity), benchmark.identity_mismatch(rows, identity))


class Containers(unittest.TestCase):
    """The container scripts with nvidia-smi and docker replaced by recorders that come first on PATH."""

    IMAGE = "vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
    REVISION = "657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2"
    CACHE = "models--thinkingmachines--TML-d24-varloop-research"

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "bin").mkdir()
        self.mock("nvidia-smi", 'printf "%s\\n" "$*" >> "$MOCK/nvidia-smi.calls"\ncat "$MOCK/compute-apps"\n'
                                'exit "$(cat "$MOCK/nvidia-smi.status")"\n')
        self.mock("docker", 'printf "%s\\n" "$@" > "$MOCK/docker.argv"\n')
        (self.root / "compute-apps").write_text("")
        (self.root / "nvidia-smi.status").write_text("0")
        (self.root / "hf" / "hub" / self.CACHE / "snapshots" / self.REVISION).mkdir(parents=True)
        self.prompts = self.root / "prompts" / "core.prompts.jsonl"
        self.prompts.parent.mkdir()
        self.prompts.write_text("{}\n")
        self.out = self.root / "runs" / "mini-core.jsonl"
        self.env = {**os.environ, "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
                    "MOCK": str(self.root), "HF_HOME": str(self.root / "hf")}
        for tool in ("docker", "nvidia-smi"):  # the real tools must be out of reach
            self.assertEqual(shutil.which(tool, path=self.env["PATH"]), str(self.root / "bin" / tool))

    def mock(self, name, body):
        path = self.root / "bin" / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)

    def started(self):
        argv = self.root / "docker.argv"
        return argv.read_text().splitlines() if argv.exists() else None


class ServeRollout(Containers):
    """serve_rollout.sh: the trace servers of training.drafter.traces_remote."""

    def rollout(self, *args):
        return subprocess.run(["bash", str(SCRIPTS / "serve_rollout.sh"), *args], capture_output=True, text=True,
                              env=self.env)

    def test_dry_run_serves_the_pinned_image_under_the_name_and_budget_the_clients_expect(self):
        done = self.rollout("--dry-run", "2", "8102")
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        argv = shlex.split(done.stdout)
        self.assertIn(self.IMAGE, argv)
        self.assertEqual(argv[argv.index("--served-model-name") + 1], "inkling-2-mini-varloop")
        self.assertEqual(argv[argv.index("--max-model-len") + 1], "16384")
        self.assertEqual((argv[argv.index("--host") + 1], argv[argv.index("--port") + 1]), ("127.0.0.1", "8102"))
        self.assertEqual(argv[argv.index("--gpus") + 1], "device=2")
        self.assertFalse([value for value in argv if "dist-packages" in value])  # no patch without the option
        self.assertIsNone(self.started())

    def test_the_served_name_is_the_registry_name_of_the_checkpoint(self):
        """A client asks for its model by registry name: the default server answers to the variable-loop
        checkpoint's name and with its pinned revision, the fixed checkpoint to its own, and another
        repository needs --name."""
        models = json.loads((ROOT / "configs" / "models.json").read_text())["models"]
        entry = models["inkling-2-mini-varloop"]
        argv = shlex.split(self.rollout("--dry-run", "2", "8102").stdout)
        self.assertEqual(argv[argv.index("--served-model-name") + 1], "inkling-2-mini-varloop")
        self.assertIn(f"/snapshots/{entry['revision']}", " ".join(argv))
        mini = models["inkling-2-mini"]
        (self.root / "hf" / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / mini["revision"]).mkdir(parents=True)
        argv = shlex.split(self.rollout("--dry-run", "--repo", mini["repo_id"], "--revision", mini["revision"],
                                        "2", "8102").stdout)
        self.assertEqual(argv[argv.index("--served-model-name") + 1], "inkling-2-mini")
        other = self.rollout("--dry-run", "--repo", "org/looped", "--revision", "abc", "2", "8102")
        self.assertEqual(other.returncode, 2)
        self.assertIn("--name is required for org/looped", other.stderr)
        argv = shlex.split(self.rollout("--dry-run", "--repo", "org/looped", "--revision", "abc", "--name", "looped",
                                        "2", "8102").stdout)
        self.assertEqual(argv[argv.index("--served-model-name") + 1], "looped")

    def test_hopper_patches_are_mounted_over_the_image_s_files(self):
        patches = self.root / "hopper"
        missing = self.rollout("--dry-run", "--hopper-patches", str(patches), "2", "8102")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("conv_mix.py is missing", missing.stderr)
        patches.mkdir()
        for name in ("conv_mix.py", "moe_align_block_size.py", "_custom_ops.py"):
            (patches / name).write_text("")
        done = self.rollout("--dry-run", "--hopper-patches", str(patches), "2", "8102")
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        mounts = [value for value in shlex.split(done.stdout) if value.startswith(f"{patches}/")]
        self.assertEqual(len(mounts), 3)



if __name__ == "__main__":
    unittest.main()
