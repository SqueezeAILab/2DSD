#!/usr/bin/env python3
"""Decode-only throughput of 2DSD (and the native AR reference and the DFlash-2 baseline) at batch size one.

Runs every prompt of a prompts file from scripts/build_prompts.py on one GPU and
appends one JSON line per request to --out. A rerun resumes: finished ids are
skipped, and --out must hold only results of the same run (model, revision,
drafter, method, sampling, 2DSD settings, KV policy and prompts file). Then
prints decode throughput per benchmark, as in the paper (App. D.2): tokens
after the first one (which prefill produces) over the decode time, excluding
prefill and including drafting and verification. AIME24 and AIME25 are
reported together as aime24/25, as in the paper's tables. "repetition-filtered"
excludes capped responses whose final 2048 tokens have fewer than half distinct
16-grams.

Examples (the paper's 2DSD run and its native AR reference):
  python scripts/benchmark.py --model ouro-1.4b-thinking \\
      --prompts prompts/ouro-1.4b/core.prompts.jsonl --out runs/ouro-1.4b-core-2dsd.jsonl
  python scripts/benchmark.py --method ar --model ouro-1.4b-thinking --target original \\
      --prompts prompts/ouro-1.4b/core.prompts.jsonl --out runs/ouro-1.4b-core-ar.jsonl
  python scripts/benchmark.py --summarize runs/ouro-1.4b-core-2dsd.jsonl runs/ouro-1.4b-core-ar.jsonl

--method dflash is the DFlash-2 baseline: the --method ar engine drafting a
block at the last loop with a DFlash-2 drafter (DFlash with --drafter-type
dflash), num_speculative_tokens = --block-size - 1 (default 16) and greedy
drafts. The target and drafter resolve as for 2DSD (--target, --drafter-type,
--drafter). Inkling2 has no such path.

--model is a registry name of configs/models.json (ouro-1.4b-thinking,
ouro-2.6b-thinking, nanbeige4.2-3b, dory1.0-4b, inkling-2-mini, inkling-2-mini-varloop), a local
checkpoint or a Hugging Face id. A registry name runs one of its targets
(--target):
  w64       the shared-KV target (W = 64), the paper's 2DSD target; 2DSD uses
            its drafter. Dory: its pinned base checkpoint with --kv-policy w64
            (training-free last-loop sharing).
  original  the base model at its pinned revision, the paper's native AR
            reference; 2DSD uses the base model's drafter. Dory: its pinned
            checkpoint with --kv-policy native (per-loop KV). One drafter
            serves both Dory targets.
Explicit flags override the registry: --revision sets the revision of the
selected target's repository, --drafter replaces the registry's drafter, and
--kv-policy (Dory only) the policy that --target sets. No drafter runs (and
none is recorded) for --method ar or with --block-size 1. Any other --model
runs as given, without --target: pass --drafter for 2DSD, --revision as needed,
and for a Dory checkpoint --kv-policy (w64 or native). The run identity records
the resolved repository, revision, drafter and KV policy, so a run given by
registry name resumes when given by those explicit values, and the other way
round.

Inkling2 (inkling-2-mini, inkling-2-mini-varloop, or a checkpoint of model_type inkling2_loop) runs
without a vLLM engine, on its own tree runner. By default that is the static
runner on tensor cores with the drafter's CUDA graphs, and packed experts when
humming-kernels >= 0.1.20 is importable (scripts/inkling-python), dense ones otherwise
(slower: the engine warns). Its target is original
(per-loop KV): it has no KV sharing. The registry has the drafters of
inkling-2-mini-varloop (DFlash-2 by default) and none for inkling-2-mini (pass --drafter or
--block-size 1). Its EOS ids are fixed to [200006].
--method ar is the same runner decoding one token at a time; it is not the
vendor's engine.
--loops R runs a variable-loop checkpoint with R passes, by default on the
fastest measured schedule of that R. --shard I/N runs every
N-th prompt of the order, for one process per GPU with its own --out.

Sampling (paper): --temperature 0.6 --top-p 0.95. Every request uses the seed
sha256(f"{seed}:{id}:0")[:4], the same for every method.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # training.common.registry reads configs/models.json
from scripts.inkling2.common import (  # noqa: E402
    LOOP_DISTINCT, LOOP_NGRAM, LOOP_TAIL, TABLE_BENCHMARK, capped, completed_requests,
    identity_mismatch, parse_jsonl, prepare_append, read_jsonl, repetitive, request_seed, scan_jsonl,
)
from training.common import registry  # noqa: E402
from training.common.cli import check_sampling_args  # noqa: E402

# The settings that change a run's results; with the prompts file's sha256 they form its run identity.
IDENTITY = ("model", "revision", "drafter", "method", "temperature", "top_p", "seed", "stage", "block_size",
            "d1", "d2", "kv_policy")
# Families without an engine model in this vLLM build: --method ar runs their own runner.
NO_AR_ENGINE = ("inkling2",)
INKLING_NUCLEUS_POLICY = "canonical_final_loop_bounded_proposals_v1"
INKLING_VARLOOP_NUCLEUS_POLICY = "row_local_top256_full_fallback_v1"


def run_identity(args, prompts_bytes: bytes) -> dict:
    """The run identity recorded in every result row; --out resumes only rows of the same identity.

    `args` holds the resolved model, revision, drafter and KV policy (a registry name is recorded as its
    pinned repository and revision). Local model and drafter directories are recorded as absolute paths,
    so another spelling of the same directory resumes; Hugging Face ids are recorded as given."""
    identity = {key: getattr(args, key) for key in IDENTITY}
    if args.family == "inkling2" and args.temperature > 0:
        proposal_p = getattr(args, "proposal_top_p", None)
        truncated_proposal = args.method == "2dsd" and proposal_p is not None and proposal_p < 1
        if args.top_p < 1 or truncated_proposal:
            from vllm.v1.spec_decode.twodsd import _config

            loop = _config(args.model, args.revision)["text_config"]["loop_config"]
            if loop["is_varloop"] is True:
                # Full-depth Stage 1 has no shallow proposal distribution.
                if args.top_p < 1 or (args.d1 or 1) < (getattr(args, "loops", None) or loop["num_passes"]):
                    identity["inkling_nucleus_policy"] = INKLING_VARLOOP_NUCLEUS_POLICY
            elif args.top_p < 1:
                identity["inkling_nucleus_policy"] = INKLING_NUCLEUS_POLICY
    # Inkling2's runtime (the engine's defaults and the flags): its runners and arithmetics can differ at
    # near-ties and its drafter graphs change the drafts, so a run resumes only under the runtime that
    # started it. Recorded where it departs from the batched runner on the reference arithmetic.
    runtime = getattr(args, "runtime", None) or getattr(args, "engine_kwargs", {})
    if runtime.get("runner") not in (None, "batched"):
        identity["runner"] = runtime["runner"]
    for key in ("tensor_cores", "experts", "drafter_cuda_graph"):
        if runtime.get(key) not in (None, False):
            identity[key] = runtime[key]
    # Whether Humming's expert GEMM runs (scripts/inkling-python supplies it).
    if getattr(args, "expert_backend", None) == "humming":
        identity["humming"] = True
    # Another number of passes is another model output; a registry name's own count is not recorded.
    if getattr(args, "engine_kwargs", {}).get("loops"):
        identity["loops"] = args.engine_kwargs["loops"]
    if getattr(args, "proposal_top_p", None) is not None:  # other proposals: other draws under a seed
        identity["proposal_top_p"] = args.proposal_top_p
    for key in ("model", "drafter"):
        if identity[key] is not None and Path(identity[key]).exists():
            identity[key] = str(Path(identity[key]).resolve())
    identity["prompts_sha256"] = hashlib.sha256(prompts_bytes).hexdigest()
    return identity


def eos_ids(model: str, revision: str | None, tokenizer, config) -> list[int]:
    """Union of config.json, generation_config.json and tokenizer EOS ids."""
    from transformers import GenerationConfig

    values = [getattr(config, "eos_token_id", None), tokenizer.eos_token_id]
    try:
        values.append(GenerationConfig.from_pretrained(model, revision=revision).eos_token_id)
    except OSError:
        pass
    ids = set()
    for value in values:
        ids.update(value if isinstance(value, (list, tuple)) else [value])
    return sorted(v for v in ids if type(v) is int and v >= 0)


def run_2dsd(args, rows, out, identity):
    from vllm.v1.spec_decode.twodsd import TwoDSD

    engine = TwoDSD(
        args.model,
        args.drafter,
        max_model_len=max(r["max_total_tokens"] for r in rows),
        stage=args.stage,
        block_size=args.block_size,
        d1=args.d1,
        d2=args.d2,
        revision=args.revision,
        seed=args.seed,
        kv_policy=args.kv_policy,
        **args.engine_kwargs,
    )
    sampling = args.temperature > 0
    # One worker call for the whole run, as in the paper's measurement: the runner,
    # drafter and CUDA graphs stay warm, and the worker appends every result to
    # --out as soon as it finishes (resumable).
    engine.generate(
        [r["prompt_ids"] for r in rows],
        max_new_tokens=[r["max_total_tokens"] - len(r["prompt_ids"]) for r in rows],
        temperature=args.temperature,
        top_p=args.top_p,
        seeds=[request_seed(args.seed, r["id"]) for r in rows] if sampling else None,
        metadata=[record_metadata(r, identity) for r in rows],
        eos_token_ids=args.eos_token_ids,  # None: the engine reads the checkpoint's EOS ids
        warmup_requests=args.warmup,
        journal_path=str(out.resolve()),
        **({} if args.proposal_top_p is None else {"proposal_top_p": args.proposal_top_p}),
    )


def run_ar(args, rows, out, identity):
    """Native AR on vLLM's engine, or with --method dflash the DFlash-2 baseline: the same engine drafting blocks
    of --block-size at the last loop with the DFlash-2 (or DFlash) drafter, greedy drafts."""
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.v1.spec_decode.twodsd import engine_options

    max_len = max(r["max_total_tokens"] for r in rows)
    drafting = {}
    if args.method == "dflash":
        drafting["speculative_config"] = {"method": "dflash", "model": args.drafter,
                                          "num_speculative_tokens": args.block_size - 1, "max_model_len": max_len,
                                          "draft_sample_method": "greedy"}
    llm = LLM(
        model=args.model,
        tokenizer=args.model,
        revision=args.revision,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max_len,
        max_num_seqs=1,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_batched_tokens=max_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=0,
        disable_log_stats=False,
        model_impl="vllm",
        generation_config="vllm",
        **drafting,
        **engine_options(args.model, args.revision, args.kv_policy),
    )
    config = llm.llm_engine.model_config.hf_config
    eos = eos_ids(args.model, args.revision, llm.get_tokenizer(), config)

    def generate(row, budget):
        params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            seed=request_seed(args.seed, row["id"]) if args.temperature > 0 else None,
            max_tokens=budget,
            stop_token_ids=eos,
            detokenize=False,
        )
        [output] = llm.generate(
            [{"prompt_token_ids": row["prompt_ids"]}], params, use_tqdm=False
        )
        metrics = output.metrics
        first, last = metrics.first_token_ts, metrics.last_token_ts
        ids = list(output.outputs[0].token_ids)
        return {
            "output_ids": ids,
            "prefill_seconds": first - metrics.scheduled_ts,
            "decode_seconds": last - first,
            "max_new": budget,
            "stopped_by_eos": bool(ids) and ids[-1] in eos,
        }

    for _ in range(args.warmup):
        generate(rows[0], min(64, rows[0]["max_total_tokens"] - len(rows[0]["prompt_ids"])))
    for row in rows:
        result = generate(row, row["max_total_tokens"] - len(row["prompt_ids"]))
        result.update(record_metadata(row, identity))
        with out.open("a") as handle:
            handle.write(json.dumps(result) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def record_metadata(row: dict, identity: dict) -> dict:
    return {
        "id": row["id"],
        "benchmark": row.get("benchmark"),
        "method": identity["method"],
        "temperature": identity["temperature"],
        "top_p": identity["top_p"],
        "kv_policy": identity["kv_policy"],
        "prompt_tokens": len(row["prompt_ids"]),
        "run_identity": identity,
    }


def summarize(paths: list[Path]) -> None:
    print(f"{'run':40s} {'benchmark':12s} {'n':>5s} {'tok/s':>9s} {'tok/s (rep.-filtered)':>22s}")
    for path in paths:
        groups = collections.defaultdict(list)

        def count(row):
            # Keep the per-request scalars, so throughput uses the original ordered sums.
            timing = (len(row["output_ids"]) - 1, row["decode_seconds"],
                      not repetitive(row["output_ids"], capped(row)))
            groups[TABLE_BENCHMARK.get(row["benchmark"], row["benchmark"])].append(timing)
            groups["all"].append(timing)

        scan_jsonl(path, count)
        for name, timings in sorted(groups.items(), key=lambda kv: (kv[0] == "all", kv[0])):
            def rate(selected):
                tokens = sum(r[0] for r in selected)
                seconds = sum(r[1] for r in selected)
                return tokens / seconds if seconds > 0 else float("nan")

            clean = [r for r in timings if r[2]]
            print(f"{path.name[:40]:40s} {name:12s} {len(timings):5d} {rate(timings):9.1f} {rate(clean):22.1f}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("2dsd", "ar", "dflash"), default="2dsd",
                        help="2dsd, native ar, or dflash: the DFlash-2 baseline (DFlash with --drafter-type dflash)")
    parser.add_argument("--model", help=f"registry name ({', '.join(registry.names())}), "
                        "local checkpoint or Hugging Face id")
    parser.add_argument("--target", choices=("w64", "original"),
                        help="registry names only: w64 shared-KV target (default) or original base model "
                        "(inkling-2-mini: original only)")
    parser.add_argument("--revision", help="revision of the target repository (replaces a base model's pin)")
    parser.add_argument("--drafter", help="drafter export (local path, Hugging Face id, or id@revision); "
                        "overrides a registry name's drafter")
    parser.add_argument("--drafter-type", choices=registry.DRAFTER_TYPES,
                        help="registry names only: the drafter of the target to run, dflash, dspark or dflash2 "
                        "(default: the model's default type in configs/models.json, dflash2 for the paper's models, "
                        "where the target has one); with --drafter the type is read from the drafter's config.json "
                        "file. --method dflash: dflash or dflash2")
    parser.add_argument("--drafter-kind", dest="drafter_type", choices=registry.DRAFTER_TYPES,
                        help=argparse.SUPPRESS)  # the earlier name of --drafter-type
    parser.add_argument("--prompts", type=Path, help="SUITE.prompts.jsonl from build_prompts.py")
    parser.add_argument("--out", type=Path, help="results JSONL (appended; finished ids of the same run are skipped)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--proposal-top-p", type=float, metavar="P",
                        help="2DSD sampling: the top-p of the early-loop readouts, which only propose (default 1: "
                             "not cut; Inkling2: the value of --top-p, which cuts the proposals like the target). "
                             "Any value keeps the distribution of the outputs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="first N prompts of the shuffled order")
    parser.add_argument("--warmup", type=int, default=2, help="64-token warmup requests")
    parser.add_argument("--stage", choices=("stage1", "stage2a", "stage2b"),
                        help="2DSD variant: stage1 drafts at r1 only, stage2a adds deeper promotion at r2, stage2b "
                        "also forks at r2. Without --stage, --d1 and --d2: the paper's main setting of the "
                        "family, except Ouro-1.4B with a drafter (stage1 at r1 = 2, its fastest in the paper's Table 11) and "
                        "Inkling2 with --loops (the fastest measured schedule of that number of passes)")
    parser.add_argument("--block-size", type=int,
                        help="drafted block size k (default 16, Inkling2 8; 1 runs LoopSpec, without a drafter; "
                        "--method dflash: at least 2)")
    parser.add_argument("--d1", type=int, help="early readout loop r1 (default 1; Inkling2 with --loops: see there)")
    parser.add_argument("--d2", type=int, help="deeper readout loop r2 (default 2 when R = 3 or 4)")
    parser.add_argument("--kv-policy", choices=("w64", "native"),
                        help="Dory: w64 last-loop sharing or native per-loop KV; set by --target for a registry "
                        "name, required for a Dory checkpoint given by path or id. Inkling2 runs native only")
    parser.add_argument("--loops", type=int, metavar="R",
                        help="Inkling2 variable-loop checkpoints only: run R passes instead of the checkpoint's "
                             "own count; the output is then the readout of pass R, another model output. Without "
                             "--stage, --d1 and --d2 the schedule is the fastest measured one of R: (r1, r2) = "
                             "(1, 2) for R = 3, r1 = 2 alone for R = 4, (r1, r2) = (2, 4) for R = 5")
    parser.add_argument("--shard", help="I/N: only prompts I, I + N, ... of the shuffled (and limited) order; "
                        "give every shard its own --out")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5,
                        help="vLLM KV pool for --method ar and dflash (0.9 for Ouro-2.6B at 32K)")
    parser.add_argument("--summarize", nargs="+", type=Path, help="only print the tables of results files")
    args = parser.parse_args(argv)
    if args.summarize:
        summarize(args.summarize)
        return
    check_sampling_args(parser, args)
    if not (args.model and args.prompts and args.out):
        parser.error("--model, --prompts and --out are required")
    if args.method == "dflash":
        if args.drafter_type == "dspark":
            parser.error("--method dflash runs DFlash and DFlash-2 drafters only (--drafter-type dflash or dflash2)")
        if args.block_size is not None and args.block_size < 2:
            parser.error("--method dflash drafts blocks of at least 2 (--block-size)")
        given = [flag for flag in ("stage", "d1", "d2", "loops", "proposal_top_p") if getattr(args, flag) is not None]
        if given:
            parser.error(f"--{given[0].replace('_', '-')} applies to --method 2dsd")
        args.block_size = args.block_size or 16
    own = registry.entry(args.model) if args.model in registry.names() else {}
    if args.method == "dflash" and own.get("family") in NO_AR_ENGINE:
        parser.error("--method dflash runs on vLLM's engine, which has no Inkling2 model; use --method 2dsd")
    if own.get("family") == "inkling2" and args.loops == own["loops"]:
        args.loops = None  # the checkpoint's own count: the run of no --loops, and recorded as such
    try:
        resolved = registry.serving(args.model, args.target, revision=args.revision, drafter=args.drafter,
                                    kv_policy=args.kv_policy, drafter_type=args.drafter_type,
                                    with_drafter=args.method in ("2dsd", "dflash") and args.block_size != 1)
    except ValueError as error:
        parser.error(str(error))
    family = resolved.pop("family")
    vars(args).update(resolved)
    if args.method == "2dsd" and args.drafter is None and args.block_size != 1:
        parser.error("2DSD needs --drafter (or --block-size 1)")
    if args.method == "dflash" and args.drafter is None:
        parser.error("--method dflash needs --drafter")
    if family is None:  # outside the registry
        from vllm.v1.spec_decode.twodsd import model_type

        try:  # an unknown model_type is an error: no model runs as another family
            family = registry.model_type_family(model_type(args.model, args.revision))
        except ValueError as error:
            parser.error(str(error))
    if family not in registry.UNADAPTED and args.kv_policy is not None:
        parser.error("--kv-policy applies to Dory only")
    if family == "dory" and args.kv_policy is None:
        parser.error("--kv-policy is required for Dory (w64 or native)")
    own_runner = family in NO_AR_ENGINE
    args.family = family
    if args.method == "dflash" and own_runner:
        parser.error("--method dflash runs on vLLM's engine, which has no Inkling2 model; use --method 2dsd")
    if own_runner:
        if args.kv_policy not in (None, "native"):
            parser.error("Inkling2 runs with per-loop KV only (--kv-policy native)")
        args.kv_policy = "native"
    elif args.loops is not None:
        parser.error("--loops applies to Inkling2 only")
    if args.proposal_top_p is not None and (args.method != "2dsd" or args.temperature <= 0):
        parser.error("--proposal-top-p applies to 2DSD sampling")
    if own_runner and args.method == "2dsd" and args.temperature > 0 and args.proposal_top_p is None:
        args.proposal_top_p = args.top_p  # Inkling2 cuts its proposals like the target by default
    if args.method == "2dsd" and args.stage is None and args.d1 is None and args.d2 is None:
        from vllm.v1.spec_decode.twodsd import best_schedule, preset

        if args.block_size == 1 and not own_runner:
            # LoopSpec (no drafter): the family's preset, the paper's LoopSpec schedule, not a drafting schedule
            # measured faster (Ouro-1.4B's); named, so that the engine takes it and the run identity records it.
            chosen = preset(registry.FAMILY_MODEL_TYPES[family])
            schedule = {name: chosen[name] for name in ("stage", "d1", "d2") if name in chosen}
        else:
            # The schedule the engine takes by default where it is not its family's preset (Ouro-1.4B, Inkling2
            # at another number of passes): named here, so that the run identity records it.
            schedule = best_schedule(args.model, args.revision, args.loops)
        for name, value in schedule.items():
            setattr(args, name, value)
    args.engine_kwargs = {}
    if own_runner:
        from vllm.v1.spec_decode.twodsd import inkling2_expert_backend, inkling2_runtime

        # The runtime the engine takes by its defaults: it is part of the run identity.
        args.runtime = inkling2_runtime(args.engine_kwargs)
        args.expert_backend = inkling2_expert_backend(args.runtime)
        if args.method == "ar":  # plain decoding has no drafter graphs
            args.runtime.pop("drafter_cuda_graph", None)
    if args.loops is not None:
        args.engine_kwargs["loops"] = args.loops
    if own_runner and args.method == "ar":  # the runner decodes one token at a time, without a drafter
        args.engine_kwargs["plain"] = True
        args.drafter = None
    args.eos_token_ids = registry.eos_token_ids(family)
    print(f"target {args.model}" + (f"@{args.revision}" if args.revision else "") + f", drafter {args.drafter}, "
          f"kv_policy {args.kv_policy or 'from config.json'}"
          + (f", expert backend {args.expert_backend}" if own_runner else ""), file=sys.stderr)
    prompts_bytes = args.prompts.read_bytes()  # read once: the hash names the prompts that run
    rows = [json.loads(line) for line in prompts_bytes.decode().splitlines() if line.strip()]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.limit] if args.limit else rows
    if args.shard:
        try:
            shard, shards = (int(part) for part in args.shard.split("/"))
        except ValueError:
            parser.error("--shard is I/N")
        if not 0 <= shard < shards:
            parser.error("--shard I/N needs 0 <= I < N")
        rows = rows[shard::shards]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    identity = run_identity(args, prompts_bytes)
    done, mismatch = completed_requests(args.out, identity)
    if mismatch:
        parser.error(f"{args.out} holds results of another run ({mismatch}); choose a new --out")
    pending = [r for r in rows if r["id"] not in done]
    print(f"{len(pending)} of {len(rows)} prompts pending", file=sys.stderr)
    if pending:
        for row in pending:
            total = row["max_total_tokens"]
            if not isinstance(total, int) or not 0 < len(row["prompt_ids"]) < total:
                parser.error(f"{row['id']}: max_total_tokens must be an integer greater than the nonempty prompt length")
        prepare_append(args.out)
        (run_2dsd if args.method == "2dsd" or own_runner else run_ar)(args, pending, args.out, identity)
    summarize([args.out])


if __name__ == "__main__":
    main()
