# Training

2DSD trains two components:

- **Shared-KV adaptation** (`training.kd`, Appendix C): adapt Ouro and Nanbeige to last-loop KV sharing
  with a local window of W = 64 through self-distillation from the original model.
- **Drafters** (`training.drafter`, Appendix D.4): train and export DFlash, DSpark or DFlash-2 drafters on
  rollouts of the target, one drafter across all loop depths.

Run commands from the repository root after [installation](../README.md).
Use model names from [configs/models.json](../configs/models.json); `--model-path` and `--target-path`
accept local checkpoints or Hugging Face repo IDs.

## Shared-KV adaptation (KD)

The [KD configs](../configs/kd) use 32K document-isolated sequences and a 128M input-token budget.
The student first computes detached last-loop KV with a per-loop KV forward, then applies the shared rule
in a second pass. The loss is full-vocabulary forward KL from the frozen original model, averaged over
response tokens. Optimizer and schedule settings are in the configs.

```bash
torchrun --standalone --nproc-per-node 4 -m training.kd.train \
    --config configs/kd/ouro-1.4b-w64.json --data DATA_DIR --out runs/kd/ouro-1.4b-w64
```

Checkpoints under `RUN/checkpoint-<tokens>/model` contain the model and tokenizer. Their config enables
shared-KV inference through this repository's vLLM fork. The Transformers model forward computes
per-loop KV.

Evaluate a checkpoint:

```bash
python -m training.kd.evaluate --model ouro-1.4b-thinking --checkpoint RUN/last/model --data DATA_DIR \
    --window 64 --exact --out dev-kl.json
```

The paper uses OpenThoughts3-1.2M conversations, which this release does not include.
[`training/kd/data.py`](kd/data.py) describes the two layouts the trainer reads: token arrays for Ouro and
JSONL documents for Nanbeige, written by `python -m training.kd.prepare_nanbeige`.

## Drafters

Every drafter is trained in four steps: prompt pool → traces → training → export. The
[drafter configs](../configs/drafter) set the five-layer architecture, depth mix, optimizer and schedule of
each model. The commands below train a drafter for the released shared-KV target of Ouro-1.4B.
For your own KD checkpoint, add `--target-path RUN/last/model` to steps 2–4 and `--target-name` (its public
name) to step 4.

### 1. Build a prompt pool

```bash
python -m training.drafter.prompt_pool build --out runs/prompts-v2 \
    --benchmark-cache BENCHMARK_CACHE --benchmark-extra EXTRA.jsonl --spec-bench question.jsonl
```

To exclude prompts used for KD, create a hash list with
`python -m training.drafter.prompt_pool hash-prompts --input SHARDS/*.jsonl.gz --out kd-prompts.sha256`
and pass `--exclude-prompts kd-prompts.sha256` to `build`.

### 2. Generate traces

One vLLM engine per GPU generates the target's responses.

```bash
python -m training.drafter.traces launch --out runs/traces/ouro-1.4b-w64 --model ouro-1.4b-thinking \
    --variant w64 --prompts runs/prompts-v2 --gpus 0 1 2 3 4 5 6 7
# After all trace workers finish:
python -m training.drafter.traces collect --out runs/traces/ouro-1.4b-w64
```

### 3. Train

Each rank loads the frozen target alongside the drafter.

```bash
torchrun --standalone --nproc-per-node 8 -m training.drafter.train \
    --config configs/drafter/ouro-1.4b-thinking-w64.json --drafter-type dflash2 \
    --traces runs/traces/ouro-1.4b-w64 --out runs/drafter/ouro-1.4b-w64 --resume
```

`--drafter-type` is `dflash2` ([DFlash-2](https://inco.ai/blog/dflash2/), the paper's), `dflash` or `dspark`
([DSpark](https://arxiv.org/abs/2607.05147)), each trained with its own recipe.
`ouro-1.4b-thinking-original.json` trains the base-model drafter from the same traces.

- **Block size and epochs:** DFlash-2 16 and 20 (Inkling: block 8), DFlash 16 and 6, DSpark 8 and 10.
  `--k-max` and `--epochs` override them.
- **Memory:** the trainer sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unless the environment sets
  it. Without it, the shared-KV replay runs out of memory from fragmentation.

### 4. Export

Export converts the training checkpoint into the drafter that 2DSD loads:

```bash
python -m training.drafter.export --checkpoint runs/drafter/ouro-1.4b-w64/dflash2/best.pt \
    --out runs/export/ouro-1.4b-w64
```

Run a single prompt with the exported drafter and the same shared-KV target.

```bash
python scripts/generate.py --model ouro-1.4b-thinking --target w64 \
    --drafter runs/export/ouro-1.4b-w64 --prompt "What is 2 + 2? Answer briefly." \
    --max-total-tokens 128
```

### Other models

The steps are the same with the model's name and config:

| Model | `--model` | Config |
|---|---|---|
| Ouro-2.6B-Thinking | `ouro-2.6b-thinking` | `ouro-2.6b-thinking-w64.json`, `ouro-2.6b-thinking-original.json` |
| Nanbeige4.2-3B | `nanbeige4.2-3b` | `nanbeige4.2-3b-w64.json`, `nanbeige4.2-3b-original.json` |
| Dory1.0-4B | `dory1.0-4b` | `dory1.0-4b-w64.json` (one drafter for both targets) |
| Inkling-2-Mini (variable-loop) | `inkling-2-mini-varloop` | `inkling-2-mini-varloop.json` |

Inkling generates its traces (step 2) with the official Inkling 2 vLLM image, one server per GPU:

```bash
# On an H100, write three patched files with --make-hopper-patches DIR and mount them with --hopper-patches DIR.
for g in 0 1; do scripts/inkling2/serve_rollout.sh $g $((8100 + g)); done  # GPU index and port
python -m training.drafter.traces_remote launch --out runs/traces/inkling-varloop \
    --model inkling-2-mini-varloop --prompts runs/prompts-v2 \
    --servers http://127.0.0.1:8100 http://127.0.0.1:8101
python -m training.drafter.traces_remote collect --out runs/traces/inkling-varloop
```
