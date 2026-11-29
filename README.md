<div align="center">

# 2DSD: Two-Dimensional Speculative Decoding for Looped Language Models

<img src="img/main_teaser.gif" alt="DFlash, LoopSpec and 2DSD on a scripted greedy schedule" width="100%">

[Minseo Kim](https://minseokim.org/)<sup>1</sup>\* · [Arnav Chavan](https://arnav0400.github.io/)<sup>1</sup>\* · [Minhyuk Seo](https://dbd05088.github.io/)<sup>1</sup> · [Yuezhou Hu](https://yuezhouhu.github.io/)<sup>1</sup> · [Minjae Lee](https://mjbooo.github.io/)<sup>2</sup><br>
[Wonjun Kang](https://wonjunn.github.io/)<sup>2</sup> · [Michael W. Mahoney](https://www.stat.berkeley.edu/~mmahoney/)<sup>1,3,4</sup> · [Kurt Keutzer](https://keutzer.github.io/)<sup>1</sup> · [Coleman Hooper](https://colemanhooper.org/)<sup>1</sup>† · [Amir Gholami](https://amirgholami.org/)<sup>1,3</sup>†

<sup>1</sup>University of California, Berkeley &nbsp;&nbsp; <sup>2</sup>FuriosaAI &nbsp;&nbsp; <sup>3</sup>ICSI &nbsp;&nbsp; <sup>4</sup>LBNL

<sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Equal advising

[Paper](paper/2DSD.pdf) · [Models](https://huggingface.co/collections/minseo25/2dsd-6afb8af3e28a6edb66fa4434)

</div>

## Updates

- Nov 23, 2026: Inkling-2-Mini (variable-loop) and DSpark drafters supported.
- Nov 19, 2026: Code, shared-KV targets and drafters released.

## Overview

2DSD accelerates looped language models by speculating across tokens and loop depth. It combines block drafting at early-loop readouts with overlapping loop execution. Final-loop verification preserves the served target's greedy outputs and sampling distribution. Last-loop KV cache sharing reduces cache storage and read traffic, with self-distillation where adaptation is needed.

The paper reports geometric mean throughput speedups of up to 7.6× for greedy decoding and 5.5× for sampling over native autoregressive (AR) decoding.

<img src="img/main_algorithm.png" alt="The four stages of 2DSD" width="100%">

*Four stages of 2DSD (illustrative R = 4, r<sub>1</sub> = 1, r<sub>2</sub> = 2, k = 4): (a) block drafting after prefill; (b) at loop r<sub>1</sub>, drafts are reviewed in order, resampling at the first rejection to continue drafting; (c) disagreement between the loop-r<sub>2</sub> argmax and the early-loop candidate opens the gate to fork an alternative continuation, while r<sub>1</sub> review and drafting continue; (d) candidates are verified using the preceding token's last-loop distribution, committing accepted tokens and pruning alternative branches.*

## Installation

- **Requirements:** Linux x86_64, Python 3.12, an NVIDIA GPU with BF16 support, an NVIDIA driver that supports
  CUDA 13.0, and [uv](https://docs.astral.sh/uv/).
- **Tested on:** NVIDIA H100 (FlashAttention 3), L40S and A100 (FlashAttention 2).

```bash
git clone https://github.com/SqueezeAILab/2DSD.git && cd 2DSD
uv sync --locked --no-editable
source .venv/bin/activate
```

## Models

| Base model | Loops (R) | Shared-KV target (W = 64) | Shared-KV drafter | Base-model drafter |
|---|---:|---|---|---|
| [Ouro-1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking) | 4 | [Model](https://huggingface.co/minseo25/2dsd-ouro-1.4b-thinking-shared-kv) | [DFlash](https://huggingface.co/minseo25/2dsd-ouro-1.4b-thinking-shared-kv-dflash-drafter) | [DFlash](https://huggingface.co/minseo25/2dsd-ouro-1.4b-thinking-dflash-drafter) |
| [Ouro-2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking) | 4 | [Model](https://huggingface.co/minseo25/2dsd-ouro-2.6b-thinking-shared-kv) | [DFlash](https://huggingface.co/minseo25/2dsd-ouro-2.6b-thinking-shared-kv-dflash-drafter) | [DFlash](https://huggingface.co/minseo25/2dsd-ouro-2.6b-thinking-dflash-drafter) |
| [Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) | 2 | [Model](https://huggingface.co/minseo25/2dsd-nanbeige4.2-3b-shared-kv) | [DFlash](https://huggingface.co/minseo25/2dsd-nanbeige4.2-3b-shared-kv-dflash-drafter) | [DFlash](https://huggingface.co/minseo25/2dsd-nanbeige4.2-3b-dflash-drafter) |
| [Dory1.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | 4 | No adaptation | [DFlash](https://huggingface.co/minseo25/2dsd-dory1.0-4b-dflash-drafter) | [DFlash](https://huggingface.co/minseo25/2dsd-dory1.0-4b-dflash-drafter) (same drafter) |
| [Inkling-2-Mini (variable-loop)](https://huggingface.co/thinkingmachines/TML-d24-varloop-research) | 3, 4, 5 | ✗ | ✗ | [DFlash-2](https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dflash2-drafter) · [DSpark](https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dspark-drafter) · [DFlash](https://huggingface.co/minseo25/2dsd-inkling-2-mini-varloop-dflash-drafter) |

- **Ouro and Nanbeige:** adapted shared-KV targets enable last-loop sharing through `loopedtf_kv_policy` and
  `loopedtf_kv_window` in the target's `config.json` file. Base models use per-loop KV caches.
- **Dory1.0-4B:** uses the base checkpoint without adaptation, with R = 4 and either last-loop KV sharing
  on full-attention layers or per-loop KV caches. Both modes use the same drafter.
- **Inkling-2-Mini (variable-loop):** 2DSD scheduling only, without KV sharing. The drafters are trained at
  R = 3 and also work at R = 4 and 5 without retraining.

[`configs/models.json`](configs/models.json) lists the repositories and pins base-model revisions.

## Results

Greedy decode throughput (tokens/s) on one H100 at batch size 1. Speedup is the geometric mean over the seven
benchmarks, relative to AR.

| Method | GSM8K | MATH-500 | HumanEval+ | MBPP+ | AIME24/25 | GPQA-D | Olympiad | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ouro-1.4B-Thinking** | | | | | | | | |
| AR | 127.0 | 120.0 | 125.1 | 121.7 | 99.2 | 110.3 | 108.0 | 1.00× |
| 2DSD (DFlash) | **613.9** | **740.4** | **718.2** | **981.5** | **747.9** | **670.7** | **761.1** | **6.41×** |
| **Ouro-2.6B-Thinking** | | | | | | | | |
| AR | 64.3 | 60.6 | 63.6 | 62.7 | 49.7 | 52.6 | 53.5 | 1.00× |
| 2DSD (DFlash) | **409.2** | **462.1** | **518.6** | **639.9** | **479.0** | **437.6** | **507.8** | **8.45×** |
| **Nanbeige4.2-3B** | | | | | | | | |
| AR | 158.1 | 156.3 | 159.5 | 159.7 | 146.8 | 148.6 | 145.4 | 1.00× |
| 2DSD (DFlash) | **389.3** | **435.3** | **437.4** | **374.6** | **379.0** | **298.8** | **365.7** | **2.48×** |
| **Dory1.0-4B** | | | | | | | | |
| AR | 87.4 | 87.1 | 88.4 | 88.6 | 85.2 | 85.5 | 85.5 | 1.00× |
| 2DSD (DFlash) | **439.8** | **431.2** | **505.4** | **393.2** | **345.1** | **314.6** | **333.6** | **4.49×** |
| **Inkling-2-Mini (variable-loop, R = 3)** | | | | | | | | |
| AR (official engine) | 93.1 | 92.8 | 93.0 | 93.0 | 91.8 | 91.8 | 91.5 | 1.00× |
| AR + MTP (official engine) | 225.1 | 243.7 | 298.5 | 284.5 | 257.9 | 240.2 | 250.4 | 2.77× |
| AR | 121.3 | 120.2 | 120.0 | 121.2 | 117.1 | 116.9 | 116.4 | 1.29× |
| 2DSD (DFlash) | 255.8 | 304.5 | 331.4 | 292.2 | 280.1 | 226.4 | 265.6 | 3.00× |
| 2DSD (DSpark) | 306.0 | 356.0 | 387.7 | 339.5 | 328.5 | 276.2 | 308.2 | 3.54× |
| 2DSD (DFlash-2) | **318.5** | **377.7** | **407.9** | **355.1** | **344.8** | **286.6** | **322.5** | **3.71×** |
| **Inkling-2-Mini (variable-loop, R = 4)** | | | | | | | | |
| AR (official engine) | 73.6 | 73.3 | 73.4 | 73.4 | 72.6 | 72.6 | 72.4 | 1.00× |
| AR | 96.2 | 95.4 | 95.3 | 96.3 | 93.0 | 93.1 | 92.7 | 1.29× |
| 2DSD (DFlash) | 222.5 | 277.7 | 284.7 | 260.1 | 258.5 | 209.6 | 244.0 | 3.42× |
| 2DSD (DSpark) | 280.9 | 338.9 | 350.9 | 315.5 | 313.6 | 264.5 | 296.8 | 4.21× |
| 2DSD (DFlash-2) | **288.6** | **356.3** | **364.2** | **327.5** | **329.8** | **273.8** | **311.0** | **4.38×** |
| **Inkling-2-Mini (variable-loop, R = 5)** | | | | | | | | |
| AR (official engine) | 60.7 | 60.5 | 60.5 | 60.6 | 60.0 | 59.9 | 59.7 | 1.00× |
| AR | 79.8 | 79.1 | 79.0 | 79.7 | 77.1 | 77.0 | 77.0 | 1.30× |
| 2DSD (DFlash) | 181.2 | 221.8 | 210.5 | 202.1 | 215.6 | 163.2 | 195.4 | 3.28× |
| 2DSD (DSpark) | 228.3 | 270.5 | 255.0 | 256.2 | 259.6 | 206.3 | 236.2 | 4.04× |
| 2DSD (DFlash-2) | **234.0** | **283.0** | **263.4** | **267.1** | **271.9** | **213.0** | **246.4** | **4.20×** |

2DSD runs each model's default configuration. Inkling speedups are over the official engine, the vLLM image
released for Inkling 2, on the same GPU; its MTP head is available at R = 3 only.

## Quick start

Generate with 2DSD:

```bash
python scripts/generate.py --model ouro-2.6b-thinking --prompt "What is the sum of the first 100 positive integers?"
```

Other `--model` values are `ouro-1.4b-thinking`, `nanbeige4.2-3b` and `dory1.0-4b`. Last-loop KV sharing is
enabled by default. Use `--target original` to run the base model with per-loop KV caches.

From Python:

```python
from vllm.v1.spec_decode.twodsd import TwoDSD

engine = TwoDSD(
    "minseo25/2dsd-ouro-2.6b-thinking-shared-kv",
    drafter="minseo25/2dsd-ouro-2.6b-thinking-shared-kv-dflash-drafter",
    max_model_len=8192,
)
messages = [{"role": "user", "content": "What is the sum of the first 100 positive integers?"}]
text = engine.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
prompt_ids = engine.tokenizer.encode(text, add_special_tokens=False)
[result] = engine.generate([prompt_ids])  # greedy; pass temperature=0.6, top_p=0.95 to sample
print((len(result["output_ids"]) - 1) / result["decode_seconds"], "tok/s")
del engine  # Shut down the vLLM engine.
```

By default `TwoDSD` runs each model's default schedule: early drafting at loop r1 and, where it is faster,
deeper branching (promotion and forking) at loop r2.

## Throughput evaluation

The core suite covers GSM8K, MATH-500, HumanEval+ and MBPP+ with an 8K total token budget (prompt + output).
Use `--suite hard` for AIME24/25, GPQA-Diamond and OlympiadBench with a 32K budget. GPQA requires accepting
its terms on Hugging Face and logging in before building the hard suite.

Each benchmark run uses one GPU and supports resuming.

```bash
# Build prompts.
python scripts/build_prompts.py --model ouro-2.6b-thinking --suite core --out prompts/ouro-2.6b

# Run 2DSD and the native AR reference.
python scripts/benchmark.py --method 2dsd --model ouro-2.6b-thinking \
    --prompts prompts/ouro-2.6b/core.prompts.jsonl --out runs/ouro-2.6b-core-2dsd.jsonl
python scripts/benchmark.py --method ar --model ouro-2.6b-thinking --target original \
    --prompts prompts/ouro-2.6b/core.prompts.jsonl --out runs/ouro-2.6b-core-ar-native.jsonl

# Run 2DSD without KV sharing (Table 4 ablation).
python scripts/benchmark.py --method 2dsd --model ouro-2.6b-thinking --target original \
    --prompts prompts/ouro-2.6b/core.prompts.jsonl --out runs/ouro-2.6b-core-2dsd-no-sharing.jsonl

# Summarize throughput over all responses and with repetition filtering.
python scripts/benchmark.py --summarize runs/ouro-2.6b-core-*.jsonl
```

Use the same commands with any supported `--model`.

- For sampling, add `--temperature 0.6 --top-p 0.95`.
- Decode throughput is tokens after the first token divided by decode time. It excludes prefill and includes
  drafting and verification.
- The paper's main tables exclude capped responses whose final 2048 tokens have fewer than half distinct 16-grams
  (the repetition-filtered column).

## Inkling 2

`inkling-2-mini-varloop` is the variable-loop Inkling-2-Mini checkpoint (R = 3 by default). Run it with
`scripts/inkling-python` in place of `python`:

```bash
# Build prompts.
python scripts/build_prompts.py --model inkling-2-mini-varloop --suite core --out prompts/inkling-varloop

# Run 2DSD and AR on the same engine.
scripts/inkling-python scripts/benchmark.py --method 2dsd --model inkling-2-mini-varloop --drafter-type dflash2 \
    --prompts prompts/inkling-varloop/core.prompts.jsonl --out runs/inkling-varloop-core-2dsd.jsonl
scripts/inkling-python scripts/benchmark.py --method ar --model inkling-2-mini-varloop \
    --prompts prompts/inkling-varloop/core.prompts.jsonl --out runs/inkling-varloop-core-ar.jsonl

# Summarize throughput.
python scripts/benchmark.py --summarize runs/inkling-varloop-core-2dsd.jsonl runs/inkling-varloop-core-ar.jsonl
```

`--loops 4` or `--loops 5` runs the checkpoint with more passes.

## Drafters

2DSD is drafter-agnostic: it supports DFlash, DSpark and DFlash-2 drafters. `--drafter-type` selects the
model's drafter of that type from [`configs/models.json`](configs/models.json), if one is listed. To run a
drafter other than the ones we provide, such as one you trained yourself (see
[`training/README.md`](training/README.md)), pass its directory or Hugging Face repository to `--drafter`:

```bash
# Your own drafter.
python scripts/benchmark.py --method 2dsd --model ouro-2.6b-thinking --drafter your/trained/drafter/path \
    --prompts prompts/ouro-2.6b/core.prompts.jsonl --out runs/ouro-2.6b-core-2dsd-own-drafter.jsonl
```

## Training

See [`training/README.md`](training/README.md) for both recipes:

- **Shared-KV adaptation** (App. C): one epoch of two-pass self-distillation on 128M tokens, about 3.4–6.7 hours
  on four H100 GPUs per model (Ouro and Nanbeige; Dory1.0-4B shares without adaptation).
- **Depth-conditioned drafter** (App. D.4): target rollouts on 13K prompts, then drafter training across loop
  depths with the DFlash (six epochs, as in the paper), DSpark or DFlash-2 recipe.

## Repository contents

| Path | Contents |
|---|---|
| `vllm-fork/` | vLLM v0.26.0 with the 2DSD executor, last-loop KV sharing for Ouro, Nanbeige and Dory, and the Inkling 2 runner |
| `training/kd/`, `training/sharekv/` | Shared-KV adaptation by two-pass self-distillation (App. C) |
| `training/drafter/` | Depth-conditioned DFlash, DSpark and DFlash-2 drafters: prompt pool, target rollouts, training, export (App. D.4) |
| `training/hf_models/` | Transformers ports of Ouro and Nanbeige and a plain PyTorch implementation of Dory1.0-4B, used in training |
| `scripts/` | Generation, throughput benchmarks and prompt construction; `--help` lists model overrides |
| `configs/` | Model registry, benchmark sources and training recipes |
| `tests/` | `python -m pytest tests` runs the CPU tests (scheduler, losslessness, runners, training); `TWODSD_CUDA_TESTS=1` adds the CUDA kernel and graph tests (one GPU) |

## Acknowledgments

2DSD builds on the following projects and models:

- [vLLM](https://github.com/vllm-project/vllm) and [Speculators](https://github.com/vllm-project/speculators)
- [DFlash](https://openreview.net/forum?id=Oz335dV48X), [DSpark](https://arxiv.org/abs/2607.05147) and [DFlash-2](https://inco.ai/blog/dflash2/)
- Ouro ([1.4B-Thinking](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking), [2.6B-Thinking](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking)), [Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B), [Dory1.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)

## Citation

```bibtex
@misc{kim2026twodsd,
  title  = {2DSD: Two-Dimensional Speculative Decoding for Looped Language Models},
  author = {Kim, Minseo and Chavan, Arnav and Seo, Minhyuk and Hu, Yuezhou and Lee, Minjae and
            Kang, Wonjun and Mahoney, Michael W. and Keutzer, Kurt and Hooper, Coleman and Gholami, Amir},
  year   = {2026},
  url    = {https://github.com/SqueezeAILab/2DSD}
}
```

## License

The code is licensed under [Apache License 2.0](LICENSE). `vllm-fork/` is derived from vLLM (Apache 2.0).
Released weights use the licenses specified in their model cards: Apache 2.0 for the Ouro and Nanbeige
targets and drafters and the Inkling drafters, and OpenMDW License 1.1 for the Dory1.0-4B drafter.
