# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""Two adjacent Ouro RMS norms with vLLM's BF16 vector reduction order."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _channel(word, index: tl.constexpr):
    bits = ((word >> (16 * index)).to(tl.uint32) & 0xFFFF) << 16
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _bits(value):
    return value.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint64)


@triton.jit
def _squares(word, value):
    for channel in tl.static_range(4):
        x = _channel(word, channel)
        value = tl.fma(x, x, value)
    return value


@triton.jit
def _paired_squares(word, value):
    for pair in tl.static_range(2):
        a = _channel(word, 2 * pair)
        b = _channel(word, 2 * pair + 1)
        value += tl.fma(a, a, b * b)
    return value


@triton.jit
def _inv_rms(value, epsilon, WIDTH: tl.constexpr, PACKS: tl.constexpr):
    # CUB BlockReduce first combines adjacent lanes at distances 1, 2, 4,
    # 8 and 16, then thread zero adds the warp totals in increasing order.
    for step in tl.static_range(5):
        a, b = tl.split(tl.reshape(value, (PACKS >> (step + 1), 2)))
        value = a + b
    total = tl.full((1,), 0, tl.float32)
    for warp in tl.static_range(WIDTH // (8 * 32)):
        total += tl.gather(value, tl.full((1,), warp, tl.int32), 0)
    mean = tl.div_rn(tl.sum(total, 0), WIDTH)
    return tl.inline_asm_elementwise(
        "rsqrt.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[mean + epsilon],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _weighted(word, weight, inverse, skip, ADD: tl.constexpr):
    result = tl.full(word.shape, 0, tl.uint64)
    for channel in tl.static_range(4):
        value = _channel(word, channel) * inverse * _channel(weight, channel)
        if ADD:
            # The first norm materializes BF16. vLLM adds the residual in BF16
            # before measuring the variance for the next normalization.
            value = value.to(tl.bfloat16).to(tl.float32) + _channel(skip, channel)
        result |= _bits(value) << (16 * channel)
    return result


@triton.jit
def _norm_pair(
    X,
    RESIDUAL,
    WEIGHT1,
    WEIGHT2,
    OUTPUT,
    eps1,
    eps2,
    WIDTH: tl.constexpr,
    PACKS: tl.constexpr,
):
    # Follow the two eight-channel BF16 vector kernels in layernorm_kernels.cu.
    # Two 64-bit words keep each vector in one lane throughout both reductions.
    word = 2 * tl.arange(0, PACKS)
    live = word < WIDTH // 4
    row = tl.program_id(0) * (WIDTH // 4) + word
    packed = tl.pointer_type(tl.uint64)
    x = X.to(packed)
    residual = RESIDUAL.to(packed)
    w1 = WEIGHT1.to(packed)
    w2 = WEIGHT2.to(packed)
    out = OUTPUT.to(packed)
    low = tl.load(x + row, live, other=0)
    high = tl.load(x + row + 1, live, other=0)
    zeros = tl.full((PACKS,), 0, tl.float32)
    variance = _squares(high, _squares(low, zeros))
    inverse = _inv_rms(variance, eps1, WIDTH, PACKS)
    skip_low = _weighted(
        low,
        tl.load(w1 + word, live, other=0),
        inverse,
        tl.load(residual + row, live, other=0),
        True,
    )
    skip_high = _weighted(
        high,
        tl.load(w1 + word + 1, live, other=0),
        inverse,
        tl.load(residual + row + 1, live, other=0),
        True,
    )
    tl.store(residual + row, skip_low, live)
    tl.store(residual + row + 1, skip_high, live)
    variance = _paired_squares(skip_high, _paired_squares(skip_low, zeros))
    inverse = _inv_rms(variance, eps2, WIDTH, PACKS)
    low = _weighted(
        skip_low, tl.load(w2 + word, live, other=0), inverse, skip_low, False
    )
    high = _weighted(
        skip_high, tl.load(w2 + word + 1, live, other=0), inverse, skip_high, False
    )
    tl.store(out + row, low, live)
    tl.store(out + row + 1, high, live)


def norm_pair(x, residual, first_weight, second_weight, first_eps, second_eps):
    """Normalize, add to the private residual, then normalize the rounded sum."""
    rows, width = x.shape
    output = torch.empty_like(x)
    packs = triton.next_power_of_2(width // 8)
    _norm_pair[(rows,)](
        x,
        residual,
        first_weight,
        second_weight,
        output,
        first_eps,
        second_eps,
        width,
        packs,
        # One thread per pack of a row: with more threads than packs a row is read again
        # after its residual was updated in place.
        num_warps=min(8, max(1, packs // 32)),
        enable_fp_fusion=False,
    )
    return output, residual


def supports_norm_pairs(prefix):
    """The vector CUB kernels apply to weighted BF16 RMSNorm on NVIDIA."""
    from vllm import envs
    from vllm.model_executor.layers.layernorm import RMSNorm

    width = prefix.H
    if (
        not prefix.use_fused_norm
        or prefix.device.type != "cuda"
        or torch.version.cuda is None
        or envs.VLLM_BATCH_INVARIANT
        or prefix.dtype != torch.bfloat16
        or not 256 <= width <= 8192
        or width % 256
        or torch.cuda.get_device_capability(prefix.device)[0] < 8
    ):
        return False
    norms = [prefix.backbone.norm]
    for layer in prefix.layers:
        for name in (
            "input_layernorm",
            "input_layernorm_2",
            "post_attention_layernorm",
            "post_attention_layernorm_2",
        ):
            norms.append(getattr(layer, name, None))
    return all(
        type(norm) is RMSNorm
        and norm.pass_weight
        and norm.pass_weight_add
        and norm.variance_size_override is None
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.shape == (width,)
        and norm.weight.is_contiguous()
        and norm.weight.data_ptr() % 16 == 0
        and not (norm._forward_hooks or norm._forward_pre_hooks)
        for norm in norms
    )


def apply_norm_pair(x, residual, first, second, tap, enabled):
    """Keep the module calls for other kernels, layouts and custom norms."""
    # The native vector kernels need 16-byte alignment. Their large-row launch
    # uses 256 threads, so wider rows distribute multiple packs per thread.
    if (
        enabled
        and x.dtype == residual.dtype == torch.bfloat16
        and x.ndim == 2
        and x.shape == residual.shape
        and x.is_contiguous()
        and residual.is_contiguous()
        and x.data_ptr() % 16 == 0
        and residual.data_ptr() % 16 == 0
    ):
        x, residual = norm_pair(
            x,
            residual,
            first.weight.data,
            second.weight.data,
            first.variance_epsilon,
            second.variance_epsilon,
        )
        if tap is not None:
            tap.copy_(residual)
        return x, residual
    x = first(x)
    if tap is not None:
        tap.copy_(x + residual)
    return second(x, residual)
