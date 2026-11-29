# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
"""Tensor movement for padded loop-context drafting, and the kernels of a DFlash-2 drafter."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gather_context_kv(
    span_key,
    span_value,
    block_key,
    block_value,
    indices,
    out_key,
    out_value,
    sk0,
    sk1,
    sk2,
    sv0,
    sv1,
    sv2,
    bk0,
    bk1,
    bk2,
    bv0,
    bv1,
    bv2,
    SPAN_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    head, dim = columns // HEAD_DIM, columns % HEAD_DIM
    index = tl.load(indices + row)
    in_span = index < SPAN_ROWS
    mask = columns < WIDTH
    sk = tl.load(
        span_key + index * sk0 + head * sk1 + dim * sk2, mask=mask & in_span, other=0
    )
    sv = tl.load(
        span_value + index * sv0 + head * sv1 + dim * sv2, mask=mask & in_span, other=0
    )
    block_row = index - SPAN_ROWS
    bk = tl.load(
        block_key + block_row * bk0 + head * bk1 + dim * bk2,
        mask=mask & ~in_span,
        other=0,
    )
    bv = tl.load(
        block_value + block_row * bv0 + head * bv1 + dim * bv2,
        mask=mask & ~in_span,
        other=0,
    )
    tl.store(out_key + row * WIDTH + columns, tl.where(in_span, sk, bk), mask=mask)
    tl.store(out_value + row * WIDTH + columns, tl.where(in_span, sv, bv), mask=mask)


def gather_context_kv(span_key, span_value, key, value, indices):
    """Gather rows of cat(span, block) without materializing either concatenation."""
    span_rows = 0 if span_key is None else span_key.shape[0]
    if span_key is None:
        span_key, span_value = key, value
    shape = (indices.numel(), *key.shape[1:])
    keys = torch.empty(shape, device=key.device, dtype=key.dtype)
    values = torch.empty_like(keys)
    width = key.shape[1] * key.shape[2]
    _gather_context_kv[(indices.numel(), triton.cdiv(width, 256))](
        span_key,
        span_value,
        key,
        value,
        indices,
        keys,
        values,
        *span_key.stride(),
        *span_value.stride(),
        *key.stride(),
        *value.stride(),
        SPAN_ROWS=span_rows,
        WIDTH=width,
        HEAD_DIM=key.shape[2],
        BLOCK=256,
    )
    return keys, values


@triton.jit
def _scatter_context_kv(
    key,
    value,
    rows,
    out_key,
    out_value,
    kg,
    kr,
    kh,
    kd,
    vg,
    vr,
    vh,
    vd,
    out_group,
    count,
    WIDTH: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    group, row = program // count, program % count
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    head, dim = columns // HEAD_DIM, columns % HEAD_DIM
    mask = columns < WIDTH
    k = tl.load(key + group * kg + row * kr + head * kh + dim * kd, mask=mask, other=0)
    v = tl.load(value + group * vg + row * vr + head * vh + dim * vd, mask=mask, other=0)
    target = group * out_group + tl.load(rows + row) * WIDTH + columns
    tl.store(out_key + target, k, mask=mask)
    tl.store(out_value + target, v, mask=mask)


def scatter_context_kv(key, value, out_key, out_value, rows):
    """out[g, rows[r]] = source[g, r] for keys and values of every group g in one launch.

    Sources are [G, R, heads, head_dim] with any strides; outputs are contiguous
    [G, capacity, heads, head_dim]. Rows that repeat a target leave one of their values there.
    """
    groups, count, heads, head_dim = key.shape
    if not count:
        return
    width = heads * head_dim
    _scatter_context_kv[(groups * count, triton.cdiv(width, 256))](
        key,
        value,
        rows,
        out_key,
        out_value,
        *key.stride(),
        *value.stride(),
        out_key.stride(0),
        count,
        WIDTH=width,
        HEAD_DIM=head_dim,
        BLOCK=256,
    )


@triton.jit
def _norm_rope_place(
    source,
    q_weight,
    k_weight,
    positions,
    rows,
    rope,
    q_out,
    k_out,
    v_out,
    source_group,
    source_row,
    k_weight_group,
    out_group,
    count,
    eps,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    group, row = program // count, program % count
    slot = tl.program_id(1)
    is_q = slot < Q_HEADS
    is_k = (slot >= Q_HEADS) & (slot < Q_HEADS + KV_HEADS)
    is_v = slot >= Q_HEADS + KV_HEADS
    columns = tl.arange(0, HALF)
    base = source + group * source_group + row * source_row + slot * HEAD_DIM
    a = tl.load(base + columns)
    b = tl.load(base + HALF + columns)
    # RMS norm as vllm's rms_norm: FP32 statistics, one rounding of x * scale * weight.
    af, bf = a.to(tl.float32), b.to(tl.float32)
    scale = tl.rsqrt((tl.sum(af * af, axis=0) + tl.sum(bf * bf, axis=0)) / HEAD_DIM + eps)
    k_norm = k_weight + group * k_weight_group
    wa = tl.where(is_q, tl.load(q_weight + columns), tl.load(k_norm + columns)).to(tl.float32)
    wb = tl.where(is_q, tl.load(q_weight + HALF + columns), tl.load(k_norm + HALF + columns)).to(tl.float32)
    na = (af * scale * wa).to(a.dtype).to(tl.float32)
    nb = (bf * scale * wb).to(a.dtype).to(tl.float32)
    # Neox rotation of the rounded norm output, as vllm's rotary_embedding.
    angle = rope + tl.load(positions + row) * HEAD_DIM
    cos = tl.load(angle + columns).to(tl.float32)
    sin = tl.load(angle + HALF + columns).to(tl.float32)
    oa = tl.where(is_v, a, (na * cos - nb * sin).to(a.dtype))
    ob = tl.where(is_v, b, (nb * cos + na * sin).to(a.dtype))
    every = columns >= 0
    q_at = q_out + row * (Q_HEADS * HEAD_DIM) + slot * HEAD_DIM
    tl.store(q_at + columns, oa, mask=every & is_q)
    tl.store(q_at + HALF + columns, ob, mask=every & is_q)
    target = group * out_group + tl.load(rows + row) * (KV_HEADS * HEAD_DIM)
    k_at = k_out + target + (slot - Q_HEADS) * HEAD_DIM
    tl.store(k_at + columns, oa, mask=every & is_k)
    tl.store(k_at + HALF + columns, ob, mask=every & is_k)
    v_at = v_out + target + (slot - Q_HEADS - KV_HEADS) * HEAD_DIM
    tl.store(v_at + columns, oa, mask=every & is_v)
    tl.store(v_at + HALF + columns, ob, mask=every & is_v)


def norm_rope_place(source, q_weight, k_weight, positions, rows, rope, q_out, k_out, v_out, q_heads, kv_heads,
                    head_dim, eps):
    """Query/key RMS norm, RoPE and placement of one projection output in a single launch.

    ``source`` is [R, G, (q_heads + 2 * kv_heads) * head_dim]: per row and group the query heads,
    the key heads, then the value heads. Queries are normed with ``q_weight`` [head_dim], rotated by
    ``positions[r]`` and stored at q_out[r]; keys are normed with ``k_weight`` [G, head_dim], rotated
    and stored at k_out[g, rows[r]]; values are copied to v_out[g, rows[r]]. Outputs are contiguous;
    ``q_weight`` and ``q_out`` are unused when q_heads is 0.
    """
    count, groups = source.shape[0], source.shape[1]
    if not count:
        return
    if q_weight is None:
        q_weight, q_out = k_weight, k_out
    _norm_rope_place[(groups * count, q_heads + 2 * kv_heads)](
        source,
        q_weight,
        k_weight,
        positions,
        rows,
        rope,
        q_out,
        k_out,
        v_out,
        source.stride(1),
        source.stride(0),
        k_weight.stride(0) if k_weight.ndim == 2 else 0,
        k_out.stride(0) if k_out.ndim == 4 else 0,
        count,
        eps,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        HALF=head_dim // 2,
    )


@triton.jit
def _add_rms_norm(a, b, weight, out_sum, out_norm, eps, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    base = tl.program_id(0).to(tl.int64) * WIDTH
    columns = tl.arange(0, BLOCK)
    mask = columns < WIDTH
    x = (tl.load(a + base + columns, mask=mask, other=0).to(tl.float32)
         + tl.load(b + base + columns, mask=mask, other=0).to(tl.float32)).to(a.dtype.element_ty)
    tl.store(out_sum + base + columns, x, mask=mask)
    x = x.to(tl.float32)  # the norm reads the rounded sum, as separate add and rms_norm kernels do
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + eps)
    w = tl.load(weight + columns, mask=mask, other=0).to(tl.float32)
    tl.store(out_norm + base + columns, (x * scale * w).to(a.dtype.element_ty), mask=mask)


def add_rms_norm(a, b, weight, eps):
    """(a + b, rms_norm(a + b) * weight) for contiguous [R, width] inputs in one launch."""
    width = a.shape[1]
    out_sum, out_norm = torch.empty_like(a), torch.empty_like(a)
    _add_rms_norm[(a.shape[0],)](a, b, weight, out_sum, out_norm, eps, WIDTH=width,
                                 BLOCK=triton.next_power_of_2(width))
    return out_sum, out_norm


@triton.jit
def _corrected_max(logits, bias, maxima, logit_stride, logit_col_stride, bias_stride, bias_col_stride, chunks,
                   VOCAB: tl.constexpr, CHUNK: tl.constexpr):
    row, chunk = tl.program_id(0).to(tl.int64), tl.program_id(1)
    col = chunk * CHUNK + tl.arange(0, CHUNK)
    valid = col < VOCAB
    a = tl.load(logits + row * logit_stride + col * logit_col_stride, valid, other=0)
    b = tl.load(bias + row * bias_stride + col * bias_col_stride, valid, other=0).to(a.dtype)
    # Preserve both rounding points of `(logits + bias.to(logits.dtype)).argmax(-1)`.
    score = (a.to(tl.float32) + b.to(tl.float32)).to(a.dtype).to(tl.float32)
    bits = score.to(tl.uint32, bitcast=True)
    bits = tl.where(score == 0, 0, bits).to(tl.uint32)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    ordered = tl.where(score != score, 0xffffffff, ordered).to(tl.uint32)
    # Torch chooses the first column on ties, including when several columns are NaN.
    key = (ordered.to(tl.uint64) << 32) | (0xffffffff - col.to(tl.uint32)).to(tl.uint64)
    tl.store(maxima + row * chunks + chunk, tl.max(tl.where(valid, key, 0).to(tl.uint64), axis=0))


@triton.jit
def _winner_embedding(maxima, ids, table, tokens, embeddings, chunks, id_stride, RANK: tl.constexpr,
                      BLOCK: tl.constexpr, WIDTH: tl.constexpr, MAPPED: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.arange(0, BLOCK)
    best = tl.max(tl.load(maxima + row * chunks + chunk, chunk < chunks, other=0).to(tl.uint64), axis=0)
    token = (0xffffffff - best.to(tl.uint32)).to(tl.int64)
    if MAPPED:
        token = tl.load(ids + token * id_stride)
    tl.store(tokens + row, token)
    col = tl.arange(0, WIDTH)
    value = tl.load(table + token * RANK + col, col < RANK, other=0)
    tl.store(embeddings + row * RANK + col, value, col < RANK)


def corrected_argmax_embedding(logits, bias, table, ids=None):
    """First argmax of the rounded score sum and the corresponding vanilla Markov input for the next slot."""
    rows, vocab = logits.shape
    rank = table.shape[1]
    chunk = 1024
    chunks = triton.cdiv(vocab, chunk)
    maxima = torch.empty((rows, chunks), device=logits.device, dtype=torch.uint64)
    tokens = torch.empty(rows, device=logits.device, dtype=torch.long)
    embeddings = table.new_empty(rows, rank)
    _corrected_max[(rows, chunks)](logits, bias, maxima, *logits.stride(), *bias.stride(), chunks, vocab, chunk)
    _winner_embedding[(rows,)](maxima, ids if ids is not None else tokens, table, tokens, embeddings,
                               chunks, ids.stride(0) if ids is not None else 1, rank,
                               triton.next_power_of_2(chunks), triton.next_power_of_2(rank),
                               ids is not None)
    return tokens, embeddings


@triton.jit
def _argmax_pair(x, i, y, j):
    # torch.argmax picks the first NaN in preference to any finite or infinite value.
    x_nan, y_nan = x != x, y != y
    left = (x > y) | (x_nan & ~y_nan) | (((x == y) | (x_nan & y_nan)) & (i < j))
    return tl.where(left, x, y), tl.where(left, i, j)


@triton.jit
def _scaled_max(logits, scale, out_value, out_index, row_stride, chunks, VOCAB: tl.constexpr,
                CHUNK: tl.constexpr, SCALED: tl.constexpr, LOGIT_STRIDE: tl.constexpr, SCALE_STRIDE: tl.constexpr):
    row, chunk = tl.program_id(0).to(tl.int64), tl.program_id(1)
    columns = chunk * CHUNK + tl.arange(0, CHUNK)
    mask = columns < VOCAB
    x = tl.load(logits + row * row_stride + columns * LOGIT_STRIDE, mask=mask, other=float("-inf")).to(tl.float32)
    if SCALED:
        x = x * tl.load(scale + columns * SCALE_STRIDE, mask=mask, other=1.0)
    best, index = tl.reduce((x, columns), axis=0, combine_fn=_argmax_pair)
    tl.store(out_value + row * chunks + chunk, best)
    tl.store(out_index + row * chunks + chunk, index)


@triton.jit
def _first_max(value, index, out, chunks, CHUNKS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, CHUNKS)
    x = tl.load(value + row * chunks + columns, mask=columns < chunks, other=float("-inf"))
    ids = tl.load(index + row * chunks + columns, mask=columns < chunks, other=0x7fffffff)
    _, best = tl.reduce((x, ids), axis=0, combine_fn=_argmax_pair)
    tl.store(out + row, best)


def scaled_argmax(logits, scale=None, chunk=4096):
    """argmax over the last dimension of logits * scale (FP32 product), first index on ties.

    The same IDs as ``(logits.float() * scale).argmax(-1)`` without materialising the product.
    """
    rows, vocab = logits.shape
    chunks = triton.cdiv(vocab, chunk)
    value = torch.empty(rows, chunks, device=logits.device, dtype=torch.float32)
    index = torch.empty(rows, chunks, device=logits.device, dtype=torch.long)
    out = torch.empty(rows, device=logits.device, dtype=torch.long)
    _scaled_max[(rows, chunks)](logits, logits if scale is None else scale, value, index, logits.stride(0), chunks,
                                VOCAB=vocab, CHUNK=chunk, SCALED=scale is not None,
                                LOGIT_STRIDE=logits.stride(1), SCALE_STRIDE=1 if scale is None else scale.stride(0))
    _first_max[(rows,)](value, index, out, chunks, CHUNKS=triton.next_power_of_2(chunks))
    return out


@triton.jit
def _local_merge_attention(
    q,
    keys,
    values,
    gather,
    bounds,
    prefix_out,
    prefix_lse,
    out,
    key_stride,
    lse_stride,
    SCALE: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    KEYS: tl.constexpr,
):
    leaf = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    rows = tl.arange(0, ROWS)
    row_live = rows < BLOCK
    dims = tl.arange(0, HEAD_DIM)
    cell = (leaf * BLOCK + rows)[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + dims[None, :]
    query = tl.load(q + cell, mask=row_live[:, None], other=0)
    start = tl.load(bounds + leaf)
    slots = tl.arange(0, KEYS)
    live = slots < tl.load(bounds + leaf + 1) - start
    source = tl.load(gather + start + slots, mask=live, other=0)[:, None] * key_stride \
        + (head // GROUP) * HEAD_DIM + dims[None, :]
    key = tl.load(keys + source, mask=live[:, None], other=0)
    value = tl.load(values + source, mask=live[:, None], other=0)
    # FlashAttention's forward for one key block: FP32 scores, exp2 against the row maximum, the
    # weights rounded to the input type for the value product, FP32 accumulation, one division.
    scores = tl.where(live[None, :], tl.dot(query, tl.trans(key)), float("-inf"))
    peak = tl.max(scores, axis=1)
    weights = tl.exp2(scores * SCALE_LOG2 - peak[:, None] * SCALE_LOG2)
    total = tl.sum(weights, axis=1)
    local = tl.dot(weights.to(query.dtype), value) * (1.0 / total)[:, None]
    local = local.to(query.dtype).to(tl.float32)
    local_lse = peak * SCALE + tl.log(total)
    # merge_attn_states with the prefix attention of the same rows.
    lse = tl.load(prefix_lse + head * lse_stride + leaf * BLOCK + rows, mask=row_live, other=0.0)
    top = tl.maximum(lse, local_lse)
    prefix_weight, local_weight = tl.exp(lse - top), tl.exp(local_lse - top)
    norm = prefix_weight + local_weight
    prefix = tl.load(prefix_out + cell, mask=row_live[:, None], other=0).to(tl.float32)
    merged = prefix * (prefix_weight / norm)[:, None] + local * (local_weight / norm)[:, None]
    tl.store(out + cell, merged.to(query.dtype), mask=row_live[:, None])


def local_merge_attention(q, keys, values, gather, bounds, prefix_out, prefix_lse, block, limit):
    """Each leaf's block attends to its own keys, merged with its prefix attention, in one launch.

    ``q`` and ``prefix_out`` are [L * block, heads, head_dim], ``prefix_lse`` [heads, L * block];
    leaf i reads rows gather[bounds[i]:bounds[i + 1]] (between one and ``limit``) of
    ``keys``/``values`` [N, kv_heads, head_dim]. The arithmetic follows FlashAttention's one-block
    forward and merge_attn_states, so the result differs from those two kernels by FP32 rounding only.
    """
    rows, heads, head_dim = q.shape
    out = torch.empty_like(q)
    _local_merge_attention[(rows // block, heads)](
        q,
        keys,
        values,
        gather,
        bounds,
        prefix_out,
        prefix_lse,
        out,
        keys.stride(0),
        prefix_lse.stride(0),
        SCALE=head_dim**-0.5,
        SCALE_LOG2=head_dim**-0.5 * 1.4426950408889634,
        HEADS=heads,
        GROUP=heads // keys.shape[1],
        HEAD_DIM=head_dim,
        BLOCK=block,
        ROWS=max(16, triton.next_power_of_2(block)),
        KEYS=max(16, triton.next_power_of_2(limit)),
    )
    return out


@triton.jit
def _conv_row(x, kernels, base, row, slot, columns, mask, SIDE: tl.constexpr, TAPS: tl.constexpr,
              GROUP: tl.constexpr, WIDTH: tl.constexpr):
    """Row ``row`` of the grouped dynamic causal convolution, as FP32."""
    groups = WIDTH // GROUP
    delta = kernels + (row * 2 + SIDE) * TAPS * groups
    total = tl.zeros_like(columns).to(tl.float32)
    for tap in tl.static_range(TAPS):
        value = tl.load(x + (row - tap) * WIDTH + columns, mask=mask & (slot >= tap), other=0).to(tl.float32)
        coefficient = (tl.load(base + tap * WIDTH + columns, mask=mask, other=0).to(tl.float32)
                       + tl.load(delta + tap * groups + columns // GROUP, mask=mask, other=0).to(tl.float32))
        total += value * coefficient
    return total


@triton.jit
def _grouped_conv(x, kernels, base, slots, out, SIDE: tl.constexpr, TAPS: tl.constexpr, GROUP: tl.constexpr,
                  WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    mask = columns < WIDTH
    total = _conv_row(x, kernels, base, row, tl.load(slots + row), columns, mask, SIDE, TAPS, GROUP, WIDTH)
    tl.store(out + row * WIDTH + columns, total.to(out.dtype.element_ty), mask=mask)


def grouped_conv(x, kernels, base, slots, side, group):
    """DFlash-2's grouped dynamic causal convolution over the rows of draft blocks, in one launch.

    out[r, c] = sum over taps t <= slots[r] of x[r - t, c] * (base[t, c] + kernels[r, side, t, c // group]):
    ``x`` [R, width] holds the blocks row after row, ``slots`` [R] each row's place in its block, ``base``
    [taps, width] the static kernel and ``kernels`` [R, 2 * taps * (width // group)] the dynamic ones of the
    input (side 0) and output (side 1) convolutions. The sum is FP32 and rounded once.
    """
    rows, width = x.shape
    out = torch.empty_like(x)
    if rows:
        _grouped_conv[(rows,)](x, kernels, base, slots, out, SIDE=side, TAPS=base.shape[0], GROUP=group,
                               WIDTH=width, BLOCK=triton.next_power_of_2(width))
    return out


@triton.jit
def _grouped_conv_add_rms_norm(x, kernels, base, slots, residual, weight, out_sum, out_norm, eps,
                               TAPS: tl.constexpr, GROUP: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    mask = columns < WIDTH
    dtype = x.dtype.element_ty
    update = _conv_row(x, kernels, base, row, tl.load(slots + row), columns, mask, 1, TAPS, GROUP, WIDTH)
    # Rounded where the separate kernels round: the convolution's output, then the sum.
    y = (tl.load(residual + row * WIDTH + columns, mask=mask, other=0).to(tl.float32)
         + update.to(dtype).to(tl.float32)).to(dtype)
    tl.store(out_sum + row * WIDTH + columns, y, mask=mask)
    y = y.to(tl.float32)
    scale = tl.rsqrt(tl.sum(y * y, axis=0) / WIDTH + eps)
    w = tl.load(weight + columns, mask=mask, other=0).to(tl.float32)
    tl.store(out_norm + row * WIDTH + columns, (y * scale * w).to(dtype), mask=mask)


def grouped_conv_add_rms_norm(x, kernels, base, slots, group, residual, weight, eps):
    """``add_rms_norm(residual, grouped_conv(x, ..., side=1), weight, eps)`` in one launch, bitwise: the sum of
    a residual stream and a sublayer's convolved output, and that sum's RMS norm."""
    rows, width = x.shape
    out_sum, out_norm = torch.empty_like(x), torch.empty_like(x)
    if rows:
        _grouped_conv_add_rms_norm[(rows,)](x, kernels, base, slots, residual, weight, out_sum, out_norm, eps,
                                            TAPS=base.shape[0], GROUP=group, WIDTH=width,
                                            BLOCK=triton.next_power_of_2(width))
    return out_sum, out_norm


@triton.jit
def _candidate_walk(values, ids, projected, predecessor, successor, heads, out, slots, top, rank,
                    TOP: tl.constexpr, RANK: tl.constexpr):
    block = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, RANK)
    places = tl.arange(0, TOP)
    in_rank, in_top = columns < rank, places < top
    previous = tl.load(heads + block)
    for slot in range(slots):
        row = block * slots + slot
        context = (tl.load(predecessor + previous * rank + columns, mask=in_rank, other=0).to(tl.float32)
                   * tl.load(projected + row * rank + columns, mask=in_rank, other=0).to(tl.float32))
        candidates = tl.load(ids + row * top + places, mask=in_top, other=0)
        rows = tl.load(successor + candidates[:, None] * rank + columns[None, :],
                       mask=in_top[:, None] & in_rank[None, :], other=0).to(tl.float32)
        scores = (tl.load(values + row * top + places, mask=in_top, other=float("-inf")).to(tl.float32)
                  + tl.sum(rows * context[None, :], axis=1))
        previous = tl.load(ids + row * top + tl.argmax(scores, axis=0))
        tl.store(out + row, previous)


def candidate_walk(values, ids, projected, predecessor, successor, heads):
    """DFlash-2's candidate selector over ``heads.shape[0]`` blocks of the same length, in one launch.

    Per block, slot after slot: the token is the candidate ``ids[b, s, j]`` with the largest
    values[b, s, j] + sum_r predecessor[previous, r] * projected[b, s, r] * successor[ids[b, s, j], r], the
    first on ties, where ``previous`` is the block's ``heads`` token and then the token of the slot before.
    ``values`` and ``ids`` are [B, S, K], ``projected`` [B, S, rank]; scores are FP32. Returns the tokens [B, S].
    """
    blocks, slots, top = ids.shape
    rank = projected.shape[-1]
    out = torch.empty(blocks, slots, device=ids.device, dtype=torch.long)
    if blocks and slots:
        _candidate_walk[(blocks,)](values, ids, projected, predecessor, successor, heads, out, slots, top, rank,
                                   TOP=triton.next_power_of_2(top), RANK=triton.next_power_of_2(rank))
    return out
