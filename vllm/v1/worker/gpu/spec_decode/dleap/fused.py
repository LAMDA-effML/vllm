# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for DLeap's Conditional Refinement Layer (CRL) and
Null Candidate dynamic verification.

* ``_crl_prep_kernel`` (one program per refinement query): gathers the final backbone
  layer's pre-norm state ``h_k`` and predecessor table embedding ``W_e RMSNorm_e(E[a])``,
  computes ``r = h_k + e``, ``x1 = RMSNorm_1(r)``, and the query RoPE position.
* ``_crl_score_kernel`` (one program per query): computes the ``K`` candidate logits
  ``x . W_out[cand]`` directly from LM-head rows, and when ``NULL=True`` simultaneously
  computes ``delta = x . w_null`` for the Null Candidate probe.
* ``_crl_null_confidence_kernel`` (one program per drafted row): computes
  ``(1 - sigmoid(delta + beta_k)) * max softmax(S_k)`` from the walked predecessor's
  realized score row (never inspecting the token sampled at row ``k``, preserving exact
  lossless rejection sampling). Rows whose walked predecessor falls outside the top
  ``K_a`` candidates fall back to ``max softmax(S_k)``.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def _crl_prep_kernel(
    hidden_ptr,  # [R, N, 2D] bf16: [normed | pre-norm] rows; pre-norm half starts at D
    hidden_stride,  # row stride (elements) of the [R * N, 2D] view
    anchor_ptr,  # [R] int
    candidate_ptr,  # [R, N, K] int64
    sample_pos_ptr,  # [R * N] int64
    emb_ptr,  # [V, D] bf16: W_e RMSNorm_e(E)
    norm1_ptr,  # [D]
    x1_ptr,  # [R * Q, D] out
    r_ptr,  # [R * Q, D] out (residual stream)
    pos_ptr,  # [R * Q] out int64
    eps,
    num_rows: tl.constexpr,
    top_k: tl.constexpr,
    ka: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0)
    num_q: tl.constexpr = 1 + (num_rows - 1) * ka
    req = p // num_q
    q = p % num_q
    k = tl.where(q == 0, 0, 1 + (q - 1) // ka)
    j = tl.where(q == 0, 0, (q - 1) % ka)
    anchor = tl.load(anchor_ptr + req).to(tl.int64)
    previous = tl.load(
        candidate_ptr + (req * num_rows + tl.maximum(k - 1, 0)) * top_k + j
    )
    pred = tl.where(q == 0, anchor, previous)

    offs = tl.arange(0, BLOCK)
    m = offs < D
    h = tl.load(
        hidden_ptr + (req * num_rows + k).to(tl.int64) * hidden_stride + D + offs,
        mask=m,
        other=0.0,
    )
    e = tl.load(emb_ptr + pred * D + offs, mask=m, other=0.0)
    r = (h.to(tl.float32) + e.to(tl.float32)).to(tl.bfloat16)
    rf = r.to(tl.float32)
    inv = tl.rsqrt(tl.sum(rf * rf, axis=0) / D + eps)
    w = tl.load(norm1_ptr + offs, mask=m, other=0.0).to(tl.float32)
    x1 = (rf * inv).to(tl.bfloat16).to(tl.float32) * w
    tl.store(r_ptr + p.to(tl.int64) * D + offs, r, mask=m)
    tl.store(x1_ptr + p.to(tl.int64) * D + offs, x1.to(tl.bfloat16), mask=m)
    tl.store(pos_ptr + p, tl.load(sample_pos_ptr + req * num_rows + k))


@triton.jit
def _crl_score_kernel(
    x_ptr,  # [R * Q, D] bf16: normalized CRL output states
    candidate_ptr,  # [R, N, K] int64
    lm_ptr,  # [V, D] bf16
    table_ptr,  # [R, N, K, K] fp32, pre-filled with fallback backbone logits
    null_w_ptr,  # [D] fp32: Null Candidate probe weight (read only when NULL)
    delta_ptr,  # [R, N, ka] fp32 out: x . w_null per query (written only when NULL)
    num_rows: tl.constexpr,
    top_k: tl.constexpr,
    ka: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NULL: tl.constexpr,
):
    p = tl.program_id(0)
    num_q: tl.constexpr = 1 + (num_rows - 1) * ka
    req = p // num_q
    q = p % num_q
    k = tl.where(q == 0, 0, 1 + (q - 1) // ka)
    j = tl.where(q == 0, 0, (q - 1) % ka)
    b = tl.arange(0, top_k)
    cand = tl.load(candidate_ptr + (req * num_rows + k) * top_k + b)
    acc = tl.zeros((top_k,), dtype=tl.float32)
    dacc = tl.zeros((1,), dtype=tl.float32)
    for d0 in range(0, D, BLOCK_D):
        d = d0 + tl.arange(0, BLOCK_D)
        dm = d < D
        xv = tl.load(x_ptr + p.to(tl.int64) * D + d, mask=dm, other=0.0).to(tl.float32)
        w = tl.load(
            lm_ptr + cand[:, None] * D + d[None, :], mask=dm[None, :], other=0.0
        ).to(tl.float32)
        acc += tl.sum(w * xv[None, :], axis=1)
        if NULL:
            wn = tl.load(null_w_ptr + d, mask=dm, other=0.0).to(tl.float32)
            dacc += tl.sum(wn * xv, axis=0)
    if NULL:
        tl.store(delta_ptr + (req * num_rows + k) * ka + j + tl.arange(0, 1), dacc)
    base = ((req * num_rows + k) * top_k) * top_k
    if q == 0:
        for i in tl.static_range(top_k):
            tl.store(table_ptr + base + i * top_k + b, acc)
    else:
        tl.store(table_ptr + base + j * top_k + b, acc)


@triton.jit
def _crl_null_confidence_kernel(
    scores_ptr,  # [R, N, K] fp32: walked realized score rows
    candidate_ptr,  # [R, N, K] int64
    draft_ptr,  # [R, N] int64: drafted tokens
    delta_ptr,  # [R, N, ka] fp32: x . w_null per query
    beta_ptr,  # [N] fp32: per-position Null Candidate bias
    req_state_ptr,  # [R * N] int: request-state index (-1 for graph padding)
    conf_ptr,  # [max_num_reqs, N] fp32 out
    conf_stride,
    num_rows: tl.constexpr,
    top_k: tl.constexpr,
    ka: tl.constexpr,
):
    p = tl.program_id(0)
    req = p // num_rows
    k = p % num_rows
    state = tl.load(req_state_ptr + p)
    if state < 0:
        return
    b = tl.arange(0, top_k)
    s = tl.load(scores_ptr + p * top_k + b)
    z = s - tl.max(s, axis=0)
    conf = 1.0 / tl.sum(tl.exp(z), axis=0)

    prev_tok = tl.load(draft_ptr + req * num_rows + tl.maximum(k - 1, 0))
    prev_cand = tl.load(
        candidate_ptr + (req * num_rows + tl.maximum(k - 1, 0)) * top_k + b
    )
    hit = prev_cand == prev_tok
    idx = tl.sum(tl.where(hit, b, 0), axis=0)
    found = tl.sum(hit.to(tl.int32), axis=0) > 0
    has_query = (k == 0) | (found & (idx < ka))
    slot = tl.minimum(tl.where(k == 0, 0, idx), ka - 1)
    delta = tl.load(delta_ptr + (req * num_rows + k) * ka + slot) + tl.load(
        beta_ptr + k
    )
    recall = 1.0 - 1.0 / (1.0 + tl.exp(-delta))
    conf = tl.where(has_query, conf * recall, conf)
    tl.store(conf_ptr + req * conf_stride + k, conf)
