# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DLeap (DFlash + Conditional Refinement Layer & Null Candidate)."""

import pytest
import torch

from vllm.model_executor.models.registry import ModelRegistry
from vllm.v1.worker.gpu.spec_decode.dleap.config import DLeapSpeculatorConfig


def test_dleap_model_registered():
    assert "DLeapDraftModel" in ModelRegistry.get_supported_archs()
    assert DLeapSpeculatorConfig.speculator_class == (
        "vllm.v1.worker.gpu.spec_decode.dleap.speculator.DLeapSpeculator"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_crl_fused_kernels_match_reference():
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.spec_decode.dleap.fused import (
        _crl_null_confidence_kernel,
        _crl_prep_kernel,
        _crl_score_kernel,
    )

    torch.manual_seed(0)
    device = torch.device("cuda")
    num_reqs, steps, top_k, ka, d, vocab = 3, 7, 16, 4, 256, 512
    nq = 1 + (steps - 1) * ka
    total = num_reqs * nq
    eps = 1e-6

    hidden = torch.randn(num_reqs * steps, 2 * d, dtype=torch.bfloat16, device=device)
    anchor = torch.randint(0, vocab, (num_reqs,), dtype=torch.int32, device=device)
    cand = torch.randint(
        0, vocab, (num_reqs, steps, top_k), dtype=torch.int64, device=device
    )
    sample_pos = torch.arange(
        num_reqs * steps, dtype=torch.int64, device=device
    )
    emb_table = torch.randn(vocab, d, dtype=torch.bfloat16, device=device)
    norm1_w = torch.randn(d, dtype=torch.bfloat16, device=device)

    # 1. Prep kernel vs PyTorch reference
    x1 = torch.empty(total, d, dtype=torch.bfloat16, device=device)
    r = torch.empty_like(x1)
    pos = torch.empty(total, dtype=torch.int64, device=device)
    _crl_prep_kernel[(total,)](
        hidden,
        hidden.stride(0),
        anchor,
        cand,
        sample_pos,
        emb_table,
        norm1_w,
        x1,
        r,
        pos,
        eps,
        num_rows=steps,
        top_k=top_k,
        ka=ka,
        D=d,
        BLOCK=triton.next_power_of_2(d),
    )

    h_pre = hidden[:, d:].view(num_reqs, steps, d)
    for req in range(num_reqs):
        for q in range(nq):
            k = 0 if q == 0 else 1 + (q - 1) // ka
            j = 0 if q == 0 else (q - 1) % ka
            pred_tok = int(anchor[req]) if q == 0 else int(cand[req, k - 1, j])
            r_ref = (h_pre[req, k].float() + emb_table[pred_tok].float()).to(
                torch.bfloat16
            )
            rf = r_ref.float()
            x1_ref = (
                (rf * torch.rsqrt((rf * rf).mean() + eps)).to(torch.bfloat16).float()
                * norm1_w.float()
            ).to(torch.bfloat16)
            p = req * nq + q
            torch.testing.assert_close(r[p], r_ref, atol=0, rtol=0)
            torch.testing.assert_close(x1[p], x1_ref, atol=1e-2, rtol=1e-2)
            assert int(pos[p]) == int(sample_pos[req * steps + k])

    # 2. Score kernel with NULL=True vs PyTorch reference
    x_norm = torch.randn(total, d, dtype=torch.bfloat16, device=device)
    lm_w = torch.randn(vocab, d, dtype=torch.bfloat16, device=device)
    null_w = torch.randn(d, dtype=torch.float32, device=device)
    unary = torch.randn(num_reqs, steps, top_k, dtype=torch.float32, device=device)
    table = unary.unsqueeze(2).expand(-1, -1, top_k, -1).clone()
    delta = torch.zeros(num_reqs, steps, ka, dtype=torch.float32, device=device)

    _crl_score_kernel[(total,)](
        x_norm,
        cand,
        lm_w,
        table,
        null_w,
        delta,
        num_rows=steps,
        top_k=top_k,
        ka=ka,
        D=d,
        BLOCK_D=min(1024, triton.next_power_of_2(d)),
        NULL=True,
    )
    for req in range(num_reqs):
        for q in range(nq):
            k = 0 if q == 0 else 1 + (q - 1) // ka
            j = 0 if q == 0 else (q - 1) % ka
            p = req * nq + q
            xv = x_norm[p].float()
            ref_logits = lm_w[cand[req, k]].float() @ xv
            ref_delta = (null_w @ xv).item()
            torch.testing.assert_close(
                table[req, k, j], ref_logits, atol=1e-2, rtol=1e-2
            )
            assert abs(delta[req, k, j].item() - ref_delta) < 1e-2

    # 3. Null Candidate confidence kernel (in-range + fallback + padding)
    realized_scores = torch.randn(
        num_reqs, steps, top_k, dtype=torch.float32, device=device
    )
    # Pick draft tokens: mix of in-range (rank < ka) and fallback (rank >= ka)
    draft_tokens = torch.empty(num_reqs, steps, dtype=torch.int64, device=device)
    for req in range(num_reqs):
        for k in range(steps):
            rank = (k % 2) * (ka + 1)  # alternates 0 (in-range) and ka+1 (fallback)
            draft_tokens[req, k] = cand[req, k, rank]
    beta = torch.randn(steps, dtype=torch.float32, device=device)
    req_state = torch.arange(num_reqs, dtype=torch.int32, device=device).repeat_interleave(
        steps
    )
    req_state[(num_reqs - 1) * steps :] = -1  # last req is graph padding
    conf = torch.full((num_reqs, steps), -99.0, dtype=torch.float32, device=device)

    _crl_null_confidence_kernel[(num_reqs * steps,)](
        realized_scores,
        cand,
        draft_tokens,
        delta,
        beta,
        req_state,
        conf,
        conf.stride(0),
        num_rows=steps,
        top_k=top_k,
        ka=ka,
        num_warps=1,
    )
    for req in range(num_reqs - 1):
        for k in range(steps):
            max_p = torch.softmax(realized_scores[req, k], dim=-1).max().item()
            if k == 0:
                d_val = delta[req, 0, 0].item() + beta[0].item()
                expected = max_p * (1.0 - torch.sigmoid(torch.tensor(d_val)).item())
            else:
                prev_tok = draft_tokens[req, k - 1].item()
                matches = (cand[req, k - 1] == prev_tok).nonzero(as_tuple=True)[0]
                if len(matches) > 0 and int(matches[0]) < ka:
                    slot = int(matches[0])
                    d_val = delta[req, k, slot].item() + beta[k].item()
                    expected = max_p * (1.0 - torch.sigmoid(torch.tensor(d_val)).item())
                else:
                    expected = max_p
            assert abs(conf[req, k].item() - expected) < 1e-4
    # Padding row must remain untouched
    assert torch.all(conf[num_reqs - 1] == -99.0)
