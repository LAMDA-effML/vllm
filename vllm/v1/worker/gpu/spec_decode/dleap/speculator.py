# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculator for DLeap (DFlash + Conditional Refinement Layer).

Supports both fixed-length parallel drafting (``enable_adaptive_verification=False``)
and Null Candidate dynamic verification (``enable_adaptive_verification=True`` when
the checkpoint embeds ``null_probe.weight`` / ``null_probe.bias`` with
``dflash_config.crl_null_probe=true``). All draft-side operations have static tensor
shapes and execute inside the captured CUDA graph with zero host-device syncs.
"""

import dataclasses
from typing import Any

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.spec_decode.dleap.fused import (
    _crl_null_confidence_kernel,
    _crl_prep_kernel,
    _crl_score_kernel,
)
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

logger = init_logger(__name__)


class DLeapSpeculator(DFlash2Speculator):
    _speculator_name = "DLeap"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        self._crl_attn_metadata: dict[str, Any] | None = None
        self._null_w: torch.Tensor | None = None
        self._null_beta: torch.Tensor | None = None
        self._null_delta: torch.Tensor | None = None
        self._last_candidate_ids: torch.Tensor | None = None

    def load_draft_model(
        self,
        target_model: torch.nn.Module,
        target_attn_layer_names: set[str],
    ) -> torch.nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        model.model.crl.build_inference_buffers(model.model.embed_tokens.weight)

        embedded_probe = getattr(model.model, "null_probe", None)
        if self.enable_adaptive_verification and embedded_probe is not None:
            # Use the embedded Null Candidate probe directly inside the draft graph
            # instead of the generic online acceptance estimator.
            self.use_acceptance_estimator = False
            self._init_null_probe(embedded_probe)
        return model

    def _init_null_probe(self, embedded_probe: torch.nn.Module) -> None:
        w = embedded_probe.weight.detach().float()
        beta = embedded_probe.bias.detach().float()
        d = self.draft_model_config.hf_config.hidden_size
        if (
            w.shape != (d,)
            or beta.ndim != 1
            or beta.shape[0] < self.num_speculative_steps
        ):
            raise ValueError(
                f"Embedded null_probe shapes w={tuple(w.shape)}, beta={tuple(beta.shape)} "
                f"do not match hidden_size={d} and num_speculative_steps="
                f"{self.num_speculative_steps}."
            )
        if beta.shape[0] > self.num_speculative_steps:
            beta = beta[: self.num_speculative_steps].contiguous()
        self._null_w = w.to(self.device)
        self._null_beta = beta.to(self.device)
        ka = int(self.draft_model_config.hf_config.dflash_config["crl_pred_topk"])
        self._null_delta = torch.zeros(
            self.max_num_reqs,
            self.num_speculative_steps,
            ka,
            dtype=torch.float32,
            device=self.device,
        )
        logger.info(
            "%s: enabled Null Candidate dynamic verification from embedded model.null_probe",
            self._speculator_name,
        )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        self._crl_attn_metadata = attn_metadata
        model_output = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            self.sample_pos,
            self.sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.draft_tokens,
            self.draft_logits,
            self.use_fp64_gumbel,
            self.draft_watermarker,
        )
        if self.enable_adaptive_verification:
            if self._null_w is not None:
                self._predict_null_confidence(candidate_ids, num_reqs)
            else:
                num_sample = num_reqs * self.num_speculative_steps
                self._maybe_predict_acceptance(
                    self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                    self.sample_idx_mapping[:num_sample],
                    self.sample_col[:num_sample],
                )

    def _predict_null_confidence(
        self, candidate_ids: torch.Tensor, num_reqs: int
    ) -> None:
        if self._crl_attn_metadata is None:
            return
        assert self._null_delta is not None and self._null_beta is not None
        steps = self.num_speculative_steps
        ka = int(self.draft_model_config.hf_config.dflash_config["crl_pred_topk"])
        _crl_null_confidence_kernel[(num_reqs * steps,)](
            self.candidate_sampler.scores,
            candidate_ids.contiguous(),
            self.draft_tokens,
            self._null_delta,
            self._null_beta,
            self.sample_idx_mapping,
            self.draft_token_confidence_probs,
            self.draft_token_confidence_probs.stride(0),
            num_rows=steps,
            top_k=self.top_k,
            ka=ka,
            num_warps=1,
        )

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs, steps, k = candidate_ids.shape
        if self._crl_attn_metadata is None:
            # Dummy warmup / memory-profiling pass without attention metadata.
            return unary_logits.unsqueeze(2).expand(-1, -1, k, -1).contiguous()

        model = self.model.model
        crl = model.crl
        d = self.draft_model_config.hf_config.hidden_size
        ka = crl.pred_topk
        nq = 1 + (steps - 1) * ka
        total = num_reqs * nq
        device = hidden_states.device

        hidden = hidden_states.reshape(num_reqs * steps, 2 * d)
        anchor = self.input_buffers.input_ids[
            : num_reqs * self.num_query_per_req : self.num_query_per_req
        ].contiguous()
        sample_pos = self.sample_pos.contiguous()
        candidate_ids = candidate_ids.contiguous()

        x1 = torch.empty(total, d, dtype=hidden.dtype, device=device)
        r = torch.empty_like(x1)
        positions = torch.empty(total, dtype=self.sample_pos.dtype, device=device)
        _crl_prep_kernel[(total,)](
            hidden,
            hidden.stride(0),
            anchor,
            candidate_ids,
            sample_pos,
            crl.emb_table,
            crl.norm1.weight,
            x1,
            r,
            positions,
            crl.norm1.variance_epsilon,
            num_rows=steps,
            top_k=k,
            ka=ka,
            D=d,
            BLOCK=triton.next_power_of_2(d),
        )

        q = crl.q_proj(x1)
        qh = q.view(-1, crl.head_dim)
        qn = torch.empty_like(qh)
        ops.rms_norm(qn, qh, crl.q_norm.weight, crl.q_norm.variance_epsilon)
        q = qn.view(total, -1)
        cache = model._rope_cos_sin_cache
        if cache.dtype != q.dtype:
            cache = cache.to(dtype=q.dtype)
        ops.rotary_embedding(
            positions, q, None, model._rope_head_size, cache, model._rope_is_neox
        )

        layer = model.layers[-1].self_attn.attn
        metadata = self._crl_attn_metadata[layer.layer_name]
        refinement_metadata = dataclasses.replace(
            metadata,
            num_actual_tokens=total,
            max_query_len=nq,
            query_start_loc=torch.arange(
                num_reqs + 1, device=device, dtype=metadata.query_start_loc.dtype
            )
            * nq,
            scheduler_metadata=None,
            causal=False,
        )
        heads = q.view(total, -1, crl.head_dim)
        o = torch.empty_like(heads)
        layer.impl.forward(
            layer, heads, heads, heads, layer.kv_cache, refinement_metadata, o
        )

        x2 = crl.o_proj(o.view(total, -1))
        ops.fused_add_rms_norm(x2, r, crl.norm2.weight, crl.norm2.variance_epsilon)
        down = crl.down_proj(crl.act(F.linear(x2, crl.gate_up_weight)))
        ops.fused_add_rms_norm(down, r, model.norm.weight, model.norm.variance_epsilon)

        table = (
            unary_logits.view(num_reqs, steps, 1, k)
            .float()
            .expand(-1, -1, k, -1)
            .clone()
        )
        use_null = self._null_w is not None and self.enable_adaptive_verification
        if use_null:
            delta = torch.zeros(num_reqs, steps, ka, dtype=torch.float32, device=device)
        else:
            delta = table
        _crl_score_kernel[(total,)](
            down,
            candidate_ids,
            self.model.lm_head.weight,
            table,
            self._null_w if use_null else table,
            delta,
            num_rows=steps,
            top_k=k,
            ka=ka,
            D=d,
            BLOCK_D=min(1024, triton.next_power_of_2(d)),
            NULL=use_null,
        )
        if use_null:
            assert self._null_delta is not None
            self._null_delta[:num_reqs, :steps].copy_(delta)
        return table
