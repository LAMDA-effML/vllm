# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DLeap (DFlash + Conditional Refinement Layer) draft model for Qwen3 / Qwen3.8.

DLeap augments a parallel recall backbone (optionally with 2-tap grouped depthwise
convolutions via ``dflash_config.conv_kernel_size``) with a single-pass Conditional
Refinement Layer (CRL) and an optional embedded Null Candidate probe for
concurrency-aware dynamic verification.

For each draft position ``k = 1..N`` and predecessor candidate ``a`` (anchor token for
``k = 1``; top-``crl_pred_topk`` candidates of position ``k - 1`` for ``k >= 2``):

    r   = h_k + W_e RMSNorm_e(E_in[a])
    r'  = r + o_proj(Attn(RoPE_{p_k}(q_norm(q_proj(RMSNorm_1(r)))), K^(L), V^(L)))
    r'' = r' + SwiGLU(RMSNorm_2(r'))
    S_k(a, b) = final_norm(r'') . W_out[b],     b in C_k (top-K candidates)

The refinement queries attend read-only over the final backbone layer's cached KV
without writing to the KV cache. When ``dflash_config.crl_null_probe`` is enabled, the
checkpoint also embeds ``null_probe.weight`` (``w_null``) and ``null_probe.bias``
(``beta``) to estimate out-of-pool recall-miss probabilities for dynamic verification.
"""

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.v1.worker.gpu.spec_decode.dleap.config import DLeapSpeculatorConfig

from .qwen3_dflash import DFlashQwen3ForCausalLM, DFlashQwen3Model
from .qwen3_dflash2 import DFlash2Qwen3DecoderLayer


class CRLayer(nn.Module):
    """Conditional Refinement Layer (CRL) attached after the final backbone layer.

    After the target token embedding is shared with the drafter,
    ``build_inference_buffers`` pre-tabulates ``emb_table[a] = W_e RMSNorm_e(E_in[a])``
    across the vocabulary and merges ``gate_proj`` / ``up_proj`` into a single weight
    matrix for fused SwiGLU execution.
    """

    def __init__(self, config, draft_config: dict) -> None:
        super().__init__()
        d = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", None) or d // self.num_heads
        eps = config.rms_norm_eps
        hidden = int(draft_config["crl_mlp_hidden"])
        self.pred_topk = int(draft_config["crl_pred_topk"])

        self.w_e = nn.Linear(d, d, bias=False)
        self.norm_e = RMSNorm(d, eps=eps)
        self.norm1 = RMSNorm(d, eps=eps)
        self.q_proj = nn.Linear(d, self.num_heads * self.head_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, d, bias=False)
        self.norm2 = RMSNorm(d, eps=eps)
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)
        self.act = SiluAndMul()

        self.emb_table: torch.Tensor | None = None
        self.gate_up_weight: torch.Tensor | None = None

    @torch.no_grad()
    def build_inference_buffers(
        self, embed_weight: torch.Tensor, chunk: int = 8192
    ) -> None:
        vocab, d = embed_weight.shape
        table = torch.empty(
            vocab, d, dtype=embed_weight.dtype, device=embed_weight.device
        )
        for c0 in range(0, vocab, chunk):
            table[c0 : c0 + chunk] = self.w_e(
                self.norm_e(embed_weight[c0 : c0 + chunk])
            )
        self.emb_table = table
        hidden = self.gate_proj.out_features
        merged = torch.cat(
            (self.gate_proj.weight.data, self.up_proj.weight.data), dim=0
        )
        self.gate_up_weight = merged
        self.gate_proj.weight.data = merged[:hidden]
        self.up_proj.weight.data = merged[hidden:]

    def forward(
        self, h: torch.Tensor, pred_ids: torch.Tensor, rope, attend
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.emb_table is not None and self.gate_up_weight is not None
        x1, r = self.norm1(h, self.emb_table[pred_ids])
        q = self.q_proj(x1)
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).reshape(q.shape)
        rope(q)
        o = attend(q.view(-1, self.num_heads, self.head_dim))
        x2, r = self.norm2(self.o_proj(o.reshape(o.shape[0], -1)), r)
        return self.down_proj(self.act(F.linear(x2, self.gate_up_weight))), r


class _NormWithPre(RMSNorm):
    """Final RMSNorm returning ``[norm(x + residual) | x + residual]``.

    CRL consumes the final backbone layer's pre-norm hidden state ``h_k = x + residual``;
    concatenating it alongside the normalized state keeps the compiled backbone a
    single-tensor CUDA-graph output.
    """

    def forward(self, x: torch.Tensor, residual: torch.Tensor):  # type: ignore[override]
        pre = x + residual
        out, res = super().forward(x, residual)
        return torch.cat([out, pre], dim=-1), res


class DLeapQwen3Model(DFlashQwen3Model):
    def __init__(
        self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix: str = ""
    ):
        spec = vllm_config.speculative_config
        assert spec is not None
        config = spec.draft_model_config.hf_config
        draft_config = config.dflash_config
        if int(draft_config.get("conv_kernel_size", 0) or 0) > 0:
            self.decoder_layer_cls = DFlash2Qwen3DecoderLayer
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        self.candidate_topk = int(draft_config.get("selector_top_k", 16))
        self.crl = CRLayer(config, draft_config)
        if self.crl.pred_topk > self.candidate_topk:
            raise ValueError("crl_pred_topk must not exceed selector_top_k.")
        self.norm = _NormWithPre(config.hidden_size, eps=config.rms_norm_eps)

        self.null_probe: nn.Module | None = None
        if bool(draft_config.get("crl_null_probe", False)):
            n_steps = int(
                draft_config.get(
                    "crl_null_probe_steps",
                    int(getattr(config, "block_size", 0) or 0) - 1,
                )
            )
            if n_steps < 1:
                raise ValueError(
                    f"crl_null_probe requires crl_null_probe_steps >= 1, got {n_steps}"
                )
            probe = nn.Module()
            probe.weight = nn.Parameter(torch.zeros(config.hidden_size))
            probe.bias = nn.Parameter(torch.zeros(n_steps))
            self.null_probe = probe


class DLeapQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    speculator_config_class = DLeapSpeculatorConfig
    model_cls = DLeapQwen3Model

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.draft_id_to_target_id is not None:
            raise ValueError("DLeapDraftModel requires the full target vocabulary.")
        self.candidate_logits_processor = LogitsProcessor(
            vllm_config.model_config.get_vocab_size()
        )

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return top-K candidate ids and logits from ``[normed | pre-norm]`` states."""
        hidden = hidden_states[..., : self.config.hidden_size]
        return self.candidate_logits_processor.get_top_k_tokens(
            self.lm_head, hidden, self.model.candidate_topk
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        last = self.config.num_hidden_layers - 1
        crl_prefix = f"layers.{last}.crl."
        crl_weights: list[tuple[str, torch.Tensor]] = []
        null_weights: list[tuple[str, torch.Tensor]] = []
        seen_crl: set[str] = set()
        seen_null: set[str] = set()

        def backbone_weights():
            for name, value in weights:
                bare = name.removeprefix("model.")
                if bare.startswith(crl_prefix):
                    sub = bare.removeprefix(crl_prefix)
                    crl_weights.append((sub, value))
                    seen_crl.add(sub)
                elif bare.startswith("null_probe."):
                    sub = bare.removeprefix("null_probe.")
                    null_weights.append((sub, value))
                    seen_null.add(sub)
                else:
                    yield name, value

        super().load_weights(backbone_weights())
        expected_crl = {n for n, _ in self.model.crl.named_parameters()}
        if seen_crl != expected_crl:
            raise ValueError(
                "CRL checkpoint coverage mismatch: "
                f"missing={sorted(expected_crl - seen_crl)}, "
                f"unexpected={sorted(seen_crl - expected_crl)}"
            )
        AutoWeightsLoader(self.model.crl).load_weights(crl_weights)

        if self.model.null_probe is not None:
            expected_null = {n for n, _ in self.model.null_probe.named_parameters()}
            if seen_null != expected_null:
                raise ValueError(
                    "Null probe checkpoint coverage mismatch: "
                    f"missing={sorted(expected_null - seen_null)}, "
                    f"unexpected={sorted(seen_null - expected_null)}"
                )
            AutoWeightsLoader(self.model.null_probe).load_weights(null_weights)
        elif seen_null:
            raise ValueError(
                "Unexpected null_probe weights without dflash_config.crl_null_probe: "
                f"{sorted(seen_null)}"
            )


EntryClass = DLeapQwen3ForCausalLM
