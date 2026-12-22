from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from vision_gen.config import ModelConfig
from vision_gen.models.attention_lstm import AttentionLSTMDecoder
from vision_gen.models.cnn_encoder import MultiScaleSpatialCNNEncoder
from vision_gen.models.vlm_aligner import VLMContrastiveAligner


@dataclass(frozen=True)
class CaptionPrediction:
    token_ids: List[int]
    lm_score: float
    vlm_similarity: float
    combined_score: float
    predicted_concept_indices: List[int]
    attention_maps: List[List[float]]


class MultimodalVisionGenerator(nn.Module):
    """
    End-to-end multimodal real-time scene description model combining:
      1. Multi-scale SE-Residual FPN CNN visual encoder with 2D positional encodings
      2. Spatial-attention cuDNN LSTM decoder with beam search & repetition blocking
      3. Contrastive VLM embedding aligner for representation learning & beam reranking
      4. Auxiliary multi-label scene concept classifier improving precision and F1
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = MultiScaleSpatialCNNEncoder(
            encoder_dim=cfg.encoder_dim,
            grid_size=cfg.grid_size,
            use_se_fpn=cfg.use_se_fpn,
        )
        self.decoder = AttentionLSTMDecoder(
            vocab_size=cfg.vocab_size,
            encoder_dim=cfg.encoder_dim,
            embed_dim=cfg.embed_dim,
            attention_dim=cfg.attention_dim,
            decoder_dim=cfg.decoder_dim,
            dropout=cfg.dropout,
            use_spatial_attention=cfg.use_spatial_attention,
        )
        self.vlm_aligner = (
            VLMContrastiveAligner(
                vocab_size=cfg.vocab_size,
                encoder_dim=cfg.encoder_dim,
                embed_dim=cfg.embed_dim,
                proj_dim=cfg.vlm_proj_dim,
            )
            if cfg.use_vlm_aligner
            else None
        )
        self.concept_head = nn.Sequential(
            nn.Linear(cfg.encoder_dim, cfg.encoder_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.encoder_dim, cfg.num_concepts),
        )

    def forward(
        self,
        images: torch.Tensor,
        captions: torch.Tensor,
        scheduled_sampling_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        grid, global_feat = self.encoder(images)
        logits, alphas = self.decoder(
            grid, global_feat, captions, scheduled_sampling_prob=scheduled_sampling_prob
        )
        concept_logits = self.concept_head(global_feat)

        if self.vlm_aligner is not None:
            contrastive_loss, sim_logits = self.vlm_aligner.contrastive_loss(grid, captions)
        else:
            contrastive_loss = torch.tensor(0.0, device=images.device)
            sim_logits = torch.zeros(images.size(0), images.size(0), device=images.device)

        return {
            "logits": logits,
            "alphas": alphas,
            "concept_logits": concept_logits,
            "contrastive_loss": contrastive_loss,
            "similarity_logits": sim_logits,
            "encoder_grid": grid,
        }

    @torch.inference_mode()
    def generate_captions(
        self,
        images: torch.Tensor,
        beam_width: Optional[int] = None,
        concept_threshold: float = 0.5,
    ) -> List[CaptionPrediction]:
        self.eval()
        k = beam_width or self.cfg.beam_width
        grid, global_feat = self.encoder(images)
        concept_probs = torch.sigmoid(self.concept_head(global_feat))
        z_v = self.vlm_aligner.encode_visual(grid) if self.vlm_aligner is not None else None

        predictions: List[CaptionPrediction] = []
        for idx in range(images.size(0)):
            hyps = self.decoder.beam_search(
                grid[idx : idx + 1],
                global_feat[idx : idx + 1],
                bos_idx=self.cfg.bos_idx,
                eos_idx=self.cfg.eos_idx,
                beam_width=k,
                max_len=self.cfg.max_caption_len,
                length_penalty=self.cfg.length_penalty,
                no_repeat_ngram_size=self.cfg.no_repeat_ngram_size,
            )

            best_hyp = hyps[0]
            best_vlm = 0.0
            best_combined = -1e9

            for hyp in hyps:
                if z_v is not None and self.vlm_aligner is not None:
                    tok_t = torch.tensor([hyp.token_ids], dtype=torch.long, device=images.device)
                    z_t = self.vlm_aligner.encode_text(tok_t)
                    vlm_sim = float((z_v[idx : idx + 1] * z_t).sum().item())
                else:
                    vlm_sim = 0.0
                combined = hyp.normalized_score + self.cfg.vlm_rerank_weight * vlm_sim
                if combined > best_combined:
                    best_combined = combined
                    best_hyp = hyp
                    best_vlm = vlm_sim

            active_concepts = (
                (concept_probs[idx] >= concept_threshold).nonzero(as_tuple=False).flatten().tolist()
            )
            predictions.append(
                CaptionPrediction(
                    token_ids=best_hyp.token_ids,
                    lm_score=round(best_hyp.normalized_score, 4),
                    vlm_similarity=round(best_vlm, 4),
                    combined_score=round(best_combined, 4),
                    predicted_concept_indices=[int(c) for c in active_concepts],
                    attention_maps=best_hyp.attention_maps,
                )
            )
        return predictions
