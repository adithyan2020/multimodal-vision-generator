from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from vision_gen.config import ModelConfig
from vision_gen.models.attention_lstm import AttentionLSTMDecoder
from vision_gen.models.cnn_encoder import SpatialCNNEncoder
from vision_gen.models.vlm_aligner import VLMContrastiveAligner


class MultimodalVisionGenerator(nn.Module):
    """
    End-to-end multimodal scene description architecture combining:
      1. Spatial CNN visual encoder (cuDNN-accelerated residual stages)
      2. Spatial attention LSTM caption decoder
      3. Contrastive VLM embedding aligner for joint representation learning
         and beam-search candidate reranking
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = SpatialCNNEncoder(encoder_dim=cfg.encoder_dim, grid_size=7)
        self.decoder = AttentionLSTMDecoder(
            vocab_size=cfg.vocab_size,
            encoder_dim=cfg.encoder_dim,
            embed_dim=cfg.embed_dim,
            attention_dim=cfg.attention_dim,
            decoder_dim=cfg.decoder_dim,
            dropout=cfg.dropout,
        )
        self.vlm_aligner = VLMContrastiveAligner(
            vocab_size=cfg.vocab_size,
            encoder_dim=cfg.encoder_dim,
            embed_dim=cfg.embed_dim,
            proj_dim=cfg.vlm_proj_dim,
        )

    def forward(
        self, images: torch.Tensor, captions: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        grid = self.encoder(images)
        logits, alphas = self.decoder(grid, captions)
        contrastive_loss, sim_logits = self.vlm_aligner.contrastive_loss(grid, captions)
        return {
            "logits": logits,
            "alphas": alphas,
            "contrastive_loss": contrastive_loss,
            "similarity_logits": sim_logits,
        }

    @torch.no_grad()
    def generate_captions(
        self, images: torch.Tensor, beam_width: int | None = None
    ) -> List[Tuple[List[int], float]]:
        """Generate VLM-reranked scene captions for a batch of images."""
        self.eval()
        k = beam_width or self.cfg.beam_width
        grid = self.encoder(images)
        z_v = self.vlm_aligner.encode_visual(grid)

        outputs: List[Tuple[List[int], float]] = []
        for idx in range(images.size(0)):
            candidates = self.decoder.beam_search(
                grid[idx : idx + 1],
                bos_idx=self.cfg.bos_idx,
                eos_idx=self.cfg.eos_idx,
                beam_width=k,
                max_len=self.cfg.max_caption_len,
            )
            best_seq = candidates[0][0]
            best_score = -1e9
            for seq, lm_score in candidates:
                tok_tensor = torch.tensor([seq], dtype=torch.long, device=images.device)
                z_t = self.vlm_aligner.encode_text(tok_tensor)
                cos_sim = float((z_v[idx : idx + 1] * z_t).sum().item())
                combined = lm_score + self.cfg.vlm_rerank_weight * cos_sim
                if combined > best_score:
                    best_score = combined
                    best_seq = seq
            outputs.append((best_seq, round(best_score, 4)))
        return outputs
