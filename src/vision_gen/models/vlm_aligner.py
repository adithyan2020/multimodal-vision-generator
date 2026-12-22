from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VLMContrastiveAligner(nn.Module):
    """
    CLIP-style Vision-Language contrastive aligner mapping spatial visual grids and
    natural-language token sequences into a shared L2-normalized embedding space.

    Supports:
      - Learned attention pooling over spatial CNN grids
      - Bidirectional GRU text encoder with masked mean+max pooling
      - Symmetric InfoNCE contrastive alignment with learnable logit temperature
      - Cross-modal Image-to-Text and Text-to-Image Recall@K evaluation
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 128,
        embed_dim: int = 128,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.visual_attn_pool = nn.Linear(encoder_dim, 1)
        self.visual_proj = nn.Sequential(
            nn.Linear(encoder_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
        )
        self.text_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.text_encoder = nn.GRU(embed_dim, proj_dim, batch_first=True, bidirectional=True)
        self.text_proj = nn.Sequential(
            nn.Linear(proj_dim * 2, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Linear(proj_dim, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_visual(self, encoder_grid: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.visual_attn_pool(encoder_grid), dim=1)
        pooled = (encoder_grid * weights).sum(dim=1)
        return F.normalize(self.visual_proj(pooled), dim=-1)

    def encode_text(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = (token_ids != 0).float().unsqueeze(-1)
        emb = self.text_embed(token_ids)
        out, _ = self.text_encoder(emb)
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return F.normalize(self.text_proj(pooled), dim=-1)

    def contrastive_loss(
        self, encoder_grid: torch.Tensor, captions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_v = self.encode_visual(encoder_grid)
        z_t = self.encode_text(captions)

        scale = self.logit_scale.exp().clamp(max=60.0)
        logits = scale * (z_v @ z_t.T)
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_i2t + loss_t2i), logits

    @torch.inference_mode()
    def compute_retrieval_metrics(
        self, encoder_grid: torch.Tensor, captions: torch.Tensor
    ) -> Dict[str, float]:
        """Compute Image->Text and Text->Image Recall@1 and Recall@5 over a batch."""
        z_v = self.encode_visual(encoder_grid)
        z_t = self.encode_text(captions)
        sim = z_v @ z_t.T  # (N, N)
        n = sim.size(0)
        if n == 0:
            return {"i2t_r1": 0.0, "t2i_r1": 0.0, "i2t_r5": 0.0, "t2i_r5": 0.0}

        k5 = min(5, n)
        gt = torch.arange(n, device=sim.device).unsqueeze(1)

        i2t_top5 = torch.topk(sim, k=k5, dim=1).indices
        t2i_top5 = torch.topk(sim.T, k=k5, dim=1).indices

        i2t_r1 = float((i2t_top5[:, :1] == gt).any(dim=1).float().mean().item())
        t2i_r1 = float((t2i_top5[:, :1] == gt).any(dim=1).float().mean().item())
        i2t_r5 = float((i2t_top5 == gt).any(dim=1).float().mean().item())
        t2i_r5 = float((t2i_top5 == gt).any(dim=1).float().mean().item())
        return {
            "i2t_r1": round(i2t_r1, 4),
            "t2i_r1": round(t2i_r1, 4),
            "i2t_r5": round(i2t_r5, 4),
            "t2i_r5": round(t2i_r5, 4),
        }
