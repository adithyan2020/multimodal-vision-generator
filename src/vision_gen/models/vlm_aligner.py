from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VLMContrastiveAligner(nn.Module):
    """
    CLIP-style Vision-Language contrastive representation aligner.
    Projects spatial visual grids and caption token sequences into a shared
    L2-normalized multimodal embedding space trained with symmetric InfoNCE loss.
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 128,
        embed_dim: int = 128,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        self.visual_proj = nn.Sequential(
            nn.Linear(encoder_dim, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.text_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.text_encoder = nn.GRU(embed_dim, proj_dim, batch_first=True, bidirectional=True)
        self.text_proj = nn.Linear(proj_dim * 2, proj_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_visual(self, encoder_grid: torch.Tensor) -> torch.Tensor:
        pooled = encoder_grid.mean(dim=1)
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

        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = scale * (z_v @ z_t.T)
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        return 0.5 * (loss_i2t + loss_t2i), logits
