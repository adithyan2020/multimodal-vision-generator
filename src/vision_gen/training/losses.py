from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    caption_ce: float
    attention_reg: float
    contrastive_vlm: float
    concept_bce: float


class CompositeMultimodalLoss(nn.Module):
    """
    Joint objective combining:
      1. Label-smoothed autoregressive Cross-Entropy loss over caption tokens
      2. Doubly-stochastic spatial attention regularization (Xu et al.)
      3. Symmetric InfoNCE Vision-Language contrastive alignment loss
      4. Auxiliary multi-label Binary Cross-Entropy over visual scene concepts
    """

    def __init__(
        self,
        pad_idx: int = 0,
        label_smoothing: float = 0.05,
        attention_reg_lambda: float = 0.8,
        contrastive_weight: float = 0.35,
        concept_weight: float = 0.30,
    ) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=label_smoothing)
        self.bce = nn.BCEWithLogitsLoss()
        self.attention_reg_lambda = attention_reg_lambda
        self.contrastive_weight = contrastive_weight
        self.concept_weight = concept_weight

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        captions: torch.Tensor,
        concept_targets: torch.Tensor,
        use_attention_reg: bool = True,
        use_vlm_loss: bool = True,
    ) -> LossBreakdown:
        logits = outputs["logits"]
        targets = captions[:, 1:]
        ce_loss = self.ce(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        if use_attention_reg:
            alphas = outputs["alphas"]
            att_reg = ((1.0 - alphas.sum(dim=1)) ** 2).mean()
        else:
            att_reg = torch.tensor(0.0, device=logits.device)

        vlm_loss = outputs["contrastive_loss"] if use_vlm_loss else torch.tensor(0.0, device=logits.device)
        concept_loss = self.bce(outputs["concept_logits"], concept_targets)

        total = (
            ce_loss
            + self.attention_reg_lambda * att_reg
            + self.contrastive_weight * vlm_loss
            + self.concept_weight * concept_loss
        )
        return LossBreakdown(
            total=total,
            caption_ce=float(ce_loss.detach().item()),
            attention_reg=float(att_reg.detach().item()),
            contrastive_vlm=float(vlm_loss.detach().item()),
            concept_bce=float(concept_loss.detach().item()),
        )
