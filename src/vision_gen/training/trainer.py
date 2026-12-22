from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from vision_gen.config import TrainConfig
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator


class MultimodalTrainer:
    """
    GPU-accelerated training loop featuring:
      - cuDNN benchmark autotuning
      - Automatic Mixed Precision (AMP)
      - Joint loss: Cross-Entropy + Doubly-Stochastic Attention Regularization + InfoNCE
      - Gradient clipping and cosine learning-rate scheduling
    """

    def __init__(
        self,
        model: MultimodalVisionGenerator,
        cfg: TrainConfig,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cuda" and cfg.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True

        self.model = model.to(self.device)
        self.cfg = cfg
        self.criterion = nn.CrossEntropyLoss(ignore_index=model.cfg.pad_idx)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        amp_enabled = bool(cfg.use_amp and self.device.type == "cuda")
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    def _compute_loss(self, outputs: Dict[str, torch.Tensor], captions: torch.Tensor) -> torch.Tensor:
        logits = outputs["logits"]
        targets = captions[:, 1:]
        ce_loss = self.criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

        # Doubly-stochastic attention regularization encourages uniform visual coverage
        alphas = outputs["alphas"]
        att_reg = ((1.0 - alphas.sum(dim=1)) ** 2).mean()
        contrastive = outputs["contrastive_loss"]

        return (
            ce_loss
            + self.cfg.attention_reg_lambda * att_reg
            + self.cfg.contrastive_loss_weight * contrastive
        )

    def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        steps = 0

        for images, captions, _ in loader:
            images = images.to(self.device, non_blocking=True)
            captions = captions.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=self.device.type,
                enabled=(self.cfg.use_amp and self.device.type == "cuda"),
            ):
                outputs = self.model(images, captions)
                loss = self._compute_loss(outputs, captions)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item())
            steps += 1

        return {"train_loss": round(total_loss / max(1, steps), 4)}

    def fit(self, loader: DataLoader) -> List[Dict[str, float]]:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(1, self.cfg.epochs)
        )
        history: List[Dict[str, float]] = []
        for epoch in range(1, self.cfg.epochs + 1):
            metrics = self.train_epoch(loader)
            metrics["epoch"] = epoch
            metrics["lr"] = round(float(scheduler.get_last_lr()[0]), 6)
            scheduler.step()
            history.append(metrics)
        return history
