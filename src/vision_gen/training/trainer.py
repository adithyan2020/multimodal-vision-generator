from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from vision_gen.config import TrainConfig
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.losses import CompositeMultimodalLoss


class MultimodalTrainer:
    """
    Production PyTorch 2.x GPU-accelerated training engine with:
      - cuDNN kernel autotuning & TF32 matmul acceleration on Ampere/Ada/Blackwell GPUs
      - Optional channels_last (NHWC) memory layout and torch.compile graph fusion
      - Automatic Mixed Precision (AMP) + GradScaler + gradient accumulation
      - Linear warmup + cosine learning-rate decay
      - Curriculum scheduled sampling (teacher forcing -> autoregressive transition)
      - Best-checkpoint atomic saving
    """

    def __init__(
        self,
        model: MultimodalVisionGenerator,
        cfg: TrainConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        torch.manual_seed(cfg.seed)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == "cuda":
            if cfg.cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")

        self.cfg = cfg
        self.model = model.to(self.device)
        if cfg.use_channels_last and self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        if cfg.use_torch_compile and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        self.loss_fn = CompositeMultimodalLoss(
            pad_idx=model.cfg.pad_idx,
            label_smoothing=cfg.label_smoothing,
            attention_reg_lambda=cfg.attention_reg_lambda,
            contrastive_weight=cfg.contrastive_loss_weight,
            concept_weight=cfg.concept_loss_weight,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )

        self.amp_enabled = bool(cfg.use_amp and self.device.type == "cuda")
        if hasattr(torch.amp, "GradScaler"):
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)
        else:
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp_enabled)

    def _lr_for_epoch(self, epoch: int) -> float:
        if epoch <= self.cfg.warmup_epochs:
            return self.cfg.learning_rate * (epoch / max(1, self.cfg.warmup_epochs))
        progress = (epoch - self.cfg.warmup_epochs) / max(1, self.cfg.epochs - self.cfg.warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return self.cfg.learning_rate * (0.05 + 0.95 * cosine)

    def _sampling_prob_for_epoch(self, epoch: int) -> float:
        if self.cfg.epochs <= 1:
            return 0.0
        return self.cfg.scheduled_sampling_max * ((epoch - 1) / float(self.cfg.epochs - 1))

    def train_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        lr = self._lr_for_epoch(epoch)
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        ss_prob = self._sampling_prob_for_epoch(epoch)
        totals = {"loss": 0.0, "ce": 0.0, "att_reg": 0.0, "vlm": 0.0, "concept": 0.0}
        steps = 0
        accum = max(1, self.cfg.grad_accum_steps)
        self.optimizer.zero_grad(set_to_none=True)

        for step_idx, (images, captions, _, concepts) in enumerate(loader, start=1):
            images = images.to(self.device, non_blocking=True)
            if self.cfg.use_channels_last and self.device.type == "cuda":
                images = images.to(memory_format=torch.channels_last)
            captions = captions.to(self.device, non_blocking=True)
            concepts = concepts.to(self.device, non_blocking=True)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
                outputs = self.model(images, captions, scheduled_sampling_prob=ss_prob)
                bd = self.loss_fn(
                    outputs,
                    captions,
                    concepts,
                    use_attention_reg=self.model.cfg.use_spatial_attention,
                    use_vlm_loss=self.model.cfg.use_vlm_aligner,
                )
                scaled_loss = bd.total / float(accum)

            self.scaler.scale(scaled_loss).backward()

            if step_idx % accum == 0 or step_idx == len(loader):
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            totals["loss"] += float(bd.total.detach().item())
            totals["ce"] += bd.caption_ce
            totals["att_reg"] += bd.attention_reg
            totals["vlm"] += bd.contrastive_vlm
            totals["concept"] += bd.concept_bce
            steps += 1

        denom = max(1, steps)
        return {
            "epoch": epoch,
            "lr": round(lr, 6),
            "scheduled_sampling": round(ss_prob, 3),
            "train_loss": round(totals["loss"] / denom, 4),
            "caption_ce": round(totals["ce"] / denom, 4),
            "attention_reg": round(totals["att_reg"] / denom, 4),
            "contrastive_vlm": round(totals["vlm"] / denom, 4),
            "concept_bce": round(totals["concept"] / denom, 4),
        }

    @torch.inference_mode()
    def validate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0.0
        steps = 0
        for images, captions, _, concepts in loader:
            images = images.to(self.device, non_blocking=True)
            captions = captions.to(self.device, non_blocking=True)
            concepts = concepts.to(self.device, non_blocking=True)
            outputs = self.model(images, captions, scheduled_sampling_prob=0.0)
            bd = self.loss_fn(
                outputs,
                captions,
                concepts,
                use_attention_reg=self.model.cfg.use_spatial_attention,
                use_vlm_loss=self.model.cfg.use_vlm_aligner,
            )
            total_loss += float(bd.total.item())
            steps += 1
        return {"val_loss": round(total_loss / max(1, steps), 4)}

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        checkpoint_path: Optional[str | Path] = None,
    ) -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        best_metric = float("inf")

        for epoch in range(1, self.cfg.epochs + 1):
            row = self.train_epoch(train_loader, epoch)
            if val_loader is not None:
                val_stats = self.validate(val_loader)
                row.update(val_stats)
                score = val_stats["val_loss"]
            else:
                score = row["train_loss"]

            if checkpoint_path is not None and score < best_metric:
                best_metric = score
                ckpt = Path(checkpoint_path)
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp = ckpt.with_suffix(".tmp")
                torch.save({"model_state": self.model.state_dict(), "config": self.model.cfg.to_dict()}, tmp)
                tmp.replace(ckpt)

            history.append(row)
        return history
