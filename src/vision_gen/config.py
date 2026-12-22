from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict


@dataclass
class ModelConfig:
    """Architecture hyperparameters for MultimodalVisionGenerator."""

    vocab_size: int = 2048
    num_concepts: int = 24
    image_size: int = 64
    grid_size: int = 7
    encoder_dim: int = 128
    embed_dim: int = 128
    attention_dim: int = 128
    decoder_dim: int = 256
    vlm_proj_dim: int = 128
    dropout: float = 0.2
    use_se_fpn: bool = True
    use_spatial_attention: bool = True
    use_vlm_aligner: bool = True
    max_caption_len: int = 24
    beam_width: int = 4
    vlm_rerank_weight: float = 0.45
    no_repeat_ngram_size: int = 2
    length_penalty: float = 0.7
    pad_idx: int = 0
    bos_idx: int = 1
    eos_idx: int = 2
    unk_idx: int = 3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class TrainConfig:
    """GPU-accelerated training hyperparameters."""

    epochs: int = 12
    batch_size: int = 32
    learning_rate: float = 1.5e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    grad_clip_norm: float = 5.0
    grad_accum_steps: int = 1
    label_smoothing: float = 0.05
    attention_reg_lambda: float = 0.8
    contrastive_loss_weight: float = 0.35
    concept_loss_weight: float = 0.30
    scheduled_sampling_max: float = 0.25
    use_amp: bool = True
    cudnn_benchmark: bool = True
    use_channels_last: bool = False
    use_torch_compile: bool = False
    seed: int = 42
