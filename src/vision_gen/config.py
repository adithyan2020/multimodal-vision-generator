from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 2048
    image_size: int = 64
    encoder_dim: int = 128
    embed_dim: int = 128
    attention_dim: int = 128
    decoder_dim: int = 256
    vlm_proj_dim: int = 128
    dropout: float = 0.2
    max_caption_len: int = 24
    beam_width: int = 3
    vlm_rerank_weight: float = 0.35
    pad_idx: int = 0
    bos_idx: int = 1
    eos_idx: int = 2
    unk_idx: int = 3


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 5.0
    attention_reg_lambda: float = 1.0
    contrastive_loss_weight: float = 0.25
    use_amp: bool = True
    cudnn_benchmark: bool = True
    seed: int = 42
