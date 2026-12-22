from __future__ import annotations

import argparse
from torch.utils.data import DataLoader

from vision_gen.config import ModelConfig, TrainConfig
from vision_gen.data.dataset import ALL_CONCEPTS, ProceduralSceneDataset, collate_multimodal_batch
from vision_gen.data.transforms import VisionTransformPipeline
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.trainer import MultimodalTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multimodal Vision Generator")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--samples", type=int, default=160)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    args = parser.parse_args()

    train_ds = ProceduralSceneDataset(
        num_samples=args.samples,
        image_size=args.image_size,
        transform=VisionTransformPipeline(image_size=args.image_size, training=True),
    )
    val_ds = ProceduralSceneDataset(
        num_samples=32, image_size=args.image_size, vocab=train_ds.vocab, seed=999
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_multimodal_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_multimodal_batch)

    m_cfg = ModelConfig(
        vocab_size=len(train_ds.vocab),
        num_concepts=len(ALL_CONCEPTS),
        image_size=args.image_size,
        encoder_dim=64,
        embed_dim=64,
        attention_dim=64,
        decoder_dim=128,
        vlm_proj_dim=64,
    )
    t_cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size, learning_rate=3e-3)

    model = MultimodalVisionGenerator(m_cfg)
    trainer = MultimodalTrainer(model, t_cfg)
    history = trainer.fit(train_loader, val_loader=val_loader, checkpoint_path=args.checkpoint)

    for row in history:
        print(
            f"Epoch {row['epoch']:02d} | train={row['train_loss']:.4f} | val={row['val_loss']:.4f} | "
            f"ce={row['caption_ce']:.4f} | vlm={row['contrastive_vlm']:.4f} | concept={row['concept_bce']:.4f}"
        )


if __name__ == "__main__":
    main()
