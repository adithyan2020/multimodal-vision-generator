from __future__ import annotations

import argparse
from torch.utils.data import DataLoader

from vision_gen.config import ModelConfig, TrainConfig
from vision_gen.data.dataset import SyntheticSceneDataset, collate_caption_batch
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.trainer import MultimodalTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Multimodal Vision Generator")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic scene benchmark")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    dataset = SyntheticSceneDataset(num_samples=64, image_size=64)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_caption_batch
    )
    model_cfg = ModelConfig(vocab_size=len(dataset.vocab), image_size=64)
    train_cfg = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)

    model = MultimodalVisionGenerator(model_cfg)
    trainer = MultimodalTrainer(model, train_cfg)
    history = trainer.fit(loader)
    for row in history:
        print(f"Epoch {row['epoch']:02d} | loss={row['train_loss']:.4f} | lr={row['lr']:.6f}")


if __name__ == "__main__":
    main()
