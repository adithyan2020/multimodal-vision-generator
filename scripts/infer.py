from __future__ import annotations

import argparse
import json
from torch.utils.data import DataLoader

from vision_gen.config import ModelConfig, TrainConfig
from vision_gen.data.dataset import ALL_CONCEPTS, ProceduralSceneDataset, collate_multimodal_batch
from vision_gen.inference.realtime_engine import RealTimeCaptionEngine
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.trainer import MultimodalTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Multimodal Scene Captioning Demo")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=3)
    parser.add_argument("--quick-train-epochs", type=int, default=4)
    args = parser.parse_args()

    ds = ProceduralSceneDataset(num_samples=64, image_size=48)
    loader = DataLoader(ds, batch_size=32, shuffle=True, collate_fn=collate_multimodal_batch)
    m_cfg = ModelConfig(
        vocab_size=len(ds.vocab),
        num_concepts=len(ALL_CONCEPTS),
        image_size=48,
        grid_size=5,
        encoder_dim=64,
        embed_dim=64,
        attention_dim=64,
        decoder_dim=128,
        vlm_proj_dim=64,
    )
    model = MultimodalVisionGenerator(m_cfg)
    if args.quick_train_epochs > 0:
        MultimodalTrainer(model, TrainConfig(epochs=args.quick_train_epochs, learning_rate=4e-3, use_amp=False)).fit(loader)

    engine = RealTimeCaptionEngine(model, ds.vocab)
    report = engine.describe_batch(ds.images[: args.num_frames], beam_width=args.beam_width)
    profile = engine.profile_stream(ds.images[: args.num_frames], beam_width=args.beam_width, warmup=1)
    print(json.dumps({"batch_output": report, "stream_profile": profile}, indent=2))


if __name__ == "__main__":
    main()
