from __future__ import annotations

import argparse
import json

from vision_gen.config import ModelConfig
from vision_gen.data.dataset import SyntheticSceneDataset
from vision_gen.inference.realtime_engine import RealTimeCaptionEngine
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Multimodal Scene Description")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=3)
    args = parser.parse_args()

    dataset = SyntheticSceneDataset(num_samples=max(8, args.num_frames), image_size=64)
    model = MultimodalVisionGenerator(ModelConfig(vocab_size=len(dataset.vocab), image_size=64))
    engine = RealTimeCaptionEngine(model, dataset.vocab)
    report = engine.describe_batch(dataset.images[: args.num_frames], beam_width=args.beam_width)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
