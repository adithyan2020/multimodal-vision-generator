from __future__ import annotations

import argparse
from torch.utils.data import DataLoader

from vision_gen.config import ModelConfig, TrainConfig
from vision_gen.data.dataset import SyntheticSceneDataset, collate_caption_batch
from vision_gen.evaluation.metrics import concept_precision_recall_f1, corpus_bleu4
from vision_gen.inference.realtime_engine import RealTimeCaptionEngine
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.trainer import MultimodalTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Vision Generator")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--beam-width", type=int, default=3)
    args = parser.parse_args()

    dataset = SyntheticSceneDataset(num_samples=32, image_size=64)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, collate_fn=collate_caption_batch)
    model = MultimodalVisionGenerator(ModelConfig(vocab_size=len(dataset.vocab), image_size=64))
    MultimodalTrainer(model, TrainConfig(epochs=2, batch_size=16)).fit(loader)

    engine = RealTimeCaptionEngine(model, dataset.vocab)
    eval_images = dataset.images[:8]
    out = engine.describe_batch(eval_images, beam_width=args.beam_width)
    hyps = [p["caption"] for p in out["predictions"]]
    refs = dataset.captions[:8]

    scores = concept_precision_recall_f1(refs, hyps)
    scores["bleu4"] = corpus_bleu4(refs, hyps)
    print(f"Device: {out['device']} | Latency: {out['latency_ms']} ms | FPS: {out['throughput_fps']}")
    print("Metrics:", scores)


if __name__ == "__main__":
    main()
