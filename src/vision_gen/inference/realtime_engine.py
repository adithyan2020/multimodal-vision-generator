from __future__ import annotations

import time
from typing import Dict, List

import torch

from vision_gen.data.vocabulary import CaptionVocabulary
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator


class RealTimeCaptionEngine:
    """Low-latency batched scene captioning engine with FPS telemetry."""

    def __init__(
        self,
        model: MultimodalVisionGenerator,
        vocab: CaptionVocabulary,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.vocab = vocab

    @torch.no_grad()
    def describe_batch(
        self, images: torch.Tensor, beam_width: int = 3
    ) -> Dict[str, object]:
        images = images.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        raw_preds = self.model.generate_captions(images, beam_width=beam_width)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        captions: List[Dict[str, object]] = []
        for idx, (tok_ids, score) in enumerate(raw_preds):
            captions.append(
                {
                    "frame_id": idx,
                    "caption": self.vocab.decode(tok_ids),
                    "reranked_score": score,
                }
            )

        fps = (images.size(0) / max(elapsed_ms / 1000.0, 1e-6))
        return {
            "device": str(self.device),
            "batch_size": images.size(0),
            "latency_ms": round(elapsed_ms, 2),
            "throughput_fps": round(fps, 2),
            "predictions": captions,
        }
