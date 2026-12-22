from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import torch

from vision_gen.data.dataset import ALL_CONCEPTS
from vision_gen.data.transforms import compute_spatial_heatmap_grid
from vision_gen.data.vocabulary import CaptionVocabulary
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator


class RealTimeCaptionEngine:
    """
    Low-latency batched scene description engine using torch.inference_mode(),
    per-frame latency percentiles (p50/p95/p99), concept tag extraction, and
    token-level spatial attention heatmap localization.
    """

    def __init__(
        self,
        model: MultimodalVisionGenerator,
        vocab: CaptionVocabulary,
        device: Optional[torch.device] = None,
        use_fp16: bool = False,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.model = model.to(self.device).eval()
        self.vocab = vocab

    @torch.inference_mode()
    def describe_batch(
        self,
        images: torch.Tensor,
        beam_width: Optional[int] = None,
        include_attention_peaks: bool = True,
    ) -> Dict[str, object]:
        images = images.to(self.device, non_blocking=True)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_fp16):
            raw_preds = self.model.generate_captions(images, beam_width=beam_width)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        grid_size = self.model.cfg.grid_size
        predictions: List[Dict[str, object]] = []
        for idx, pred in enumerate(raw_preds):
            caption = self.vocab.decode(pred.token_ids)
            concepts = [
                ALL_CONCEPTS[c] for c in pred.predicted_concept_indices if c < len(ALL_CONCEPTS)
            ]

            token_focus: List[Dict[str, object]] = []
            if include_attention_peaks and pred.attention_maps:
                words = caption.split()
                for w, attn in zip(words[:6], pred.attention_maps[:6]):
                    r, c, peak = compute_spatial_heatmap_grid(
                        torch.tensor(attn, dtype=torch.float32), grid_size=grid_size
                    )
                    token_focus.append({"token": w, "grid_rc": [r, c], "peak_weight": peak})

            predictions.append(
                {
                    "frame_id": idx,
                    "caption": caption,
                    "lm_score": pred.lm_score,
                    "vlm_similarity": pred.vlm_similarity,
                    "combined_score": pred.combined_score,
                    "detected_concepts": concepts,
                    "spatial_focus": token_focus,
                }
            )

        fps = images.size(0) / max(elapsed_ms / 1000.0, 1e-6)
        return {
            "device": str(self.device),
            "precision": "fp16" if self.use_fp16 else "fp32",
            "batch_size": int(images.size(0)),
            "latency_ms": round(elapsed_ms, 2),
            "throughput_fps": round(fps, 2),
            "predictions": predictions,
        }

    @torch.inference_mode()
    def profile_stream(
        self, frames: torch.Tensor, beam_width: int = 3, warmup: int = 2
    ) -> Dict[str, float]:
        """Measure per-frame streaming p50 / p95 / p99 latency and steady-state FPS."""
        n = frames.size(0)
        for i in range(min(warmup, n)):
            self.describe_batch(frames[i : i + 1], beam_width=beam_width, include_attention_peaks=False)

        latencies: List[float] = []
        for i in range(n):
            res = self.describe_batch(frames[i : i + 1], beam_width=beam_width, include_attention_peaks=False)
            latencies.append(float(res["latency_ms"]))

        arr = np.array(latencies, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        return {
            "frames_profiled": n,
            "mean_ms": round(mean_ms, 2),
            "p50_ms": round(float(np.percentile(arr, 50)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "p99_ms": round(float(np.percentile(arr, 99)), 2),
            "steady_fps": round(1000.0 / max(mean_ms, 1e-6), 2),
        }
