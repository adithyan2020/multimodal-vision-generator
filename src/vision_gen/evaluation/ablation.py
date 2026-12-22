from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from vision_gen.config import ModelConfig, TrainConfig
from vision_gen.data.dataset import (
    ALL_CONCEPTS,
    ProceduralSceneDataset,
    collate_multimodal_batch,
)
from vision_gen.data.transforms import VisionTransformPipeline
from vision_gen.evaluation.metrics import evaluate_caption_suite
from vision_gen.inference.realtime_engine import RealTimeCaptionEngine
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.trainer import MultimodalTrainer


@dataclass(frozen=True)
class AblationVariantSpec:
    name: str
    use_se_fpn: bool
    use_spatial_attention: bool
    use_vlm_aligner: bool
    beam_width: int
    epochs: int


def run_ablation_benchmark(
    train_samples: int = 128,
    test_samples: int = 32,
    image_size: int = 48,
    epochs: int = 10,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """
    Train and evaluate three progressive multimodal architectures on held-out
    procedural visual scenes to quantify gains from SE-FPN, spatial attention,
    and VLM contrastive alignment + beam reranking.
    """
    train_tf = VisionTransformPipeline(image_size=image_size, training=True, hflip_prob=0.0, erasing_prob=0.12)
    train_ds = ProceduralSceneDataset(
        num_samples=train_samples, image_size=image_size, seed=seed, transform=train_tf
    )
    test_ds = ProceduralSceneDataset(
        num_samples=test_samples, image_size=image_size, vocab=train_ds.vocab, seed=seed + 999
    )
    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True, collate_fn=collate_multimodal_batch
    )

    variants = [
        AblationVariantSpec(
            name="Baseline CNN + Vanilla LSTM",
            use_se_fpn=False,
            use_spatial_attention=False,
            use_vlm_aligner=False,
            beam_width=1,
            epochs=epochs,
        ),
        AblationVariantSpec(
            name="+ SE-FPN CNN + Spatial Attention",
            use_se_fpn=True,
            use_spatial_attention=True,
            use_vlm_aligner=False,
            beam_width=2,
            epochs=epochs,
        ),
        AblationVariantSpec(
            name="+ VLM Contrastive Alignment & Beam Reranker (Full)",
            use_se_fpn=True,
            use_spatial_attention=True,
            use_vlm_aligner=True,
            beam_width=4,
            epochs=epochs,
        ),
    ]

    results: List[Dict[str, object]] = []
    for idx, spec in enumerate(variants):
        torch.manual_seed(seed + idx)
        m_cfg = ModelConfig(
            vocab_size=len(train_ds.vocab),
            num_concepts=len(ALL_CONCEPTS),
            image_size=image_size,
            grid_size=5,
            encoder_dim=64,
            embed_dim=64,
            attention_dim=64,
            decoder_dim=128,
            vlm_proj_dim=64,
            dropout=0.1,
            use_se_fpn=spec.use_se_fpn,
            use_spatial_attention=spec.use_spatial_attention,
            use_vlm_aligner=spec.use_vlm_aligner,
            max_caption_len=18,
            beam_width=spec.beam_width,
        )
        t_cfg = TrainConfig(
            epochs=spec.epochs,
            batch_size=32,
            learning_rate=3.2e-3,
            warmup_epochs=1,
            label_smoothing=0.02,
            scheduled_sampling_max=0.10,
            use_amp=False,
            seed=seed + idx,
        )

        model = MultimodalVisionGenerator(m_cfg)
        trainer = MultimodalTrainer(model, t_cfg)
        hist = trainer.fit(train_loader)

        engine = RealTimeCaptionEngine(model, train_ds.vocab)
        report = engine.describe_batch(test_ds.images, beam_width=spec.beam_width)
        hyps = [p["caption"] for p in report["predictions"]]
        metrics = evaluate_caption_suite(test_ds.captions, hyps)

        # Evaluate cross-modal retrieval when VLM aligner is active
        retrieval = {"i2t_r1": 0.0, "t2i_r1": 0.0, "i2t_r5": 0.0, "t2i_r5": 0.0}
        if model.vlm_aligner is not None:
            model.eval()
            with torch.inference_mode():
                # Test retrieval on the 8 unique scene archetypes
                n_ret = min(24, len(test_ds))
                uniq_imgs = test_ds.images[:n_ret].to(engine.device)
                uniq_caps = torch.stack([test_ds[i][1] for i in range(n_ret)], dim=0).to(engine.device)
                grid, _ = model.encoder(uniq_imgs)
                retrieval = model.vlm_aligner.compute_retrieval_metrics(grid, uniq_caps)

        results.append(
            {
                "variant": spec.name,
                "params": sum(p.numel() for p in model.parameters()),
                "final_train_loss": hist[-1]["train_loss"],
                "latency_ms_per_frame": round(float(report["latency_ms"]) / max(1, test_samples), 2),
                "throughput_fps": report["throughput_fps"],
                "metrics": metrics,
                "retrieval": retrieval,
            }
        )
    return results
