import tempfile
import unittest
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from vision_gen.config import ModelConfig, TrainConfig
from vision_gen.data.dataset import ALL_CONCEPTS, ProceduralSceneDataset, collate_multimodal_batch
from vision_gen.inference.realtime_engine import RealTimeCaptionEngine
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.trainer import MultimodalTrainer


class TestTrainingAndInference(unittest.TestCase):
    def test_training_loss_decreases_and_checkpoint_saves(self) -> None:
        torch.manual_seed(7)
        ds = ProceduralSceneDataset(num_samples=32, image_size=48)
        loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_multimodal_batch)
        cfg = ModelConfig(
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
        model = MultimodalVisionGenerator(cfg)
        trainer = MultimodalTrainer(
            model,
            TrainConfig(epochs=4, batch_size=16, learning_rate=5e-3, warmup_epochs=1, use_amp=False),
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "best.pt"
            hist = trainer.fit(loader, val_loader=loader, checkpoint_path=ckpt)
            self.assertEqual(len(hist), 4)
            self.assertLess(hist[-1]["train_loss"], hist[0]["train_loss"])
            self.assertTrue(ckpt.exists())

        engine = RealTimeCaptionEngine(model, ds.vocab)
        out = engine.describe_batch(ds.images[:3], beam_width=2)
        self.assertEqual(len(out["predictions"]), 3)
        self.assertGreater(out["throughput_fps"], 0.0)
        prof = engine.profile_stream(ds.images[:3], beam_width=2, warmup=1)
        self.assertGreater(prof["steady_fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
