import unittest
import torch
from torch.utils.data import DataLoader

from vision_gen.config import ModelConfig, TrainConfig
from vision_gen.data.dataset import SyntheticSceneDataset, collate_caption_batch
from vision_gen.inference.realtime_engine import RealTimeCaptionEngine
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.training.trainer import MultimodalTrainer


class TestMultimodalVisionGenerator(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.dataset = SyntheticSceneDataset(num_samples=16, image_size=64)
        self.cfg = ModelConfig(
            vocab_size=len(self.dataset.vocab),
            image_size=64,
            encoder_dim=64,
            embed_dim=64,
            attention_dim=64,
            decoder_dim=128,
            vlm_proj_dim=64,
            max_caption_len=16,
        )
        self.model = MultimodalVisionGenerator(self.cfg)

    def test_forward_and_contrastive_shapes(self) -> None:
        loader = DataLoader(self.dataset, batch_size=4, collate_fn=collate_caption_batch)
        images, captions, _ = next(iter(loader))
        out = self.model(images, captions)
        self.assertEqual(out["logits"].shape, (4, captions.size(1) - 1, len(self.dataset.vocab)))
        self.assertEqual(out["alphas"].shape, (4, captions.size(1) - 1, 49))
        self.assertGreater(float(out["contrastive_loss"].item()), 0.0)

    def test_training_step_and_realtime_beam_reranking(self) -> None:
        loader = DataLoader(self.dataset, batch_size=8, collate_fn=collate_caption_batch)
        trainer = MultimodalTrainer(self.model, TrainConfig(epochs=1, batch_size=8, use_amp=False))
        history = trainer.fit(loader)
        self.assertEqual(len(history), 1)
        self.assertGreater(history[0]["train_loss"], 0.0)

        engine = RealTimeCaptionEngine(self.model, self.dataset.vocab)
        result = engine.describe_batch(self.dataset.images[:2], beam_width=2)
        self.assertEqual(len(result["predictions"]), 2)
        self.assertGreater(result["throughput_fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
