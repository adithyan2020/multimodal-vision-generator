import unittest
import torch

from vision_gen.config import ModelConfig
from vision_gen.data.dataset import ALL_CONCEPTS, ProceduralSceneDataset
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator


class TestModelsAndVLM(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.ds = ProceduralSceneDataset(num_samples=16, image_size=48)
        self.cfg = ModelConfig(
            vocab_size=len(self.ds.vocab),
            num_concepts=len(ALL_CONCEPTS),
            image_size=48,
            grid_size=5,
            encoder_dim=64,
            embed_dim=64,
            attention_dim=64,
            decoder_dim=128,
            vlm_proj_dim=64,
            max_caption_len=16,
        )
        self.model = MultimodalVisionGenerator(self.cfg)

    def test_forward_outputs_and_vlm_retrieval_metrics(self) -> None:
        imgs = self.ds.images[:8]
        caps = torch.stack([self.ds[i][1] for i in range(8)], dim=0)
        out = self.model(imgs, caps, scheduled_sampling_prob=0.15)
        self.assertEqual(out["logits"].shape, (8, caps.size(1) - 1, len(self.ds.vocab)))
        self.assertEqual(out["alphas"].shape, (8, caps.size(1) - 1, 25))
        self.assertEqual(out["concept_logits"].shape, (8, len(ALL_CONCEPTS)))
        self.assertGreater(float(out["contrastive_loss"].item()), 0.0)

        ret = self.model.vlm_aligner.compute_retrieval_metrics(out["encoder_grid"], caps)
        self.assertIn("i2t_r1", ret)
        self.assertIn("t2i_r5", ret)

    def test_beam_search_ngram_blocking_and_attention_capture(self) -> None:
        preds = self.model.generate_captions(self.ds.images[:2], beam_width=3)
        self.assertEqual(len(preds), 2)
        for p in preds:
            self.assertGreaterEqual(len(p.token_ids), 2)
            self.assertTrue(len(p.attention_maps) >= 1)


if __name__ == "__main__":
    unittest.main()
