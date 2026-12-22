import tempfile
import unittest
from pathlib import Path
import torch

from vision_gen.data.dataset import ALL_CONCEPTS, ProceduralSceneDataset, collate_multimodal_batch
from vision_gen.data.transforms import VisionTransformPipeline
from vision_gen.data.vocabulary import CaptionVocabulary


class TestDataAndTransforms(unittest.TestCase):
    def test_vocabulary_roundtrip_and_serialization(self) -> None:
        vocab = CaptionVocabulary(min_freq=1).fit(["a red bus on a city avenue", "white sailboats on blue water"])
        ids = vocab.encode("a red bus on blue water", max_len=12)
        self.assertEqual(ids[0], vocab.stoi[vocab.BOS_TOKEN])
        self.assertEqual(ids[-1], vocab.stoi[vocab.EOS_TOKEN])
        self.assertEqual(vocab.decode(ids), "a red bus on blue water")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "vocab.json"
            vocab.save(p)
            loaded = CaptionVocabulary.load(p)
            self.assertEqual(loaded.stoi, vocab.stoi)

    def test_procedural_dataset_and_gpu_transforms(self) -> None:
        tf = VisionTransformPipeline(image_size=48, training=True, normalize=True)
        ds = ProceduralSceneDataset(num_samples=16, image_size=64, transform=tf)
        batch = collate_multimodal_batch([ds[i] for i in range(4)])
        images, captions, lengths, concepts = batch
        self.assertEqual(images.shape, (4, 3, 48, 48))
        self.assertEqual(captions.shape[0], 4)
        self.assertEqual(concepts.shape, (4, len(ALL_CONCEPTS)))
        self.assertTrue((lengths > 2).all())


if __name__ == "__main__":
    unittest.main()
