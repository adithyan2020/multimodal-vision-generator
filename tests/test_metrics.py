import unittest
from vision_gen.evaluation.metrics import concept_precision_recall_f1, corpus_bleu4


class TestCaptionMetrics(unittest.TestCase):
    def test_exact_match_metrics(self) -> None:
        refs = ["a red car parked along a city street"]
        hyps = ["a red car parked along a city street"]
        self.assertAlmostEqual(corpus_bleu4(refs, hyps), 1.0, places=3)
        scores = concept_precision_recall_f1(refs, hyps)
        self.assertEqual(scores["f1"], 1.0)
        self.assertEqual(scores["precision"], 1.0)

    def test_partial_overlap_metrics(self) -> None:
        refs = ["a green park with tall trees"]
        hyps = ["a green park near water"]
        scores = concept_precision_recall_f1(refs, hyps)
        self.assertGreater(scores["f1"], 0.4)
        self.assertLess(scores["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
