import unittest

from vision_gen.evaluation.ablation import run_ablation_benchmark
from vision_gen.evaluation.metrics import evaluate_caption_suite


class TestMetricsAndAblation(unittest.TestCase):
    def test_full_metric_suite_exact_and_partial(self) -> None:
        refs = ["a bright red bus traveling along a city avenue"]
        exact = evaluate_caption_suite(refs, refs)
        self.assertAlmostEqual(exact["bleu4"], 1.0, places=3)
        self.assertAlmostEqual(exact["rouge_l"], 1.0, places=3)
        self.assertAlmostEqual(exact["f1"], 1.0, places=3)
        self.assertGreater(exact["cider_d"], 9.5)

        partial = evaluate_caption_suite(refs, ["a red bus along a quiet street"])
        self.assertGreater(partial["f1"], 0.4)
        self.assertLess(partial["f1"], 1.0)
        self.assertLess(partial["rouge_l"], 1.0)

    def test_three_variant_ablation_runs_cleanly(self) -> None:
        rows = run_ablation_benchmark(train_samples=32, test_samples=8, image_size=48, epochs=4, seed=11)
        self.assertEqual(len(rows), 3)
        for r in rows:
            self.assertIn("bleu4", r["metrics"])
            self.assertIn("cider_d", r["metrics"])
            self.assertGreater(r["throughput_fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
