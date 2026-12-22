from __future__ import annotations

import argparse
import json
from pathlib import Path

from vision_gen.evaluation.ablation import run_ablation_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-Variant Multimodal Architecture Ablation")
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--test-samples", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    rows = run_ablation_benchmark(
        train_samples=args.train_samples,
        test_samples=args.test_samples,
        image_size=args.image_size,
        epochs=args.epochs,
    )

    print(
        f"{'Architecture Variant':52s} | {'Acc':6s} | {'Prec':6s} | {'F1':6s} | "
        f"{'BLEU-4':6s} | {'ROUGE-L':7s} | {'CIDEr':6s} | {'FPS':6s}"
    )
    print("-" * 112)
    for r in rows:
        m = r["metrics"]
        print(
            f"{r['variant']:52s} | {m['accuracy']:6.3f} | {m['precision']:6.3f} | {m['f1']:6.3f} | "
            f"{m['bleu4']:6.3f} | {m['rouge_l']:7.3f} | {m['cider_d']:6.2f} | {r['throughput_fps']:6.1f}"
        )

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
