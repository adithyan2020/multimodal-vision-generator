from __future__ import annotations

import argparse
from vision_gen.config import ModelConfig
from vision_gen.data.dataset import ALL_CONCEPTS
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator
from vision_gen.models.onnx_export import export_visual_encoder_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Visual Encoder to ONNX / TensorFlow SavedModel")
    parser.add_argument("--onnx-out", type=str, default="exports/cnn_encoder.onnx")
    parser.add_argument("--tf-dir", type=str, default="")
    args = parser.parse_args()

    model = MultimodalVisionGenerator(ModelConfig(vocab_size=128, num_concepts=len(ALL_CONCEPTS), image_size=64))
    onnx_path = export_visual_encoder_onnx(model, args.onnx_out, image_size=64)
    print(f"Exported ONNX visual encoder to {onnx_path}")

    if args.tf_dir:
        from vision_gen.models.tf_export import export_saved_model_and_tflite

        paths = export_saved_model_and_tflite(args.tf_dir, vocab_size=128)
        print("Exported TensorFlow artifacts:", paths)


if __name__ == "__main__":
    main()
