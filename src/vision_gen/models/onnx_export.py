from __future__ import annotations

from pathlib import Path

import torch

from vision_gen.models.multimodal_generator import MultimodalVisionGenerator


def export_visual_encoder_onnx(
    model: MultimodalVisionGenerator,
    output_path: str | Path,
    image_size: int = 64,
    opset_version: int = 17,
) -> Path:
    """Export the SE-FPN CNN visual encoder to ONNX for TensorRT / ONNX Runtime serving."""
    model.eval().cpu()
    dummy = torch.randn(1, 3, image_size, image_size)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model.encoder,
        dummy,
        str(out),
        input_names=["images"],
        output_names=["spatial_grid", "global_feat"],
        dynamic_axes={"images": {0: "batch"}, "spatial_grid": {0: "batch"}, "global_feat": {0: "batch"}},
        opset_version=opset_version,
    )
    return out
