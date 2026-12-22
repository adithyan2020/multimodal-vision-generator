from __future__ import annotations

import base64
import io
from typing import Dict

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from vision_gen.config import ModelConfig
from vision_gen.data.dataset import ALL_CONCEPTS, ProceduralSceneDataset
from vision_gen.inference.realtime_engine import RealTimeCaptionEngine
from vision_gen.models.multimodal_generator import MultimodalVisionGenerator

app = FastAPI(
    title="Multimodal Vision Generator Inference API",
    version="2.0.0",
    description="Real-time CNN + Spatial Attention LSTM + VLM scene description service.",
)

_seed_ds = ProceduralSceneDataset(num_samples=16, image_size=64)
_model = MultimodalVisionGenerator(
    ModelConfig(vocab_size=len(_seed_ds.vocab), num_concepts=len(ALL_CONCEPTS), image_size=64)
)
_engine = RealTimeCaptionEngine(_model, _seed_ds.vocab)


class DescribeImageRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded RGB image (PNG/JPEG)")
    beam_width: int = Field(default=3, ge=1, le=8)


@app.get("/health")
def health() -> Dict[str, object]:
    return {
        "status": "ok",
        "device": str(_engine.device),
        "vocab_size": len(_seed_ds.vocab),
        "concepts": len(ALL_CONCEPTS),
    }


@app.post("/describe")
def describe_image(payload: DescribeImageRequest) -> Dict[str, object]:
    try:
        from PIL import Image

        raw = base64.b64decode(payload.image_base64)
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((64, 64))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    return _engine.describe_batch(tensor, beam_width=payload.beam_width)
