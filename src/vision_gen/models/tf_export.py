from __future__ import annotations

from pathlib import Path
from typing import Any


def build_tf_multimodal_captioner(
    vocab_size: int = 2048,
    num_concepts: int = 40,
    image_size: int = 224,
    embed_dim: int = 256,
    decoder_units: int = 512,
) -> Any:
    """
    TensorFlow 2 / Keras mirror of MultimodalVisionGenerator featuring:
      - Residual SE-CNN visual backbone
      - cuDNN-compatible LSTM sequence decoder with additive spatial cross-attention
      - Multi-label scene concept classifier head
      - Shared L2-normalized VLM projection head for edge & TensorRT/TFLite deployment
    """
    import tensorflow as tf  # type: ignore

    def res_se_block(x: Any, filters: int, stride: int = 1) -> Any:
        shortcut = x
        y = tf.keras.layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
        y = tf.keras.layers.BatchNormalization()(y)
        y = tf.keras.layers.Activation("swish")(y)
        y = tf.keras.layers.Conv2D(filters, 3, strides=1, padding="same", use_bias=False)(y)
        y = tf.keras.layers.BatchNormalization()(y)

        se = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(y)
        se = tf.keras.layers.Conv2D(max(8, filters // 4), 1, activation="swish")(se)
        se = tf.keras.layers.Conv2D(filters, 1, activation="sigmoid")(se)
        y = tf.keras.layers.Multiply()([y, se])

        if stride != 1 or x.shape[-1] != filters:
            shortcut = tf.keras.layers.Conv2D(filters, 1, strides=stride, use_bias=False)(x)
            shortcut = tf.keras.layers.BatchNormalization()(shortcut)
        return tf.keras.layers.Activation("swish")(tf.keras.layers.Add()([y, shortcut]))

    image_in = tf.keras.Input(shape=(image_size, image_size, 3), name="image_input")
    caption_in = tf.keras.Input(shape=(None,), dtype="int32", name="caption_input")

    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(image_in)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("swish")(x)
    x = res_se_block(x, 64, stride=2)
    x = res_se_block(x, 128, stride=2)
    x = res_se_block(x, embed_dim, stride=2)

    visual_grid = tf.keras.layers.Reshape((-1, embed_dim), name="spatial_grid")(x)
    global_vis = tf.keras.layers.GlobalAveragePooling2D(name="global_visual")(x)

    # cuDNN-accelerated LSTM decoder with spatial additive attention
    tok_emb = tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=False)(caption_in)
    lstm_seq = tf.keras.layers.LSTM(decoder_units, return_sequences=True, name="cudnn_lstm")(tok_emb)
    vis_proj = tf.keras.layers.Dense(decoder_units)(visual_grid)
    ctx = tf.keras.layers.AdditiveAttention(name="spatial_attention")([lstm_seq, vis_proj])
    fused = tf.keras.layers.Concatenate()([lstm_seq, ctx])
    caption_logits = tf.keras.layers.Dense(vocab_size, name="caption_logits")(fused)

    concept_logits = tf.keras.layers.Dense(num_concepts, name="concept_logits")(global_vis)
    vlm_emb = tf.keras.layers.Dense(embed_dim, name="vlm_visual_proj")(global_vis)
    vlm_emb = tf.keras.layers.UnitNormalization(axis=-1, name="vlm_visual_norm")(vlm_emb)

    return tf.keras.Model(
        inputs=[image_in, caption_in],
        outputs={
            "caption_logits": caption_logits,
            "concept_logits": concept_logits,
            "vlm_embedding": vlm_emb,
        },
        name="tf_multimodal_vision_generator",
    )


def export_saved_model_and_tflite(
    output_dir: str | Path, vocab_size: int = 2048, quantize_fp16: bool = True
) -> dict[str, str]:
    import tensorflow as tf  # type: ignore

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = build_tf_multimodal_captioner(vocab_size=vocab_size)
    saved_dir = out / "saved_model"
    model.save(saved_dir)

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if quantize_fp16:
        converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()
    tflite_path = out / ("model_fp16.tflite" if quantize_fp16 else "model_int8.tflite")
    tflite_path.write_bytes(tflite_bytes)
    return {"saved_model": str(saved_dir), "tflite": str(tflite_path)}
