from __future__ import annotations

from pathlib import Path
from typing import Any


def build_tf_captioner(
    vocab_size: int = 2048,
    image_size: int = 224,
    embed_dim: int = 256,
    decoder_units: int = 512,
) -> Any:
    """
    TensorFlow/Keras counterpart using MobileNetV2/CNN visual features,
    AdditiveAttention, and cuDNN-accelerated LSTM layers for deployment export.
    """
    import tensorflow as tf  # type: ignore

    image_in = tf.keras.Input(shape=(image_size, image_size, 3), name="image_input")
    caption_in = tf.keras.Input(shape=(None,), dtype="int32", name="caption_input")

    # Lightweight CNN feature backbone
    x = tf.keras.layers.Conv2D(64, 3, strides=2, padding="same", activation="swish")(image_in)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(128, 3, strides=2, padding="same", activation="swish")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Conv2D(embed_dim, 3, strides=2, padding="same", activation="swish")(x)
    visual_seq = tf.keras.layers.Reshape((-1, embed_dim), name="spatial_grid")(x)

    # cuDNN-compatible LSTM sequence decoder with additive cross-attention
    tok_emb = tf.keras.layers.Embedding(vocab_size, embed_dim, mask_zero=False)(caption_in)
    lstm_out = tf.keras.layers.LSTM(decoder_units, return_sequences=True)(tok_emb)
    vis_proj = tf.keras.layers.Dense(decoder_units)(visual_seq)
    ctx = tf.keras.layers.AdditiveAttention(name="spatial_attention")([lstm_out, vis_proj])
    fused = tf.keras.layers.Concatenate()([lstm_out, ctx])
    logits = tf.keras.layers.Dense(vocab_size, name="caption_logits")(fused)

    return tf.keras.Model(inputs=[image_in, caption_in], outputs=logits, name="tf_vision_generator")


def export_saved_model(output_dir: str | Path, vocab_size: int = 2048) -> Path:
    model = build_tf_captioner(vocab_size=vocab_size)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out)
    return out
