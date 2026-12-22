# Multimodal Vision Generator Architecture

## 1. Visual Representation Learning (SE-FPN CNN)

`MultiScaleSpatialCNNEncoder` extracts multi-resolution visual feature maps across three residual Squeeze-and-Excitation stages (`C1`, `C2`, `C3`), fuses them via a Feature Pyramid Network (`FPN`) onto a fixed `G x G` spatial grid, and injects 2D sinusoidal positional embeddings so spatial cross-attention heads preserve object localization (left, right, horizon, sky, foreground).

## 2. Spatial-Attention LSTM Decoder with Scheduled Sampling

`AttentionLSTMDecoder` couples Bahdanau additive spatial attention with a sigmoid context gate (`Xu et al.`) and `LayerNorm` stabilization. During training, curriculum scheduled sampling smoothly shifts input tokens from teacher forcing toward model predictions to reduce exposure bias. At inference time, beam search applies length normalization (`alpha = 0.7`), n-gram repetition blocking, and captures per-token spatial attention maps for interpretability.

## 3. Contrastive VLM Alignment & Beam Reranking

`VLMContrastiveAligner` learns a shared L2-normalized embedding space between attention-pooled spatial visual features and bidirectional GRU text representations using symmetric InfoNCE loss with a learnable temperature parameter. During inference, beam candidates are reranked by:

$$\text{Score}(y \mid I) = \frac{\log P_{\text{LSTM}}(y \mid V)}{|y|^{\alpha}} + \lambda_{\text{VLM}} \cdot \cos(z_v(I), z_t(y))$$

An auxiliary multi-label scene concept head provides dense visual supervision over scene attributes and objects, directly improving caption precision and F1.

## 4. GPU Training Acceleration & Cross-Framework Export

* **PyTorch 2.x GPU Stack**: Enables `cudnn.benchmark`, TF32 matmul acceleration (`set_float32_matmul_precision("high")`), `channels_last` NHWC memory layout, Automatic Mixed Precision (`AMP` + `GradScaler`), gradient accumulation, `torch.compile`, and `torch.inference_mode()`.
* **TensorFlow & ONNX Deployment**: `tf_export.py` mirrors the SE-Residual CNN, cuDNN LSTM, additive attention, and VLM projection heads in Keras with SavedModel and FP16/INT8 TFLite conversion; `onnx_export.py` exports dynamic-batch ONNX graphs for TensorRT/ONNX Runtime.
