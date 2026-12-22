from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class DecodedHypothesis:
    token_ids: List[int]
    log_prob: float
    normalized_score: float
    attention_maps: List[List[float]]


class BahdanauSpatialAttention(nn.Module):
    """Additive spatial attention computing soft alignment over CNN feature grids."""

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.enc_proj = nn.Linear(encoder_dim, attention_dim)
        self.dec_proj = nn.Linear(decoder_dim, attention_dim)
        self.score_proj = nn.Linear(attention_dim, 1)

    def forward(
        self, encoder_grid: torch.Tensor, hidden_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        att1 = self.enc_proj(encoder_grid)
        att2 = self.dec_proj(hidden_state).unsqueeze(1)
        energy = torch.tanh(att1 + att2)
        alpha = F.softmax(self.score_proj(energy).squeeze(-1), dim=1)
        context = (encoder_grid * alpha.unsqueeze(-1)).sum(dim=1)
        return context, alpha


class AttentionLSTMDecoder(nn.Module):
    """
    Spatial-attention LSTM decoder supporting:
      - Toggleable Bahdanau spatial attention (for clean baseline vs attention ablations)
      - Sigmoid context gating (Xu et al.)
      - Scheduled sampling during training to reduce exposure bias
      - Beam search decoding with length normalization, n-gram repetition blocking,
        and per-token spatial attention capture for interpretability
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 128,
        embed_dim: int = 128,
        attention_dim: int = 128,
        decoder_dim: int = 256,
        dropout: float = 0.2,
        use_spatial_attention: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.use_spatial_attention = use_spatial_attention

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = (
            BahdanauSpatialAttention(encoder_dim, decoder_dim, attention_dim)
            if use_spatial_attention
            else None
        )
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.gate = nn.Linear(decoder_dim, encoder_dim)
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.layer_norm = nn.LayerNorm(decoder_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(decoder_dim, vocab_size)

    def init_hidden(self, global_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.tanh(self.init_h(global_feat))
        c = torch.tanh(self.init_c(global_feat))
        return h, c

    def _attend(
        self, encoder_grid: torch.Tensor, global_feat: torch.Tensor, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_spatial_attention and self.attention is not None:
            context, alpha = self.attention(encoder_grid, h)
            gated = torch.sigmoid(self.gate(h)) * context
            return gated, alpha
        # Vanilla LSTM baseline: uniform static global context
        bsz, num_pixels, _ = encoder_grid.shape
        uniform_alpha = torch.full(
            (bsz, num_pixels), 1.0 / float(num_pixels), device=encoder_grid.device, dtype=encoder_grid.dtype
        )
        return global_feat, uniform_alpha

    def forward(
        self,
        encoder_grid: torch.Tensor,
        global_feat: torch.Tensor,
        captions: torch.Tensor,
        scheduled_sampling_prob: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        captions: (B, T) with <bos> at t=0.
        Returns:
          logits: (B, T-1, vocab_size)
          alphas: (B, T-1, L)
        """
        bsz, seq_len = captions.shape
        num_steps = seq_len - 1
        num_pixels = encoder_grid.size(1)

        h, c = self.init_hidden(global_feat)
        logits = torch.zeros(bsz, num_steps, self.vocab_size, device=encoder_grid.device, dtype=encoder_grid.dtype)
        alphas = torch.zeros(bsz, num_steps, num_pixels, device=encoder_grid.device, dtype=encoder_grid.dtype)

        prev_tokens = captions[:, 0]
        for t in range(num_steps):
            emb = self.embedding(prev_tokens)
            ctx, alpha = self._attend(encoder_grid, global_feat, h)
            h, c = self.lstm_cell(torch.cat([emb, ctx], dim=1), (h, c))
            h_norm = self.layer_norm(h)
            step_logits = self.fc_out(self.dropout(h_norm))
            logits[:, t, :] = step_logits
            alphas[:, t, :] = alpha

            if t + 1 < num_steps:
                if self.training and scheduled_sampling_prob > 0.0 and torch.rand(1).item() < scheduled_sampling_prob:
                    prev_tokens = step_logits.detach().argmax(dim=-1)
                else:
                    prev_tokens = captions[:, t + 1]

        return logits, alphas

    @staticmethod
    def _would_repeat_ngram(seq: List[int], next_tok: int, n: int) -> bool:
        if n <= 1 or len(seq) < n:
            return False
        cand = tuple(seq[-(n - 1) :] + [next_tok])
        for i in range(len(seq) - n + 1):
            if tuple(seq[i : i + n]) == cand:
                return True
        return False

    @torch.inference_mode()
    def beam_search(
        self,
        encoder_grid_single: torch.Tensor,
        global_feat_single: torch.Tensor,
        bos_idx: int = 1,
        eos_idx: int = 2,
        beam_width: int = 4,
        max_len: int = 24,
        length_penalty: float = 0.7,
        no_repeat_ngram_size: int = 2,
    ) -> List[DecodedHypothesis]:
        """Beam search decoding with n-gram repetition blocking and attention capture."""
        device = encoder_grid_single.device
        h0, c0 = self.init_hidden(global_feat_single)

        # (seq, raw_log_prob, h, c, attn_history)
        beams: List[Tuple[List[int], float, torch.Tensor, torch.Tensor, List[List[float]]]] = [
            ([bos_idx], 0.0, h0, c0, [])
        ]
        completed: List[DecodedHypothesis] = []

        for _ in range(max_len - 1):
            candidates: List[Tuple[List[int], float, torch.Tensor, torch.Tensor, List[List[float]]]] = []
            for seq, log_prob, h, c, attn_hist in beams:
                last_tok = seq[-1]
                if last_tok == eos_idx:
                    norm = log_prob / (len(seq) ** length_penalty)
                    completed.append(DecodedHypothesis(seq, log_prob, norm, attn_hist))
                    continue

                emb = self.embedding(torch.tensor([last_tok], device=device))
                ctx, alpha = self._attend(encoder_grid_single, global_feat_single, h)
                h_next, c_next = self.lstm_cell(torch.cat([emb, ctx], dim=1), (h, c))
                h_norm = self.layer_norm(h_next)
                log_probs = F.log_softmax(self.fc_out(h_norm), dim=-1).squeeze(0)

                # Mask <pad> and <bos> during generation
                log_probs[0] = -1e9
                log_probs[bos_idx] = -1e9

                top_k = min(beam_width * 2, self.vocab_size)
                top_vals, top_ids = torch.topk(log_probs, k=top_k)
                alpha_list = [round(float(x), 4) for x in alpha.squeeze(0).tolist()]

                added = 0
                for val, tok_id in zip(top_vals.tolist(), top_ids.tolist()):
                    if tok_id != eos_idx and self._would_repeat_ngram(seq, tok_id, no_repeat_ngram_size):
                        continue
                    candidates.append((seq + [tok_id], log_prob + val, h_next, c_next, attn_hist + [alpha_list]))
                    added += 1
                    if added >= beam_width:
                        break

            if not candidates:
                break
            candidates.sort(key=lambda item: item[1] / (len(item[0]) ** length_penalty), reverse=True)
            beams = candidates[:beam_width]

        for seq, log_prob, _, _, attn_hist in beams:
            norm = log_prob / (len(seq) ** length_penalty)
            completed.append(DecodedHypothesis(seq, log_prob, norm, attn_hist))

        completed.sort(key=lambda h: h.normalized_score, reverse=True)
        return completed[:beam_width]
