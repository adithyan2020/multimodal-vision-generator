from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauSpatialAttention(nn.Module):
    """Additive spatial attention over CNN feature grids."""

    def __init__(self, encoder_dim: int, decoder_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.enc_proj = nn.Linear(encoder_dim, attention_dim)
        self.dec_proj = nn.Linear(decoder_dim, attention_dim)
        self.score_proj = nn.Linear(attention_dim, 1)

    def forward(
        self, encoder_grid: torch.Tensor, hidden_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # encoder_grid: (B, L, D_enc), hidden_state: (B, D_dec)
        att1 = self.enc_proj(encoder_grid)
        att2 = self.dec_proj(hidden_state).unsqueeze(1)
        energy = torch.tanh(att1 + att2)
        alpha = F.softmax(self.score_proj(energy).squeeze(-1), dim=1)
        context = (encoder_grid * alpha.unsqueeze(-1)).sum(dim=1)
        return context, alpha


class AttentionLSTMDecoder(nn.Module):
    """
    Spatial-attention LSTM decoder with gating scalar, teacher forcing,
    and beam-search decoding with length normalization.
    """

    def __init__(
        self,
        vocab_size: int,
        encoder_dim: int = 128,
        embed_dim: int = 128,
        attention_dim: int = 128,
        decoder_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.decoder_dim = decoder_dim

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauSpatialAttention(encoder_dim, decoder_dim, attention_dim)
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.gate = nn.Linear(decoder_dim, encoder_dim)
        self.lstm_cell = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(decoder_dim, vocab_size)

    def init_hidden(self, encoder_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean_enc = encoder_grid.mean(dim=1)
        h = torch.tanh(self.init_h(mean_enc))
        c = torch.tanh(self.init_c(mean_enc))
        return h, c

    def forward(
        self, encoder_grid: torch.Tensor, captions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Teacher-forced forward pass.
        captions: (B, T) including <bos> at t=0 and <eos> at end.
        Returns:
          logits: (B, T-1, vocab_size)
          alphas: (B, T-1, L) spatial attention weights for doubly-stochastic regularization
        """
        bsz, seq_len = captions.shape
        num_steps = seq_len - 1
        num_pixels = encoder_grid.size(1)

        embeddings = self.embedding(captions)
        h, c = self.init_hidden(encoder_grid)

        logits = torch.zeros(bsz, num_steps, self.vocab_size, device=encoder_grid.device)
        alphas = torch.zeros(bsz, num_steps, num_pixels, device=encoder_grid.device)

        for t in range(num_steps):
            context, alpha = self.attention(encoder_grid, h)
            gated_context = torch.sigmoid(self.gate(h)) * context
            lstm_in = torch.cat([embeddings[:, t, :], gated_context], dim=1)
            h, c = self.lstm_cell(lstm_in, (h, c))
            step_logits = self.fc_out(self.dropout(h))
            logits[:, t, :] = step_logits
            alphas[:, t, :] = alpha

        return logits, alphas

    @torch.no_grad()
    def beam_search(
        self,
        encoder_grid_single: torch.Tensor,
        bos_idx: int = 1,
        eos_idx: int = 2,
        beam_width: int = 3,
        max_len: int = 24,
        length_penalty: float = 0.7,
    ) -> List[Tuple[List[int], float]]:
        """Run beam search for a single image feature grid (1, L, D_enc)."""
        device = encoder_grid_single.device
        h0, c0 = self.init_hidden(encoder_grid_single)

        beams: List[Tuple[List[int], float, torch.Tensor, torch.Tensor]] = [
            ([bos_idx], 0.0, h0, c0)
        ]
        completed: List[Tuple[List[int], float]] = []

        for _ in range(max_len - 1):
            candidates: List[Tuple[List[int], float, torch.Tensor, torch.Tensor]] = []
            for seq, log_prob, h, c in beams:
                last_tok = seq[-1]
                if last_tok == eos_idx:
                    completed.append((seq, log_prob / (len(seq) ** length_penalty)))
                    continue

                emb = self.embedding(torch.tensor([last_tok], device=device))
                context, _ = self.attention(encoder_grid_single, h)
                gated = torch.sigmoid(self.gate(h)) * context
                h_next, c_next = self.lstm_cell(torch.cat([emb, gated], dim=1), (h, c))
                log_probs = F.log_softmax(self.fc_out(h_next), dim=-1).squeeze(0)

                top_vals, top_ids = torch.topk(log_probs, k=min(beam_width, self.vocab_size))
                for val, tok_id in zip(top_vals.tolist(), top_ids.tolist()):
                    candidates.append((seq + [tok_id], log_prob + val, h_next, c_next))

            if not candidates:
                break
            candidates.sort(key=lambda item: item[1], reverse=True)
            beams = candidates[:beam_width]

        for seq, log_prob, _, _ in beams:
            completed.append((seq, log_prob / (len(seq) ** length_penalty)))

        completed.sort(key=lambda item: item[1], reverse=True)
        return completed[:beam_width]
