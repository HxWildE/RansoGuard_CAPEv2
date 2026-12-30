"""RansoGuard sequence classifier: Embedding -> BiGRU/BiLSTM -> Masked Attention -> Linear."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MaskedAdditiveAttention(nn.Module):
    """Masked additive attention pooling that assigns exact 0.0 weight to <PAD> tokens."""

    def __init__(self, hidden_size: int, attn_dim: int | None = None) -> None:
        super().__init__()
        dim = attn_dim or max(32, hidden_size // 2)
        self.proj = nn.Linear(hidden_size, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(
        self,
        outputs: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool variable-length encoder states using strict padding masking.

        Args:
            outputs: Tensor of shape ``(batch, seq_len, hidden_size)``.
            mask: Boolean tensor of shape ``(batch, seq_len)``, ``True`` for real tokens.

        Returns:
            context: ``(batch, hidden_size)`` pooled sequence representation.
            weights: ``(batch, seq_len)`` attention distribution (exact ``0.0`` on PAD).
        """
        energy = self.score(torch.tanh(self.proj(outputs))).squeeze(-1)  # (B, T)

        # Compute masked softmax in float32 for numerical stability under AMP (fp16)
        energy_f32 = energy.float()
        neg_inf = torch.finfo(energy_f32.dtype).min
        # Avoid all-masked NaN row (defensive guard; valid sequences have >= 1 token)
        has_valid = mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(has_valid, mask, torch.ones_like(mask))
        masked_energy = energy_f32.masked_fill(~safe_mask, neg_inf)

        weights_f32 = F.softmax(masked_energy, dim=1)
        # Force exact 0.0 on PAD positions (including defensive all-masked case)
        weights_f32 = weights_f32 * mask.to(weights_f32.dtype)

        weights = weights_f32.to(outputs.dtype)
        context = torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)  # (B, H)
        return context, weights_f32


class RansoGuardRNN(nn.Module):
    """BiGRU / BiLSTM + Masked Attention for early ransomware API-trace detection.

    Supports seamless drop-in of WinMET temporal (``log1p(delta_t)``) and API category
    embeddings at Checkpoint 6 without rewriting the core architecture.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        bidirectional: bool = True,
        rnn_type: str = "gru",
        dropout: float = 0.3,
        pad_id: int = 0,
        use_time_features: bool = False,
        use_category_features: bool = False,
        num_categories: int = 0,
        cat_embed_dim: int = 16,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type.lower()
        if self.rnn_type not in ("gru", "lstm"):
            raise ValueError(f"Unsupported rnn_type '{rnn_type}'; expected 'gru' or 'lstm'.")

        self.use_time_features = use_time_features
        self.use_category_features = use_category_features
        self.pad_id = pad_id

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        input_dim = embed_dim

        if self.use_category_features:
            if num_categories < 1:
                raise ValueError("num_categories must be >= 1 when use_category_features=True.")
            self.cat_embedding = nn.Embedding(num_categories, cat_embed_dim, padding_idx=0)
            input_dim += cat_embed_dim
        else:
            self.cat_embedding = None

        if self.use_time_features:
            self.time_proj = nn.Linear(1, 8)
            input_dim += 8
        else:
            self.time_proj = None

        self.embed_dropout = nn.Dropout(dropout)

        rnn_cls = nn.GRU if self.rnn_type == "gru" else nn.LSTM
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=rnn_dropout,
        )

        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.attention = MaskedAdditiveAttention(out_dim)
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(out_dim, 1)

    def forward(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        mask: torch.Tensor,
        delta_t: torch.Tensor | None = None,
        cat_ids: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning raw logits (and optionally attention weights).

        Args:
            tokens: ``(B, T)`` integer vocabulary IDs.
            lengths: ``(B,)`` unpadded sequence lengths (>= 1).
            mask: ``(B, T)`` boolean mask (``True`` for real tokens, ``False`` for PAD).
            delta_t: Optional ``(B, T)`` non-negative time gaps (used if ``use_time_features``).
            cat_ids: Optional ``(B, T)`` integer category IDs (used if ``use_category_features``).
            return_attention: If ``True``, returns ``(logits, attn_weights)``.
        """
        feats = [self.embedding(tokens)]

        if self.cat_embedding is not None:
            if cat_ids is None:
                cat_ids = torch.zeros_like(tokens)
            feats.append(self.cat_embedding(cat_ids))

        if self.time_proj is not None:
            if delta_t is None:
                delta_t = torch.zeros_like(tokens, dtype=torch.float32)
            log_dt = torch.log1p(torch.clamp(delta_t, min=0.0)).unsqueeze(-1)
            feats.append(F.gelu(self.time_proj(log_dt.to(feats[0].dtype))))

        x = torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]
        x = self.embed_dropout(x)

        max_len = tokens.size(1)
        packed = pack_padded_sequence(
            x,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.rnn(packed)
        rnn_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=max_len,
        )

        context, attn_weights = self.attention(rnn_out, mask)
        logits = self.classifier(self.head_dropout(context)).squeeze(-1)  # (B,)

        if return_attention:
            return logits, attn_weights
        return logits
