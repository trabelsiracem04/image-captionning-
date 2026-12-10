import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Attention over encoder spatial features.

    Two scoring variants are supported:

    - ``additive``: Bahdanau-style ``tanh(W_e f + W_d h)`` scores (paper form).
      Kept for backwards compatibility with existing checkpoints.
    - ``dot``: scaled dot-product ``(W_q h) . (W_k f) / sqrt(d)`` scores. This is
      the recommended variant: it has no saturating non-linearity, so gradients
      stay healthy even when the projections grow during training.

    ``norm="layernorm"`` normalizes each image region before the scoring
    projection only; the context vector is still a weighted sum of the raw
    encoder features.

    Inputs:
        encoder_out     [B, N, encoder_dim]   49 image-region features
        decoder_hidden  [B, decoder_dim]       LSTM hidden state
    Outputs:
        context  [B, encoder_dim]              weighted region summary
        weights  [B, N]                        softmax scores (sum to 1)
    """

    def __init__(
        self,
        encoder_dim,
        decoder_dim,
        attention_dim,
        score="additive",
        norm="none",
    ):
        super().__init__()
        if score not in ("additive", "dot"):
            raise ValueError(f"unknown attention score {score!r}")
        if norm not in ("none", "layernorm"):
            raise ValueError(f"unknown attention norm {norm!r}")

        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.attention_dim = attention_dim
        self.score = score
        self.norm = norm

        self.input_norm = nn.LayerNorm(encoder_dim) if norm == "layernorm" else None

        if score == "dot":
            self.query = nn.Linear(decoder_dim, attention_dim, bias=False)
            self.key = nn.Linear(encoder_dim, attention_dim, bias=False)
            self.scale = attention_dim ** -0.5
        else:
            self.encoder_att = nn.Linear(encoder_dim, attention_dim)
            self.decoder_att = nn.Linear(decoder_dim, attention_dim)
            self.full_att = nn.Linear(attention_dim, 1)

        # Diagnostics for the trainer/validator: saturation of the scoring
        # non-linearity and the spread of raw scores. Detached scalars only.
        # `collect_stats` is off by default so the training loop pays nothing;
        # the trainer turns it on for the batches it wants to measure.
        self.collect_stats = False
        self.last_stats = {"saturated": None, "score_std": None}

        self.reset_parameters()

    def reset_parameters(self):
        """Re-initialize scoring parameters (used when repairing attention)."""
        if self.input_norm is not None:
            nn.init.ones_(self.input_norm.weight)
            nn.init.zeros_(self.input_norm.bias)
        if self.score == "dot":
            nn.init.xavier_uniform_(self.query.weight)
            nn.init.xavier_uniform_(self.key.weight)
        else:
            nn.init.xavier_uniform_(self.encoder_att.weight)
            nn.init.xavier_uniform_(self.decoder_att.weight)
            nn.init.xavier_uniform_(self.full_att.weight)
            nn.init.zeros_(self.encoder_att.bias)
            nn.init.zeros_(self.decoder_att.bias)
            nn.init.zeros_(self.full_att.bias)

    def _score(self, encoder_out, decoder_hidden):
        scoring_input = self.input_norm(encoder_out) if self.input_norm is not None else encoder_out
        if self.score == "dot":
            query = self.query(decoder_hidden).unsqueeze(1)      # [B,1,D]
            keys = self.key(scoring_input)                        # [B,N,D]
            raw = (query * keys).sum(dim=2) * self.scale          # [B,N]
            saturated = None
        else:
            query = self.decoder_att(decoder_hidden).unsqueeze(1)  # [B,1,D]
            projected = self.encoder_att(scoring_input)            # [B,N,D]
            scores = torch.tanh(projected + query)                 # [B,N,D]
            raw = self.full_att(scores).squeeze(2)                 # [B,N]
            saturated = (scores.abs() > 0.999).float().mean().detach()
        return raw, saturated

    def forward(self, encoder_out, decoder_hidden):
        raw, saturated = self._score(encoder_out, decoder_hidden)
        v_t = F.softmax(raw, dim=1)
        context = (v_t.unsqueeze(2) * encoder_out).sum(dim=1)
        if self.collect_stats:
            self.last_stats = {
                "saturated": saturated,
                "score_std": raw.detach().std().mean(),
            }
        return context, v_t
