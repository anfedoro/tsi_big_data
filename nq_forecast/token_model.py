"""Token model and training-fitted preprocessing for Project 5."""

import numpy as np
import torch
from torch import nn

from nq_forecast import CLASSES


class TokenEncoder(nn.Module):
    """Encode 30 candle-shape IDs with the original ML experiment architecture."""

    def __init__(self, depth, heads, pre_ln, dropout, causal):
        super().__init__()
        # Match notebook 08's initialization order, including the replaced price projection.
        _ = nn.Linear(4, 16)
        self.position = nn.Embedding(30, 16)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    16,
                    heads,
                    32,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                    norm_first=pre_ln,
                )
                for _ in range(depth)
            ]
        )
        self.output = nn.Linear(16, 3)
        self.embedding = nn.Embedding(135, 16)
        self.register_buffer(
            "mask", torch.ones(30, 30, dtype=torch.bool).triu(1) if causal else None
        )

    def encode(self, ids):
        """Return one contextual vector per input minute."""
        x = self.embedding(ids) + self.position(torch.arange(30, device=ids.device))
        for layer in self.layers:
            x = layer(x, src_mask=self.mask)
        return x

    def forward(self, ids):
        """Average the minute vectors and return three class logits."""
        return self.output(self.encode(ids).mean(dim=1))


def fit_cutoffs(price_features):
    """Fit positive body and wick median thresholds on training examples only."""
    sizes = np.abs(price_features[:, :, 1:]).reshape(-1, 3)
    return np.array(
        [np.median(col[col > 0]) if np.any(col > 0) else 0.0 for col in sizes.T],
        dtype="float32",
    )


def tokenize(price_features, cutoffs):
    """Apply fixed training thresholds to 30-minute candle-feature sequences."""
    gap, body, upper, lower = np.moveaxis(price_features, -1, 0)
    gap_id = 1 + np.sign(gap)
    body_id = 2 + np.sign(body) * (1 + (np.abs(body) > cutoffs[0]).astype(int))
    upper_id = (upper > 0).astype(int) + (upper > cutoffs[1])
    lower_id = (lower > 0).astype(int) + (lower > cutoffs[2])
    return (((gap_id * 5 + body_id) * 3 + upper_id) * 3 + lower_id).astype("int64")


def load_token_model(path):
    """Restore architecture, token thresholds and selected weights on CPU."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["format_version"] != 1
        or saved["model_kind"] != "candle_tokens"
        or saved["classes"] != CLASSES
    ):
        raise ValueError("Unsupported token checkpoint")
    model = TokenEncoder(**saved["configuration"])
    model.load_state_dict(saved["state_dict"])
    return model.eval(), np.asarray(saved["cutoffs"], dtype="float32")
