"""NQ half-hour classifier, version 1. Times at the public boundary are bar opens."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

COLUMNS = ["open", "high", "low", "close", "volume"]
CLASSES = ["above", "below", "inside"]
CHECKPOINT = Path(__file__).with_name("model_v1.pt")


def candle_features(bars, use_volume):
    """Convert sorted batches shaped (blocks, 30, 5) to candle features."""
    op, hi, lo, cl, vol = np.moveaxis(bars, -1, 0)
    gap = np.zeros_like(op)
    gap[:, 1:] = op[:, 1:] - cl[:, :-1]
    features = [
        gap / 0.25,
        (cl - op) / 0.25,
        (hi - np.maximum(op, cl)) / 0.25,
        (np.minimum(op, cl) - lo) / 0.25,
    ]
    if use_volume:
        features.append(np.log1p(vol))
    return np.stack(features, axis=-1).astype("float32")


class CandleModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.projection = nn.Linear(width, 16)
        self.position = nn.Embedding(30, 16)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    16, 4, 32, dropout=0.1, activation="gelu", batch_first=True
                )
                for _ in range(4)
            ]
        )
        self.output = nn.Linear(16, 3)

    def forward(self, candles):
        x = self.projection((candles - self.center) / self.scale)
        x = x + self.position(torch.arange(30, device=x.device))
        for layer in self.layers:
            x = layer(x)
        return self.output(x.mean(dim=1))


def load_model(path=CHECKPOINT):
    """Load learned scales and weights on CPU. Call once per worker."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format_version"] != 1 or data["classes"] != CLASSES:
        raise ValueError("Unsupported NQ forecast checkpoint")
    model = CandleModel(5 if data["use_volume"] else 4)
    model.load_state_dict(data["state_dict"])
    return model.eval()


@torch.inference_mode()
def predict_block(model, bars):
    """Forecast the next same-session block from 30 completed NQ minute bars."""
    times = [pd.Timestamp(v) for v in bars["bar_open_time"]]
    if len(times) != 30 or any(t.tzinfo is None for t in times):
        raise ValueError("Expected 30 timezone-aware minute opening times")
    times = pd.to_datetime(times, utc=True).tz_convert("America/New_York")
    start = times[0]
    minute = start.hour * 60 + start.minute
    if (
        start.weekday() > 4
        or not 570 <= minute <= 900
        or (minute - 570) % 30
        or start != start.floor("min")
        or not times.equals(pd.date_range(start, periods=30, freq="min"))
    ):
        raise ValueError(
            "Expected consecutive, aligned daytime bars with a same-day forecast window"
        )
    values = bars[COLUMNS].to_numpy(dtype="float64")
    op, hi, lo, cl, vol = values.T
    if (
        not np.isfinite(values).all()
        or (vol < 0).any()
        or (hi < np.maximum(op, cl)).any()
        or (lo > np.minimum(op, cl)).any()
    ):
        raise ValueError("Invalid OHLCV values")
    x = candle_features(values[None], model.projection.in_features == 5)
    probabilities = model(torch.from_numpy(x)).softmax(-1)[0].tolist()
    return {
        "forecast_start": (start + pd.Timedelta(minutes=30)).isoformat(),
        "forecast_end": (start + pd.Timedelta(minutes=60)).isoformat(),
        "current_high": float(hi.max()),
        "current_low": float(lo.min()),
        "probabilities": dict(zip(CLASSES, probabilities)),
        "prediction": CLASSES[int(np.argmax(probabilities))],
    }
