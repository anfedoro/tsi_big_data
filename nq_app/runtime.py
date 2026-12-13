"""Shared, validated CPU inference for the API and its direct-call checks."""

import hashlib
import os
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from nq_app import ROOT, STATE
from nq_forecast import CLASSES, COLUMNS, candle_features, load_model
from nq_forecast.token_model import load_token_model, tokenize


def registry():
    """Read reviewed artifact identities rather than accepting arbitrary model paths."""
    candidate = json.loads(
        (ROOT / "artifacts/project_5/application_candidate.json").read_text()
    )
    run = json.loads((ROOT / "artifacts/project_5/run_summary.json").read_text())
    models = {
        "continuous": {
            "name": "Continuous v1",
            "kind": "continuous",
            "path": "nq_forecast/model_v1.pt",
            "sha256": run["original_checkpoint_sha256"],
        },
        "tokens": {
            "name": "Token reference",
            "kind": "tokens",
            "path": "artifacts/project_5/selected_token_model.pt",
            "sha256": run["token_checkpoint_sha256"],
        },
    }
    if os.getenv("NQ_TRAINED") == "1":
        meta = json.loads((STATE / "trained.json").read_text())
        if meta["smoke"] or meta["source_sha256"] != run["source_sha256"]:
            raise ValueError("Expected a complete run on the reviewed source.")
        sha = meta["sha256"]
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid checkpoint digest.")
        models["tokens"] = dict(
            name="Refitted tokens", kind="tokens", path=sha + ".pt", sha256=sha
        )
    return models, "continuous" if candidate["model_kind"] == "continuous" else "tokens"


def validate_bars(records, now=None):
    """Require 30 completed, aligned daytime minutes with valid positive OHLC prices."""
    frame = pd.DataFrame(records)
    if len(frame) != 30 or set(frame.columns) != set(["bar_open_time"] + COLUMNS):
        raise ValueError("Provide exactly 30 bars with bar_open_time and OHLCV only.")
    times = [pd.Timestamp(t) for t in frame.bar_open_time]
    if any(pd.isna(t) or t.tzinfo is None for t in times):
        raise ValueError("Every timestamp must include a timezone.")
    index = pd.to_datetime(times, utc=True).tz_convert("America/New_York")
    start = index[0]
    minute = start.hour * 60 + start.minute
    if (
        start.weekday() > 4
        or not 570 <= minute <= 900
        or (minute - 570) % 30
        or start != start.floor("min")
        or not index.equals(pd.date_range(start, periods=30, freq="min"))
    ):
        raise ValueError(
            "Bars must be consecutive and aligned between 09:30 and 15:00 New York."
        )
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if start + pd.Timedelta(minutes=30) > now:
        raise ValueError("The input half-hour must have finished before prediction.")
    values = frame[COLUMNS].to_numpy(dtype="float64")
    op, hi, lo, cl, volume = values.T
    if (
        not np.isfinite(values).all()
        or (values[:, :4] <= 0).any()
        or (volume < 0).any()
        or (hi < np.maximum.reduce([op, cl, lo])).any()
        or (lo > np.minimum.reduce([op, cl, hi])).any()
    ):
        raise ValueError(
            "Prices must be finite, positive and consistent; volume must be nonnegative."
        )
    return start, values


class ModelRuntime:
    """Load a verified checkpoint once and expose identical preparation at every call."""

    def __init__(self, model_id):
        models, _ = registry()
        if model_id not in models:
            raise ValueError("Unknown model ID.")
        self.model_id, self.info = model_id, models[model_id]
        base = STATE if self.info["name"] == "Refitted tokens" else ROOT
        path = base / self.info["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.info["sha256"]:
            raise ValueError("Checkpoint hash does not match the reviewed manifest.")
        if model_id == "continuous":
            self.model, self.cutoffs = load_model(path), None
        else:
            self.model, self.cutoffs = load_token_model(path)

    def predict(self, records):
        """Return probabilities and timings without seeing any future target values."""
        begin = perf_counter()
        start, values = validate_bars(records)
        checked = perf_counter()
        x = candle_features(values[None], False)
        if self.cutoffs is not None:
            x = tokenize(x, self.cutoffs)
        prepared = perf_counter()
        with torch.inference_mode():
            probabilities = self.model(torch.from_numpy(x)).softmax(-1)[0].tolist()
        finished = perf_counter()
        return {
            "model_id": self.model_id,
            "model_name": self.info["name"],
            "model_sha256": self.info["sha256"],
            "input_start": start.isoformat(),
            "forecast_start": (start + pd.Timedelta(minutes=30)).isoformat(),
            "forecast_end": (start + pd.Timedelta(minutes=60)).isoformat(),
            "current_high": float(values[:, 1].max()),
            "current_low": float(values[:, 2].min()),
            "probabilities": dict(zip(CLASSES, probabilities)),
            "prediction": CLASSES[int(np.argmax(probabilities))],
            "timing_ms": {
                "validation": (checked - begin) * 1000,
                "features": (prepared - checked) * 1000,
                "forward": (finished - prepared) * 1000,
                "runtime_total": (finished - begin) * 1000,
            },
        }
