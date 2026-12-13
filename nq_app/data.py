"""Acquire the reviewed Kaggle snapshot and prepare complete same-day pairs."""

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from nq_app import ROOT, STATE
from nq_forecast import COLUMNS

MANIFEST = json.loads((ROOT / "data/source_manifest.json").read_text())
SOURCE = STATE / MANIFEST["file"]["name"]
REPLAY = STATE / "pairs.npz"
NY = "America/New_York"


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(local=None):
    """Accept only the expected CSV, even when the host returns a ZIP or HTML."""
    meta = MANIFEST["file"]
    if SOURCE.exists() and local is None:
        if digest(SOURCE) != meta["sha256"]:
            raise ValueError(
                "Local CSV hash mismatch. Check the source before replacing it."
            )
        return SOURCE
    with tempfile.TemporaryDirectory(dir=STATE) as folder:
        raw = Path(folder) / "download"
        if local:
            shutil.copyfile(local, raw)
        else:
            with (
                httpx.stream(
                    "GET",
                    MANIFEST["source"]["https_download_url"],
                    follow_redirects=True,
                    timeout=40,
                ) as response,
                raw.open("wb") as out,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    out.write(chunk)
                    if out.tell() > meta["expected_size_bytes"] + 1000000:
                        raise ValueError("Unexpected source size.")
        if zipfile.is_zipfile(raw):
            with zipfile.ZipFile(raw) as z:
                item = z.getinfo(meta["name"])
                if item.file_size != meta["expected_size_bytes"]:
                    raise ValueError("Unexpected CSV size.")
                raw = Path(folder) / "snapshot"
                with z.open(item) as src, raw.open("wb") as out:
                    shutil.copyfileobj(src, out)
        if digest(raw) != meta["sha256"]:
            raise ValueError(
                "Kaggle did not return the reviewed snapshot. Use prepare --csv."
            )
        raw.replace(SOURCE)
    return SOURCE


def make_pairs(frame):
    """Interpret Kaggle labels as bar closes and never bridge missing minutes."""
    opens = pd.to_datetime(
        frame["timestamp ET"], format="%m/%d/%Y %H:%M"
    ).dt.tz_localize(NY) - pd.Timedelta(minutes=1)
    if (
        opens.isna().any()
        or not opens.is_monotonic_increasing
        or opens.duplicated().any()
    ):
        raise ValueError("Missing, duplicate or out-of-order time.")
    values = frame[COLUMNS].to_numpy(dtype=float)
    op, hi, lo, cl, volume = values.T
    if (
        not np.isfinite(values).all()
        or (values[:, :4] <= 0).any()
        or (volume < 0).any()
        or (hi < np.maximum(op, cl)).any()
        or (lo > np.minimum(op, cl)).any()
    ):
        raise ValueError("Invalid OHLCV.")
    clock = opens.dt
    keep = (clock.weekday < 5) & (clock.hour * 60 + clock.minute).between(570, 959)
    blocks = opens[keep].dt.floor("30min")
    complete = blocks.groupby(blocks).transform("size").eq(30)
    starts = pd.DatetimeIndex(blocks[complete].drop_duplicates())
    windows = values[keep][complete].reshape(-1, 30, 5)
    pairs = np.flatnonzero(
        (starts[1:] - starts[:-1] == pd.Timedelta(minutes=30))
        & (starts.date[1:] == starts.date[:-1])
    )
    current, future = windows[pairs], windows[pairs + 1]
    end = future[:, -1, 3]
    labels = np.select(
        [end > current[:, :, 1].max(1), end < current[:, :, 2].min(1)],
        [0, 1],
        default=2,
    )
    dates = starts[pairs].date
    days = pd.Series(pd.unique(dates)).sample(frac=1, random_state=42)
    train = np.isin(dates, days.iloc[: int(len(days) * 0.8)])
    return dict(
        current=current,
        future=future,
        labels=labels,
        train=train,
        starts=starts[pairs].astype(str).to_numpy(dtype=str),
    )


def prepare(local=None):
    """Verify all validation times and classes before replacing the prepared data."""
    pairs = make_pairs(pd.read_csv(acquire(local)))
    valid = ~pairs["train"]
    saved = pd.read_csv(ROOT / "artifacts/project_5/validation_predictions.csv")
    if pairs["train"].sum() != 7200 or valid.sum() != 1783:
        raise ValueError("Unexpected day split.")
    np.testing.assert_array_equal(pairs["starts"][valid], saved.input_start)
    np.testing.assert_array_equal(pairs["labels"][valid], saved.actual_id)
    with tempfile.NamedTemporaryFile(dir=STATE, delete=False) as out:
        np.savez_compressed(out, **pairs)
    Path(out.name).replace(REPLAY)
    REPLAY.with_suffix(".sha256").write_text(digest(REPLAY))
    print("Verified 7,200 training and 1,783 validation pairs.")


def read_pairs():
    if digest(REPLAY) != REPLAY.with_suffix(".sha256").read_text().strip():
        raise ValueError("Prepared data changed. Run prepare again.")
    with np.load(REPLAY, allow_pickle=False) as data:
        return dict(data)


def synthetic():
    """Generate an offline interface exercise without distributing market data."""
    rng = np.random.default_rng(42)
    times = pd.date_range("2025-01-02 09:30", periods=5, freq="30min", tz=NY)
    price = 20000 + rng.integers(-12, 13, 151).cumsum() / 4
    op, cl = price[:-1], price[1:]
    blocks = np.column_stack(
        [op, np.maximum(op, cl) + 1, np.minimum(op, cl) - 1, cl, np.ones(150)]
    ).reshape(5, 30, 5)
    end = blocks[1:, -1, 3]
    labels = np.select(
        [end > blocks[:-1, :, 1].max(1), end < blocks[:-1, :, 2].min(1)],
        [0, 1],
        default=2,
    )
    return dict(
        current=blocks[:-1],
        future=blocks[1:],
        starts=times[:-1].astype(str).to_numpy(dtype=str),
        labels=labels,
        train=np.zeros(4, dtype=bool),
    )


class ReplayStore:
    """Keep target bars on the server until the user asks for an outcome."""

    def __init__(self):
        self.demo = not REPLAY.exists()
        data = synthetic() if self.demo else read_pairs()
        use = ~data["train"]
        self.current, self.future, self.labels = [
            data[k][use] for k in ("current", "future", "labels")
        ]
        self.starts = data["starts"][use].tolist()
        self.info = {
            "source_sha256": "synthetic" if self.demo else MANIFEST["file"]["sha256"]
        }
        self.dates = sorted({t[:10] for t in self.starts})

    def records(self, index, future=False):
        """Return only one chosen block; outcomes require an explicit future flag."""
        start = pd.Timestamp(self.starts[index]) + pd.Timedelta(
            minutes=30 if future else 0
        )
        values = self.future[index] if future else self.current[index]
        return [
            dict(bar_open_time=t.isoformat(), **dict(zip(COLUMNS, map(float, row))))
            for t, row in zip(pd.date_range(start, periods=30, freq="min"), values)
        ]

    def options(self, day):
        """Expose available start times without returning any future price or label."""
        return [
            {"label": pd.Timestamp(t).strftime("%H:%M"), "value": int(i)}
            for i, t in enumerate(self.starts)
            if str(pd.Timestamp(t).date()) == day
        ]
