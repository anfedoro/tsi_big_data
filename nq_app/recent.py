"""Yahoo NQ=F ingestion, durable forecast ledger and delayed outcome matching."""

from contextlib import contextmanager
import json
import logging
import sqlite3

import httpx
import numpy as np
import pandas as pd

from nq_app import STATE
from nq_app.data import NY
from nq_forecast import COLUMNS

URL = "https://query1.finance.yahoo.com/v8/finance/chart/NQ%3DF"
DB = STATE / "recent.sqlite3"
STEP = pd.Timedelta(minutes=30)


@contextmanager
def database(path=DB):
    """Use one transaction per write and release the connection after every poll."""
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS bars(
          t INTEGER PRIMARY KEY, op REAL, hi REAL, lo REAL, cl REAL, volume REAL);
        CREATE TABLE IF NOT EXISTS forecasts(
          start INTEGER, sha TEXT, created TEXT, model TEXT, input TEXT, result TEXT,
          actual TEXT, next_close REAL, resolved TEXT, PRIMARY KEY(start, sha));
        """)
        with db:
            yield db
    finally:
        db.close()


def parse(payload, now):
    """Treat Yahoo epochs as bar opens. Exclude unfinished, ambiguous and invalid rows."""
    result = payload["chart"]["result"][0]
    meta = result["meta"]
    if meta["symbol"] != "NQ=F" or meta["dataGranularity"] != "1m":
        raise ValueError("Unexpected Yahoo instrument or interval.")
    quote = result["indicators"]["quote"][0]
    frame = pd.DataFrame(
        {key: quote[key] for key in COLUMNS},
        index=pd.to_datetime(result["timestamp"], unit="s", utc=True),
    )
    frame.index = frame.index.tz_convert(NY)
    t = frame.index
    valid = (
        (t.weekday < 5)
        & (t.hour * 60 + t.minute >= 570)
        & (t.hour * 60 + t.minute < 960)
        & (t.second == 0)
        & (t + pd.Timedelta(minutes=1) <= now)
        & ~t.duplicated(keep=False)
    )
    frame = frame.loc[valid].apply(pd.to_numeric, errors="coerce").dropna().sort_index()
    values = frame.to_numpy(dtype=float)
    op, hi, lo, cl, volume = values.T
    ok = (
        np.isfinite(values).all(1)
        & (lo > 0)
        & (volume >= 0)
        & (hi >= np.maximum(op, cl))
        & (lo <= np.minimum(op, cl))
    )
    return frame.loc[ok]


def fetch(now):
    response = httpx.get(
        URL,
        params={"interval": "1m", "range": "5d", "includePrePost": "true"},
        headers={"User-Agent": "Mozilla/5.0 (NQ coursework)"},
        timeout=12,
    )
    response.raise_for_status()
    frame = parse(response.json(), now)
    if frame.empty:
        raise ValueError("No complete Yahoo daytime minutes.")
    return frame


def block(db, start):
    """Only accept the full 30-minute grid. Never fill gaps with synthetic prices."""
    ts = int(start.timestamp())
    rows = db.execute(
        "SELECT * FROM bars WHERE t>=? AND t<? ORDER BY t", (ts, ts + 1800)
    ).fetchall()
    if [r[0] for r in rows] != list(range(ts, ts + 1800, 60)):
        return []
    return [
        dict(
            bar_open_time=pd.Timestamp(r[0], unit="s", tz=NY).isoformat(),
            **dict(zip(COLUMNS, tuple(r)[1:])),
        )
        for r in rows
    ]


def ingest(frame, now, path=DB):
    """Store accepted minutes and resolve prior forecasts only after the target closes."""
    with database(path) as db:
        db.executemany(
            "INSERT OR REPLACE INTO bars VALUES(?,?,?,?,?,?)",
            [
                (int(t.timestamp()), *map(float, values))
                for t, values in zip(frame.index, frame.to_numpy())
            ],
        )
        pending = db.execute("SELECT * FROM forecasts WHERE actual IS NULL").fetchall()
        for row in pending:
            target = pd.Timestamp(row["start"], unit="s", tz=NY) + STEP
            if target + STEP > now:
                continue
            bars = block(db, target)
            if not bars:
                continue
            close = bars[-1]["close"]
            result = json.loads(row["result"])
            actual = (
                "above"
                if close > result["current_high"]
                else "below"
                if close < result["current_low"]
                else "inside"
            )
            db.execute(
                "UPDATE forecasts SET actual=?, next_close=?, resolved=? WHERE start=? AND sha=?",
                (actual, close, now.isoformat(), row["start"], row["sha"]),
            )


def issue(api_url, now, path=DB, clock=lambda: pd.Timestamp.now(tz=NY)):
    """Create forecasts only during the still-open target window, never backfill them."""
    start = now.tz_convert(NY).floor("30min") - STEP
    if start.weekday() >= 5 or not 570 <= start.hour * 60 + start.minute <= 900:
        return 0
    count = 0
    with database(path) as db:
        bars = block(db, start)
        if not bars:
            return 0
        with httpx.Client(base_url=api_url, trust_env=False, timeout=12) as client:
            models = client.get("/health").raise_for_status().json()["models"]
            for model, info in models.items():
                key = (int(start.timestamp()), info["sha256"])
                if db.execute(
                    "SELECT 1 FROM forecasts WHERE start=? AND sha=?", key
                ).fetchone():
                    continue
                result = (
                    client.post("/predict", json={"model_id": model, "bars": bars})
                    .raise_for_status()
                    .json()
                )
                created = clock()
                if created >= start + 2 * STEP:
                    break
                if (
                    result["model_sha256"] != key[1]
                    or pd.Timestamp(result["input_start"]) != start
                ):
                    raise ValueError("The reply does not match the requested block.")
                count += db.execute(
                    "INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?,?,?,NULL,NULL,NULL)",
                    (
                        *key,
                        created.isoformat(),
                        model,
                        json.dumps(bars),
                        json.dumps(result),
                    ),
                ).rowcount
    return count


def refresh(api_url):
    now = pd.Timestamp.now(tz=NY)
    frame = fetch(now)
    ingest(frame, now)
    added = issue(api_url, now)
    message = f"Last accepted minute {frame.index[-1]:%Y-%m-%d %H:%M %Z}. Added {added} forecasts."
    logging.info(message)
    return message


def snapshot(model, path=DB):
    """Keep results for each checkpoint separate, including after a refit."""
    from nq_app.runtime import registry

    sha = registry()[0][model]["sha256"]
    with database(path) as db:
        rows = db.execute(
            "SELECT * FROM forecasts WHERE sha=? ORDER BY start DESC", (sha,)
        ).fetchall()
        candles = db.execute("SELECT * FROM bars ORDER BY t DESC LIMIT 90").fetchall()
    return [dict(row) for row in rows], list(reversed(candles))
