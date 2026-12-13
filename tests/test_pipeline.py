"""Small deterministic tests. No network, market history or model execution required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import pandas as pd
from nq_app.data import NY, make_pairs, synthetic
from nq_app.recent import parse, database, ingest, block, issue, snapshot
from nq_app.runtime import registry, validate_bars
from nq_forecast import COLUMNS


def example():
    return pd.DataFrame(
        synthetic()["current"].reshape(-1, 5),
        columns=COLUMNS,
        index=pd.date_range("2025-01-02 09:30", periods=120, freq="min", tz=NY),
    )


class PipelineTests(unittest.TestCase):
    def test_alignment_and_no_bridge(self):
        df = example()
        df["timestamp ET"] = (df.index + pd.Timedelta(minutes=1)).strftime(
            "%m/%d/%Y %H:%M"
        )
        pairs = make_pairs(df)
        self.assertEqual(len(pairs["train"]), 3)
        self.assertEqual(pairs["starts"][0][11:16], "09:30")
        self.assertEqual(len(make_pairs(df.drop(df.index[32]))["train"]), 1)
        with self.assertRaises(ValueError):
            make_pairs(pd.concat([df, df.tail(1)]))

    def test_yahoo_ambiguous_and_incomplete_minutes(self):
        df = example()
        t = df.index[0]
        data = {
            "meta": {"symbol": "NQ=F", "dataGranularity": "1m"},
            "timestamp": [int(x.timestamp()) for x in df.index],
            "indicators": {"quote": [df.to_dict("list")]},
        }
        data["timestamp"][2] = data["timestamp"][1]
        data["indicators"]["quote"][0]["high"][5] = None
        bars = parse(
            {"chart": {"result": [data]}}, t + pd.Timedelta(minutes=30, seconds=25)
        )
        self.assertEqual(len(bars), 27)
        self.assertNotIn(t + pd.Timedelta(minutes=30), bars.index)

    @patch("nq_app.recent.httpx.Client")
    def test_pending_restart_and_boundary(self, client):
        df = example()
        now = df.index[30]
        models = registry()[0]
        sha = models["continuous"]["sha256"]
        stub = client.return_value.__enter__.return_value
        stub.get.return_value.raise_for_status.return_value.json.return_value = {
            "models": {"continuous": models["continuous"]}
        }
        # Closing exactly on a boundary must be counted as inside.
        df.loc[df.index[59], "close"] = df.iloc[:30].high.max()
        response = {
            "input_start": df.index[0].isoformat(),
            "model_sha256": sha,
            "current_high": df.iloc[:30].high.max(),
            "current_low": df.iloc[:30].low.min(),
        }
        stub.post.return_value.raise_for_status.return_value.json.return_value = (
            response
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.db"
            ingest(df.iloc[:30], now, path)
            self.assertEqual(issue("local", now, path, lambda: now), 1)
            self.assertEqual(issue("local", now, path, lambda: now), 0)
            self.assertEqual(len(stub.post.call_args.kwargs["json"]["bars"]), 30)
            ingest(df.iloc[31:60], df.index[60], path)
            self.assertIsNone(snapshot("continuous", path)[0][0]["actual"])
            ingest(df.iloc[30:31], df.index[60], path)
            self.assertEqual(snapshot("continuous", path)[0][0]["actual"], "inside")
            self.assertEqual(snapshot("tokens", path)[0], [])
            self.assertEqual(
                issue("local", now + pd.Timedelta(days=2), path, lambda: now), 0
            )

    def test_reject_broken_input(self):
        df = example().iloc[:30].copy()
        df["bar_open_time"] = df.index
        bars = df.to_dict("records")
        validate_bars(bars)
        bars[1]["bar_open_time"] = bars[0]["bar_open_time"]
        with self.assertRaises(ValueError):
            validate_bars(bars)
