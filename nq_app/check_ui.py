"""Exercise the replay state through the real API without inventing user feedback."""

import json
from nq_app import ROOT, STATE
from nq_app.dashboard import ReplayController, candle_figure
from nq_app.data import ReplayStore
from nq_app.process import running_api


def main():
    """Record behavioral checks; visual heuristic findings are documented separately."""
    store = ReplayStore()
    checks = []

    def record(name, condition):
        assert condition, name
        checks.append({"check": name, "passed": True})

    with running_api() as url:
        a = ReplayController(store, url)
        b = ReplayController(store, url)
        a.select(0, "continuous")
        try:
            a.reveal()
        except ValueError:
            record("Reveal without forecast is rejected", True)
        else:
            raise AssertionError("Premature reveal accepted")
        fig = candle_figure(store, 0, False)
        record(
            "Before reveal: exactly 30 plotted candles and one price trace",
            len(fig.data) == 1 and len(fig.data[0].x) == 30,
        )
        record(
            "Before forecast: no probabilities or actual outcome in state",
            a.active is None and not a.history,
        )
        a.forecast()
        record(
            "New forecast is pending and excluded from quality",
            a.summary("continuous")["resolved"] == 0
            and a.summary("continuous")["pending"] == 1,
        )
        record(
            "Future outcome is absent from prediction response",
            "actual" not in a.history[a.active]["forecast"]
            and a.history[a.active]["actual"] is None,
        )
        record(
            "A separate session has an empty history",
            b.summary("continuous")["forecasts"] == 0,
        )
        a.reveal()
        key = a.active
        record(
            "Reveal gives the stored historical target class",
            a.history[key]["actual"] == ["above", "below", "inside"][store.labels[0]],
        )
        fig = candle_figure(store, 0, True)
        record(
            "After reveal: two distinct 30-minute traces",
            len(fig.data) == 2 and all(len(t.x) == 30 for t in fig.data),
        )
        a.forecast()
        a.reveal()
        record(
            "Repeated forecast and reveal do not duplicate observations",
            a.summary("continuous")["forecasts"] == 1
            and a.summary("continuous")["resolved"] == 1,
        )
        a.select(1, "continuous")
        record(
            "Changing interval clears visible forecast and outcome",
            a.active is None and not a.revealed,
        )
        a.select(0, "tokens")
        a.forecast()
        a.reveal()
        record(
            "Model histories and denominators stay separate",
            a.summary("tokens")["resolved"] == 1
            and a.summary("continuous")["resolved"] == 1,
        )
        a.select(2, "tokens")
        record(
            "A new selection starts with hidden outcome",
            a.active is None and not a.revealed,
        )
        broken = ReplayController(store, "http://127.0.0.1:1")
        broken.select(0, "continuous")
        try:
            broken.forecast()
        except Exception:
            record(
                "API failure does not create a fabricated history row",
                not broken.history and broken.active is None,
            )
        else:
            raise AssertionError("Expected unavailable API")
    out = STATE / "ui"
    out.mkdir(parents=True, exist_ok=True)
    (out / "interaction_checks.json").write_text(
        json.dumps(
            {
                "date": __import__("datetime").date.today().isoformat(),
                "method": "Automated behavior checks against real HTTP API; not a user test.",
                "checks": checks,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{len(checks)} interaction checks passed.")


if __name__ == "__main__":
    main()
