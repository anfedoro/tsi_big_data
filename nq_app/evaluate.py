"""Measure API correctness and latency; preserve raw evidence for Project 6."""

from copy import deepcopy
import importlib.metadata
import json
import platform
from time import perf_counter

import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
import torch

from nq_app import ROOT, STATE
from nq_app.data import ReplayStore
from nq_app.process import running_api
from nq_app.runtime import ModelRuntime, registry
from nq_forecast import CLASSES

OUT = STATE / "evaluation"


def invalid_requests(payload):
    """Construct small, explicit boundary failures from one otherwise valid request."""
    cases = {}

    def add(name, mutate):
        value = deepcopy(payload)
        mutate(value)
        cases[name] = value

    add("29 bars", lambda x: x["bars"].pop())
    add(
        "duplicate minute",
        lambda x: x["bars"][1].update(bar_open_time=x["bars"][0]["bar_open_time"]),
    )
    add(
        "missing minute",
        lambda x: x["bars"][4].update(bar_open_time=x["bars"][5]["bar_open_time"]),
    )
    add(
        "no timezone",
        lambda x: x["bars"][0].update(bar_open_time="2024-01-02T09:30:00"),
    )
    add("negative volume", lambda x: x["bars"][0].update(volume=-1))
    add("invalid OHLC", lambda x: x["bars"][0].update(high=1))
    add("zero price", lambda x: x["bars"][0].update(low=0))
    add("unknown model", lambda x: x.update(model_id="missing"))
    add("future target supplied", lambda x: x.update(next_close=100))
    add(
        "outside session",
        lambda x: [
            b.update(bar_open_time=t.isoformat())
            for b, t in zip(
                x["bars"],
                pd.date_range(
                    "2024-01-02 15:30", periods=30, freq="min", tz="America/New_York"
                ),
            )
        ],
    )
    add(
        "unfinished future input",
        lambda x: [
            b.update(bar_open_time=t.isoformat())
            for b, t in zip(
                x["bars"],
                pd.date_range(
                    "2099-01-05 09:30", periods=30, freq="min", tz="America/New_York"
                ),
            )
        ],
    )
    return cases


def check_correctness(store):
    """Compare all HTTP probabilities with direct CPU calls and saved development results."""
    rows, checks = [], []
    saved = pd.read_csv(ROOT / "artifacts/project_5/validation_predictions.csv")
    torch.set_num_threads(2)
    with (
        running_api() as url,
        httpx.Client(base_url=url, timeout=30, trust_env=False) as client,
    ):
        health = client.get("/health").json()
        for model_id, column in [
            ("continuous", "Continuous v1"),
            ("tokens", "Reference"),
        ]:
            direct = ModelRuntime(model_id)
            for i in range(len(store.starts)):
                payload = {"model_id": model_id, "bars": store.records(i)}
                response = client.post("/predict", json=payload)
                response.raise_for_status()
                result = response.json()
                expected = direct.predict(payload["bars"])
                probabilities = np.array([result["probabilities"][c] for c in CLASSES])
                local = np.array([expected["probabilities"][c] for c in CLASSES])
                old = saved.loc[i, [f"{column}:{c}" for c in CLASSES]].to_numpy(
                    dtype=float
                )
                np.testing.assert_allclose(probabilities, local, atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(probabilities, old, atol=1e-4, rtol=1e-4)
                for key in [
                    "input_start",
                    "forecast_start",
                    "forecast_end",
                    "current_high",
                    "current_low",
                    "prediction",
                    "model_sha256",
                ]:
                    assert result[key] == expected[key], key
                rows.append(
                    dict(
                        model_id=model_id,
                        input_start=result["input_start"],
                        actual=int(store.labels[i]),
                        direct_max_difference=float(abs(probabilities - local).max()),
                        saved_max_difference=float(abs(probabilities - old).max()),
                        **dict(zip(CLASSES, probabilities)),
                    )
                )
        payload = {"model_id": "continuous", "bars": store.records(0)}
        for name, value in invalid_requests(payload).items():
            response = client.post("/predict", json=value)
            assert response.status_code == 422, (name, response.text)
            checks.append(
                {
                    "case": name,
                    "status": response.status_code,
                    "detail": response.json()["detail"],
                }
            )
        for value in [float("nan"), float("inf")]:
            bad = deepcopy(payload)
            bad["bars"][0]["close"] = value
            response = client.post(
                "/predict",
                content=json.dumps(bad),
                headers={"Content-Type": "application/json"},
            )
            assert response.status_code == 422
            checks.append(
                {"case": str(value), "status": 422, "detail": response.json()["detail"]}
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "api_predictions.csv", index=False)
    (OUT / "invalid_requests.json").write_text(json.dumps(checks, indent=2) + "\n")
    metrics = []
    for name, group in table.groupby("model_id"):
        prob = group[CLASSES].to_numpy(dtype="float32")
        actual = group.actual.to_numpy()
        pred = prob.argmax(1)
        metrics.append(
            {
                "model_id": name,
                "examples": len(group),
                "accuracy": accuracy_score(actual, pred),
                "balanced_accuracy": balanced_accuracy_score(actual, pred),
                "macro_F1": f1_score(actual, pred, average="macro", zero_division=0),
                "log_loss": log_loss(actual, prob, labels=[0, 1, 2]),
                "max_direct_difference": group.direct_max_difference.max(),
                "max_saved_difference": group.saved_max_difference.max(),
            }
        )
    pd.DataFrame(metrics).to_csv(OUT / "accuracy.csv", index=False)
    return health, len(checks)


def benchmark(store):
    """Alternate variant order; retain client and server timing for every request."""
    samples, startups = [], []
    for repeat in range(3):
        order = [False, True] if repeat % 2 == 0 else [True, False]
        for reload in order:
            launch = perf_counter()
            with (
                running_api(reload) as url,
                httpx.Client(base_url=url, timeout=30, trust_env=False) as client,
            ):
                ready = (perf_counter() - launch) * 1000
                health = client.get("/health").json()
                mode = health["mode"]
                startups.append(
                    dict(
                        repeat=repeat,
                        mode=mode,
                        ready_ms=ready,
                        load_ms=health["startup_load_ms"],
                    )
                )
                for j in range(220):
                    # Cycle through the same complete inputs in both variants.
                    payload = {"model_id": "continuous", "bars": store.records(j % 32)}
                    start = perf_counter()
                    response = client.post("/predict", json=payload)
                    elapsed = (perf_counter() - start) * 1000
                    response.raise_for_status()
                    result = response.json()
                    if j >= 20:
                        samples.append(
                            dict(
                                repeat=repeat,
                                mode=mode,
                                request=j - 20,
                                input_id=j % 32,
                                client_ms=elapsed,
                                status=response.status_code,
                                **{
                                    f"{k}_ms": v for k, v in result["timing_ms"].items()
                                },
                            )
                        )
                    # Check variant equivalence outside the timed client interval.
                    if j == 20:
                        expected = ModelRuntime("continuous").predict(payload["bars"])
                        np.testing.assert_allclose(
                            list(result["probabilities"].values()),
                            list(expected["probabilities"].values()),
                            atol=1e-6,
                            rtol=1e-6,
                        )
    data = pd.DataFrame(samples)
    data.to_csv(OUT / "latency_raw.csv", index=False)
    pd.DataFrame(startups).to_csv(OUT / "startup_raw.csv", index=False)
    summary = []
    for mode, g in data.groupby("mode"):
        summary.append(
            dict(
                mode=mode,
                requests=len(g),
                client_p50_ms=g.client_ms.median(),
                client_p95_ms=g.client_ms.quantile(0.95),
                handler_p50_ms=g.handler_total_ms.median(),
                load_p50_ms=g.model_load_ms.median(),
                validation_p50_ms=g.validation_ms.median(),
                features_p50_ms=g.features_ms.median(),
                forward_p50_ms=g.forward_ms.median(),
            )
        )
    pd.DataFrame(summary).to_csv(OUT / "latency_summary.csv", index=False)


def main():
    """Run the bounded, single-client experiment; do not train or modify weights."""
    OUT.mkdir(parents=True, exist_ok=True)
    store = ReplayStore()
    if store.demo or __import__("os").getenv("NQ_TRAINED") == "1":
        raise ValueError(
            "Prepare Kaggle pairs and use the original checkpoints for comparison."
        )
    health, failures = check_correctness(store)
    benchmark(store)
    summary = {
        "date": __import__("datetime").date.today().isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cpu_threads": 2,
        "versions": {
            n: importlib.metadata.version(n)
            for n in ["torch", "fastapi", "uvicorn", "httpx", "dash", "plotly"]
        },
        "validation_pairs": len(store.starts),
        "model_count": 2,
        "invalid_cases": failures,
        "benchmark": {
            "warmup_per_run": 20,
            "measured_per_run": 200,
            "repeats": 3,
            "client_concurrency": 1,
        },
        "health": health,
        "limitations": [
            "One machine; not a concurrent load test.",
            "Previously inspected development split; not a new future-period accuracy estimate.",
            "Startup readiness includes interpreter imports and polling granularity.",
        ],
    }
    (OUT / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(pd.read_csv(OUT / "accuracy.csv").to_string(index=False))
    print(pd.read_csv(OUT / "latency_summary.csv").to_string(index=False))


if __name__ == "__main__":
    main()
