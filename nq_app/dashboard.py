"""Dash historical replay interface: uv run python -m nq_app.dashboard."""

import argparse
import os
import secrets
from collections import OrderedDict
from threading import RLock

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, ctx, dcc, html
from flask import session

from nq_app import monitor
from nq_app.data import ReplayStore
from nq_app.runtime import registry
from nq_forecast import CLASSES


class ReplayController:
    """Keep forecast history and undisclosed outcomes on the server for one session."""

    def __init__(self, store, api_url):
        self.store, self.api_url = store, api_url
        self.selection = None
        self.active = None
        self.revealed = False
        self.history = {}

    def select(self, index, model_id):
        """Changing either control clears the visible forecast and future block."""
        index = int(index)
        if not 0 <= index < len(self.store.starts) or model_id not in [
            "continuous",
            "tokens",
        ]:
            raise ValueError("Select an available interval and model.")
        selection = (index, model_id)
        if selection != self.selection:
            self.selection = selection
            self.active = None
            self.revealed = False

    def forecast(self):
        """Send only current candles to the real REST endpoint and deduplicate results."""
        index, model_id = self.selection
        with httpx.Client(timeout=15, trust_env=False) as client:
            response = client.post(
                self.api_url + "/predict",
                json={"model_id": model_id, "bars": self.store.records(index)},
            )
            response.raise_for_status()
            result = response.json()
        if result["model_id"] != model_id or pd.Timestamp(
            result["input_start"]
        ) != pd.Timestamp(self.store.starts[index]):
            raise ValueError("The API response does not match the selected example.")
        key = f"{self.store.info['source_sha256']}:{result['input_start']}:{result['model_sha256']}"
        if key not in self.history:
            self.history[key] = {
                "index": index,
                "forecast": result,
                "actual": None,
                "next_close": None,
            }
        self.active = key
        self.revealed = False
        return result

    def reveal(self):
        """Evaluate the stored forecast only after a separate reveal action."""
        if self.active is None:
            raise ValueError("Run Forecast before revealing the next interval.")
        entry = self.history[self.active]
        result = entry["forecast"]
        index = entry["index"]
        if (index, result["model_id"]) != self.selection:
            raise ValueError(
                "Selection changed; create a forecast for the current interval."
            )
        price = float(self.store.future[index, -1, 3])
        actual = (
            "above"
            if price > result["current_high"]
            else "below"
            if price < result["current_low"]
            else "inside"
        )
        entry["actual"], entry["next_close"] = actual, price
        self.revealed = True
        return actual

    def summary(self, model_id):
        """Count unique resolved examples per model; exclude pending outcomes from quality."""
        entries = [
            e for e in self.history.values() if e["forecast"]["model_id"] == model_id
        ]
        resolved = [e for e in entries if e["actual"] is not None]
        return {
            "forecasts": len(entries),
            "resolved": len(resolved),
            "pending": len(entries) - len(resolved),
            "accuracy": float(
                np.mean([e["forecast"]["prediction"] == e["actual"] for e in resolved])
            )
            if resolved
            else None,
            "log_loss": float(
                np.mean(
                    [
                        -np.log(max(e["forecast"]["probabilities"][e["actual"]], 1e-12))
                        for e in resolved
                    ]
                )
            )
            if resolved
            else None,
        }


def candle_figure(store, index, reveal=False):
    """Build a figure containing only information explicitly visible at this stage."""
    current = store.records(index)
    future = store.records(index, True) if reveal else []
    fig = go.Figure()
    for name, bars in [
        ("Input half-hour", current),
        ("Observed next half-hour", future),
    ]:
        if bars:
            fig.add_trace(
                go.Candlestick(
                    x=[b["bar_open_time"][11:16] for b in bars],
                    open=[b["open"] for b in bars],
                    high=[b["high"] for b in bars],
                    low=[b["low"] for b in bars],
                    close=[b["close"] for b in bars],
                    name=name,
                    increasing_line_color="#117b73",
                    decreasing_line_color="#bc4d39",
                )
            )
    high = max(b["high"] for b in current)
    low = min(b["low"] for b in current)
    fig.add_hline(
        y=high,
        line_dash="dash",
        line_color="#526b8b",
        annotation_text=f"Current high {high:,.2f}",
    )
    fig.add_hline(
        y=low,
        line_dash="dot",
        line_color="#526b8b",
        annotation_text=f"Current low {low:,.2f}",
    )
    visible_times = [b["bar_open_time"][11:16] for b in current + future]
    fig.update_xaxes(tickmode="array", tickvals=visible_times[::5], tickangle=0)
    fig.update_layout(
        template="plotly_white",
        height=410,
        margin=dict(l=60, r=35, t=40, b=55),
        xaxis_title="Minute opening time | America/New_York",
        yaxis_title="NQ price (index points)",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.12),
        font=dict(family="Arial", color="#23344b"),
        paper_bgcolor="white",
    )
    return fig


def create_app(api_url="http://127.0.0.1:8060"):
    """Create a local single-process application with session-isolated server state."""
    store = ReplayStore()
    app = Dash(__name__, title="NQ | Forecast replay")
    app.server.secret_key = os.environ.get("NQ_SESSION_SECRET") or secrets.token_hex(32)
    app.server.config.update(
        SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax"
    )
    sessions = OrderedDict()
    lock = RLock()

    @app.server.before_request
    def identify_session():
        if "replay_id" not in session:
            session["replay_id"] = secrets.token_hex(16)

    app.index_string = """<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>body{margin:0;background:#f2f5f8;color:#23344b;font-family:Arial,sans-serif}main{max-width:1180px;margin:auto;padding:28px}h1{font-size:30px;margin:9px 0}h2{font-size:17px;margin:0 0 16px}.eyebrow{font-size:12px;letter-spacing:2px;color:#527087}.muted{color:#58697c;line-height:1.55}.panel{background:white;border:1px solid #dce4ec;border-radius:10px;padding:20px;margin-top:18px}.controls{display:grid;grid-template-columns:1fr 1fr;gap:18px}label{display:block;font-size:13px;font-weight:bold;margin-bottom:8px}button{border:0;border-radius:5px;padding:12px 20px;margin:14px 10px 0 0;cursor:pointer;background:#163e61;color:white;font-size:14px}button.secondary{background:#e8eef4;color:#163e61}button:disabled{opacity:.5;cursor:not-allowed}button:focus-visible{outline:3px solid #db9f25;outline-offset:3px}.results{display:grid;grid-template-columns:2fr 1fr;gap:20px}.prob{margin:15px 0}.prob progress{width:100%;accent-color:#117b73}.status{padding:12px 0;line-height:1.5}.metrics{display:flex;gap:24px;flex-wrap:wrap;font-size:14px}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:10px;border-bottom:1px solid #e1e7ed}.table-scroll{overflow:auto}.note{font-size:13px;line-height:1.6}a{color:#145c85}@media(max-width:760px){main{padding:14px}.controls,.results{grid-template-columns:1fr}h1{font-size:25px}}</style></head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""
    source = (
        "Synthetic demonstration | generated prices"
        if store.demo
        else "Kaggle | historical validation dates, 2022-2025"
    )
    app.layout = html.Main(
        [
            html.Div("NQ / MARKET RESEARCH", className="eyebrow"),
            html.H1("Where does the next half-hour close?"),
            html.P(
                "Compare the next close with the current high and low. All times are in New York.",
                className="muted",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Data source", htmlFor="mode"),
                            dcc.RadioItems(
                                [
                                    {"label": " Replay", "value": "replay"},
                                    {"label": " Recent Yahoo data", "value": "recent"},
                                ],
                                value="replay",
                                id="mode",
                                inline=True,
                                labelStyle={
                                    "marginRight": "18px",
                                    "display": "inline-block",
                                },
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Label("Model", htmlFor="model"),
                            dcc.Dropdown(
                                [
                                    {"label": v["name"], "value": k}
                                    for k, v in registry()[0].items()
                                ],
                                "continuous",
                                id="model",
                                clearable=False,
                            ),
                        ]
                    ),
                ],
                className="panel controls",
            ),
            monitor.panel(),
            html.Div(
                [
                    html.Div(
                        [
                            html.P(source, className="eyebrow"),
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            html.Label("Trading date", htmlFor="day"),
                                            dcc.Dropdown(
                                                store.dates,
                                                store.dates[0],
                                                id="day",
                                                clearable=False,
                                            ),
                                        ]
                                    ),
                                    html.Div(
                                        [
                                            html.Label(
                                                "Input starts (New York)",
                                                htmlFor="block",
                                            ),
                                            dcc.Dropdown(id="block", clearable=False),
                                        ]
                                    ),
                                ],
                                className="controls",
                            ),
                            html.Button("Forecast", id="forecast", n_clicks=0),
                            html.Button(
                                "Reveal outcome",
                                id="reveal",
                                n_clicks=0,
                                disabled=True,
                                className="secondary",
                            ),
                            dcc.Loading(
                                html.Div(
                                    id="status", role="status", className="status"
                                ),
                                type="dot",
                            ),
                        ],
                        className="panel",
                    ),
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.H2("Minute candles"),
                                    dcc.Graph(
                                        id="candles", config={"displaylogo": False}
                                    ),
                                ],
                                className="panel",
                            ),
                            html.Div(
                                [
                                    html.H2("Next close probabilities"),
                                    html.P(
                                        "Above the current high, below the current low, or inside including equality.",
                                        className="note",
                                    ),
                                    html.Div(id="probabilities"),
                                    html.P(
                                        "The largest probability is a model output, not a trading recommendation.",
                                        className="note muted",
                                    ),
                                ],
                                className="panel",
                            ),
                        ],
                        className="results",
                    ),
                    html.Div(
                        [
                            html.H2("This session | selected model"),
                            html.Div(id="metrics", className="metrics"),
                            html.P(
                                "Quality uses revealed outcomes only. Repeating the same example does not add another observation.",
                                className="note muted",
                            ),
                            html.Div(id="history", className="table-scroll"),
                        ],
                        className="panel",
                    ),
                    html.P(
                        "Replay scores cover selected examples only. This browser history resets when the process restarts.",
                        className="note muted",
                    ),
                ],
                id="replay",
            ),
        ]
    )
    monitor.attach(app, api_url)

    @app.callback(
        Output("block", "options"), Output("block", "value"), Input("day", "value")
    )
    def choose_day(day):
        """Restrict selection to complete input-target pairs on the chosen day."""
        options = store.options(day)
        return options, options[0]["value"] if options else None

    @app.callback(
        Output("candles", "figure"),
        Output("probabilities", "children"),
        Output("status", "children"),
        Output("history", "children"),
        Output("metrics", "children"),
        Output("reveal", "disabled"),
        Input("block", "value"),
        Input("model", "value"),
        Input("forecast", "n_clicks"),
        Input("reveal", "n_clicks"),
    )
    def interact(index, model_id, forecast_clicks, reveal_clicks):
        """Apply one action and derive the visible screen from server-owned state."""
        if index is None:
            return go.Figure(), [], "Choose an available interval.", [], [], True
        with lock:
            sid = session["replay_id"]
            if sid not in sessions:
                sessions[sid] = ReplayController(store, api_url)
                if len(sessions) > 128:
                    sessions.popitem(last=False)
            sessions.move_to_end(sid)
            controller = sessions[sid]
            controller.select(index, model_id)
            message = "Ready. Only the completed input half-hour is visible."
            try:
                if ctx.triggered_id == "forecast":
                    controller.forecast()
                elif ctx.triggered_id == "reveal":
                    controller.reveal()
            except (httpx.HTTPError, ValueError):
                controller.active = None
                controller.revealed = False
                message = "Forecast unavailable. Check that the local API is running, then try Forecast again."
            entry = controller.history.get(controller.active)
            probabilities = []
            if entry:
                result = entry["forecast"]
                for name in CLASSES:
                    value = result["probabilities"][name]
                    probabilities.append(
                        html.Div(
                            [
                                html.Div(f"{name.title()}: {value:.1%}"),
                                html.Progress(
                                    value=value,
                                    max=1,
                                    **{"aria-label": f"{name} probability"},
                                ),
                            ],
                            className="prob",
                        )
                    )
                message = f"Forecast: {result['prediction']}. Target {result['forecast_start'][11:16]}-{result['forecast_end'][11:16]} New York. Model {result['model_sha256'][:12]}."
                if controller.revealed:
                    message += f" Observed: {entry['actual']}; next close {entry['next_close']:,.2f}."
                elif entry["actual"] is not None:
                    message += " Next interval hidden again; this example is already evaluated in history."
                else:
                    message += " Outcome remains hidden."
            else:
                probabilities = html.P(
                    "Run Forecast to see the three probabilities.", className="muted"
                )
            summary = controller.summary(model_id)
            metrics = [
                html.Span(f"Unique forecasts: {summary['forecasts']}"),
                html.Span(f"Evaluated: {summary['resolved']}"),
                html.Span(f"Pending: {summary['pending']}"),
                html.Span(
                    "Accuracy: -"
                    if summary["accuracy"] is None
                    else f"Accuracy: {summary['accuracy']:.1%}"
                ),
                html.Span(
                    "Log loss: -"
                    if summary["log_loss"] is None
                    else f"Log loss: {summary['log_loss']:.4f}"
                ),
            ]
            history = []
            for e in reversed(list(controller.history.values())):
                f = e["forecast"]
                if f["model_id"] == model_id:
                    history.append(
                        html.Tr(
                            [
                                html.Td(f["input_start"][:16].replace("T", " ")),
                                html.Td(f["prediction"]),
                                html.Td(
                                    " / ".join(
                                        f"{f['probabilities'][c]:.3f}" for c in CLASSES
                                    )
                                ),
                                html.Td(e["actual"] or "pending"),
                            ]
                        )
                    )
            table = html.Table(
                [
                    html.Thead(
                        html.Tr(
                            [
                                html.Th(t)
                                for t in [
                                    "Input (New York)",
                                    "Prediction",
                                    "P above / below / inside",
                                    "Observed",
                                ]
                            ]
                        )
                    ),
                    html.Tbody(history),
                ]
            )
            return (
                candle_figure(store, int(index), controller.revealed),
                probabilities,
                message,
                table,
                metrics,
                entry is None,
            )

    return app


def main():
    """Start the local UI against an already-running prediction API."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8061)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--api-url", default="http://127.0.0.1:8060")
    args = parser.parse_args()
    from waitress import serve

    serve(create_app(args.api_url).server, host=args.host, port=args.port, threads=4)


if __name__ == "__main__":
    main()
