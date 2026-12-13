"""One shared poller for the local recent-data dashboard."""

from datetime import datetime
import json
import logging
import os
from threading import Event, Lock, Thread

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import dcc, html, Input, Output, ctx

from nq_app.recent import NY, refresh, snapshot


def panel():
    return html.Div(
        [
            html.Div("YAHOO FINANCE / NQ=F / NEW YORK", className="eyebrow"),
            html.H2("Recent minutes and recorded forecasts"),
            html.P(
                "Quotes may be delayed. Each forecast uses 30 completed minutes. Only outcomes observed after issue enter the score.",
                className="muted",
            ),
            html.Button(
                "Refresh now", id="refresh", disabled=bool(os.getenv("NQ_OFFLINE"))
            ),
            dcc.Interval(id="poll", interval=15000),
            html.Div(id="feed-status", role="status", className="status"),
            dcc.Graph(id="recent-chart", config={"displaylogo": False}),
            html.Div(id="recent-quality", className="metrics"),
            html.Div(id="ledger", className="table-scroll"),
            html.P(
                "The ledger is shared on this installation. It includes the actual issue time. Late forecasts have less than 30 minutes remaining. A missing target minute leaves the result pending.",
                className="note muted",
            ),
        ],
        id="recent",
        className="panel",
        style={"display": "none"},
    )


def attach(app, api_url):
    """Avoid making a separate provider request per browser or on every repaint."""
    wake = Event()
    gate = Lock()
    status = [
        "Offline mode. Showing stored data only."
        if os.getenv("NQ_OFFLINE")
        else "Waiting for Yahoo Finance."
    ]

    def worker():
        while True:
            try:
                status[0] = refresh(api_url)
            except Exception as exc:
                status[0] = (
                    f"Yahoo update failed ({type(exc).__name__}). Showing cached data only."
                )
                logging.warning(status[0])
            wake.wait(60)
            wake.clear()

    if not os.getenv("NQ_OFFLINE"):
        Thread(target=worker, daemon=True).start()

    @app.callback(
        Output("replay", "style"), Output("recent", "style"), Input("mode", "value")
    )
    def switch(mode):
        hidden = {"display": "none"}
        return ({}, hidden) if mode == "replay" else (hidden, {})

    @app.callback(
        Output("feed-status", "children"),
        Output("recent-chart", "figure"),
        Output("recent-quality", "children"),
        Output("ledger", "children"),
        Input("poll", "n_intervals"),
        Input("refresh", "n_clicks"),
        Input("model", "value"),
        Input("mode", "value"),
    )
    def update(tick, clicks, model, mode):
        if mode != "recent":
            return "", go.Figure(), [], []
        if ctx.triggered_id == "refresh" and not os.getenv("NQ_OFFLINE"):
            wake.set()
        rows, bars = snapshot(model)
        figure = go.Figure()
        last = "No stored minutes."
        if bars:
            times = [pd.Timestamp(b[0], unit="s", tz=NY) for b in bars]
            last = f"Chart ends at {times[-1]:%Y-%m-%d %H:%M %Z}."
            figure.add_trace(
                go.Candlestick(
                    x=[t.strftime("%m-%d %H:%M") for t in times],
                    open=[b[1] for b in bars],
                    high=[b[2] for b in bars],
                    low=[b[3] for b in bars],
                    close=[b[4] for b in bars],
                    increasing_line_color="#117b73",
                    decreasing_line_color="#bc4d39",
                )
            )
            figure.update_xaxes(type="category", nticks=8)
        figure.update_layout(
            template="plotly_white",
            height=370,
            xaxis_rangeslider_visible=False,
            margin=dict(l=65, t=20, b=60, r=15),
            yaxis_title="NQ price",
        )
        done = [(json.loads(r["result"]), r["actual"]) for r in rows if r["actual"]]
        scores = [f"Evaluated {len(done)}", f"Pending {len(rows) - len(done)}"]
        if done:
            accuracy = np.mean([r["prediction"] == y for r, y in done])
            loss = np.mean(
                [-np.log(max(r["probabilities"][y], 1e-12)) for r, y in done]
            )
            baseline = np.mean([y == "inside" for r, y in done])
            scores += [
                f"Accuracy {accuracy:.1%}",
                f"Always inside {baseline:.1%}",
                f"Log loss {loss:.4f}",
            ]
        head = [
            "Issued (NY)",
            "Target end",
            "Prediction",
            "Above / below / inside",
            "Outcome",
        ]
        body = []
        for row in rows[:30]:
            r = json.loads(row["result"])
            cells = [
                row["created"][:19].replace("T", " "),
                r["forecast_end"][11:16],
                r["prediction"],
                " / ".join(
                    f"{r['probabilities'][k]:.1%}" for k in ("above", "below", "inside")
                ),
                row["actual"] or "pending",
            ]
            body.append(html.Tr([html.Td(c) for c in cells]))
        table = (
            html.Table(
                [html.Thead(html.Tr([html.Th(h) for h in head])), html.Tbody(body)]
            )
            if body
            else html.P(
                "No forecasts recorded for this model yet. Past intervals are never backfilled."
            )
        )
        return status[0] + " " + last, figure, [html.Span(s) for s in scores], table
