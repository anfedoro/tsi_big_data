# NQ half-hour forecast monitor

Choose a completed 30-minute block of E-mini Nasdaq-100 futures. The application estimates whether the **next closing price** will be above the current high, below the current low or inside the range. Touching a boundary counts as inside. The dashboard compares two saved PyTorch models with observed outcomes. This coursework examines the reliability of that process. The model rarely predicts a breakout.

## Start with Docker Compose

Use Docker with Linux containers and Docker Compose. Run this command from the repository directory.

```sh
docker compose up
```

Open [http://127.0.0.1:8061](http://127.0.0.1:8061). Allow a few minutes for the first download. Use Ctrl+C to stop the service, or use `docker compose up -d` and `docker compose down` for a background run.

Only [compose.yaml](https://raw.githubusercontent.com/anfedoro/tsi_big_data/main/compose.yaml) is needed. You can save it in an empty directory and run the same command there. Compose pulls `ghcr.io/anfedoro/tsi_big_data_coursework:1.0.0` for Linux AMD64 or ARM64. The image includes Python and both models. The dashboard listens on the local computer. A named volume keeps observations and predictions between runs. Reuse the same directory to keep the same Compose project.

If the registry is unavailable, the [release archives](https://github.com/anfedoro/tsi_big_data/releases/latest) include an [offline installation option](docs/release.md) with a separate Compose file for locally loaded images.

## Run from source

Use [uv](https://docs.astral.sh/uv/) with Python 3.13.

```sh
git clone https://github.com/anfedoro/tsi_big_data.git
cd tsi_big_data
uv sync --locked
uv run python -m nq_app serve
```

Open [the dashboard](http://127.0.0.1:8061). The launcher owns a private FastAPI process and a Waitress server. Stop both with Ctrl+C. A normal first start tries the [Kaggle snapshot](https://www.kaggle.com/datasets/tgtanalytics/nq-futures-1min-bar-2022-2025), checks its SHA-256 and prepares 8,983 consecutive pairs. It also starts a Yahoo NQ=F poller. No training runs on startup.

For an offline demonstration use `uv run python -m nq_app serve --offline`. Without prepared data, the clearly labelled synthetic mode provides four generated examples. This fallback is also used when the first download fails. Synthetic examples are excluded from the recorded study. To use a manual download, run `uv run python -m nq_app prepare --csv /path/to/Dataset_NQ_1min_2022_2025.csv` and restart. A changed snapshot requires a separate data review.

## Build and delivery

To build from source instead, run `docker build -t tsi-big-data:local .` and set `NQ_IMAGE=tsi-big-data:local` in a local `.env` file before starting Compose. Remove that setting to return to the release image.

The [Dockerfile](Dockerfile) packages the application, CPU dependencies and saved models. Raw market data and local databases stay outside the image. [Continuous integration](.github/workflows/image.yml) checks updates on main and publishes the development image under the full commit hash.

The [release workflow](.github/workflows/release.yml) builds and tests both architectures, exports the images, reloads them and checks the dashboard. It prepares a draft with the two archives, checksums and a local Compose file. After publication the [registry workflow](.github/workflows/registry.yml) verifies the checksums, publishes both architectures under one version and checks the dashboard on clean AMD64 and ARM64 runners. The repository Compose file pins a numbered version so later development builds do not change the demonstration.

## Five-minute demonstration

1. Select Replay. Check the source label, then choose the first date, 09:30 and Continuous v1. The chart contains only the input prices.
2. Select Forecast. Read the three probabilities and the target interval. Select Reveal outcome to display the next 30 candles. The last close determines the class. Repeat the request and check that the denominator stays unchanged.
3. Switch to Token reference. A new prediction is required. Each browser has separate temporary replay history. The same historical date may have been used during model development.
4. Switch to Recent Yahoo data. Check the last accepted minute and actual issue time. The shared SQLite ledger keeps results after restart. Each checkpoint has its own scores. Outside trading hours the latest observed candles remain visible. No predictions are manufactured for past intervals.

The feed can be delayed. The poller requests the last five days about once per minute and filters completed weekday minutes in America/New_York. The chart shows up to 90 accepted observations and the table shows the last 30 forecasts. Scores use all resolved rows for the selected checkpoint. The weekday clock is not an exchange holiday calendar. Source conventions and futures rolls may differ. Never combine Yahoo results with historical development scores.

## Pipeline commands

Run these from the repository root. In Compose, replace `uv run python -m nq_app` with `docker compose run --rm nq` for one-off commands. Stop the serving process before replacing prepared data or activating a refit.

| Command after python -m nq_app | Effect |
| --- | --- |
| prepare | Download or reuse a verified CSV, reconstruct the split and check all validation labels and times |
| train --smoke | Fit one small development batch sequence and test checkpoint reload in isolation |
| train | Refit the selected token configuration on 7,200 training pairs, up to 10 epochs, using two CPU threads |
| serve --trained | Use the refitted token model alongside the unchanged continuous reference |
| refresh | Fetch the recent feed once and reconcile previously issued forecasts |

The historical training split shuffles complete dates with seed 42. The token model learns three cutoffs on training data. The lowest validation log loss selects the epoch. A smoke checkpoint cannot be selected by serve. The continuous model is a frozen reference. The earlier configuration search and deployment comparison are summarised under artifacts. The training command reproduces the selected token specification only.

## Checks and reproducibility

```sh
uv run python -m unittest discover -s tests -v
uv run python -m nq_app.check_ui
uv run python -m nq_app.evaluate
```

The first command uses generated candles and a mock HTTP reply to check time alignment, gaps, ambiguous timestamps, duplicate prevention, restart and equality at the boundary. The second runs both actual models against a temporary local API. The final command requires prepared data and the original checkpoints. It repeats 3,566 HTTP predictions, invalid-input checks and 1,200 timed requests. Results go to var/evaluation. Timings depend on hardware. All local state uses var/ or the directory named by NQ_STATE.

For a separate REST demonstration run `uv run python -m nq_app.api --port 8060` and open [the interactive schema](http://127.0.0.1:8060/docs). GET /health shows checkpoint identities. POST /predict accepts model_id (continuous or tokens) and bars. Each of the 30 objects contains bar_open_time with an explicit UTC offset and numeric open, high, low, close and volume. See [the design and evaluation notes](docs/design.md).
