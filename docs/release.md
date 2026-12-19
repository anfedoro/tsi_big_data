## Quick start with Docker

Run this command from any directory with Docker running in Linux container mode. No source checkout, GitHub login or local Python installation is needed.

```sh
docker run --rm --init -p 127.0.0.1:8061:8061 -v tsi-nq-state:/state ghcr.io/anfedoro/tsi_big_data_coursework:1.0.0
```

Open [http://127.0.0.1:8061](http://127.0.0.1:8061). Allow a few minutes on the first run. Docker selects the AMD64 or ARM64 image. The application prepares the historical data and starts checking for recent prices. Both trained models are included.

Press Ctrl+C to stop the application. Docker removes the container. The named volume `tsi-nq-state` keeps the data and recent forecast history. Run the same command to start again.

## Alternative with Docker Compose

Save [compose.yaml from the main branch](https://raw.githubusercontent.com/anfedoro/tsi_big_data/main/compose.yaml) in an empty directory. From that directory, run `docker compose up`. Docker selects AMD64 or ARM64. Open [http://127.0.0.1:8061](http://127.0.0.1:8061) when startup finishes. The main branch tracks the current stable release.

## Install from a downloaded archive

Use Docker with Linux containers. The two CPU models and all Python dependencies are included. No GitHub login, source checkout or training is needed.

1. Download **one** archive from Assets. Choose `tsi-big-data-linux-amd64.tar.gz` for Intel or AMD, or `tsi-big-data-linux-arm64.tar.gz` for Apple Silicon or Linux ARM64.
2. Open a terminal in the download folder. Run the matching load command below. Keep the archive compressed.
3. Start the dashboard and open [http://127.0.0.1:8061](http://127.0.0.1:8061). Allow a few minutes for the first data download.

**Intel or AMD**

```sh
docker load -i tsi-big-data-linux-amd64.tar.gz
```

**Apple Silicon or Linux ARM64**

```sh
docker load -i tsi-big-data-linux-arm64.tar.gz
```

**Start on either platform**

```sh
docker run -d --name tsi-nq --pull=never --init -p 127.0.0.1:8061:8061 -v tsi-nq-state:/state tsi-big-data:1.0.0
```

Use `docker logs -f tsi-nq` to see startup progress. Stop with `docker stop tsi-nq` and restart with `docker start tsi-nq`. The named volume keeps the downloaded data and recent forecast history.

For this method use the offline `compose.yaml` from the same release assets as the archive. After loading the image, use `docker compose up -d --no-build --pull never` instead of the run command. Stop with `docker compose down`. Use the same startup method each time to keep the same volume.

## What to check

In Replay, select a completed interval, press Forecast, then Reveal outcome. Switch to the other model to compare probabilities. Recent Yahoo data shows the last accepted minute and forecasts issued while the service was running. Outside trading hours there may be no new predictions.

Historical and recent market data need internet access. If the historical file cannot be downloaded and there is no local copy, the app labels the replay as synthetic. For a first run without a network, append `serve --offline --host 0.0.0.0` to the docker run command.

The release workflow builds each architecture on a native runner, checks the models, reloads the exported image and verifies the dashboard over HTTP. SHA256SUMS lists the archive checksums. The source archives below contain the Dockerfile and workflow definitions.
