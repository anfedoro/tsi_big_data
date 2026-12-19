## Run the NQ forecast monitor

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

For Docker Compose, download `compose.yaml` alongside the archive. After loading the image, use `docker compose up -d --no-build --pull never` instead of the run command. Stop with `docker compose down`. Use the same startup method each time to keep the same volume.

## What to check

In Replay, select a completed interval, press Forecast, then Reveal outcome. Switch to the other model to compare probabilities. Recent Yahoo data shows the last accepted minute and forecasts issued while the service was running. Outside trading hours there may be no new predictions.

Historical and recent market data need internet access. If the historical file cannot be downloaded and there is no local copy, the app labels the replay as synthetic. For a first run without a network, append `serve --offline --host 0.0.0.0` to the docker run command.

The release workflow builds each architecture on a native runner, checks the models, reloads the exported image and verifies the dashboard over HTTP. SHA256SUMS lists the archive checksums. The source archives below contain the Dockerfile and workflow definitions.
