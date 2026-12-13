FROM ghcr.io/astral-sh/uv:0.13.12 AS uv
FROM python:3.13-slim
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" NQ_STATE=/state OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache && useradd --uid 10001 --create-home app && mkdir /state && chown app /state
COPY nq_app/ nq_app/
COPY nq_forecast/ nq_forecast/
COPY artifacts/ artifacts/
COPY data/source_manifest.json data/source_manifest.json
COPY tests/ tests/
USER app
EXPOSE 8061
HEALTHCHECK --start-period=120s --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8061/_dash-layout', timeout=4)"
ENTRYPOINT ["python","-m","nq_app"]
CMD ["serve","--host","0.0.0.0"]
