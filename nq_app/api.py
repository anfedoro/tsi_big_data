"""FastAPI entry point: uv run python -m nq_app.api --port 8060."""

import argparse
from contextlib import asynccontextmanager
import os
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat
import torch

from nq_app.runtime import ModelRuntime, registry


class MinuteBar(BaseModel):
    """A timezone-aware opening time and five finite market measurements."""

    model_config = ConfigDict(extra="forbid")
    bar_open_time: AwareDatetime
    open: Annotated[FiniteFloat, Field(gt=0)]
    high: Annotated[FiniteFloat, Field(gt=0)]
    low: Annotated[FiniteFloat, Field(gt=0)]
    close: Annotated[FiniteFloat, Field(gt=0)]
    volume: Annotated[FiniteFloat, Field(ge=0)]


class ForecastRequest(BaseModel):
    """No target fields or arbitrary checkpoint locations are accepted."""

    model_config = ConfigDict(extra="forbid")
    model_id: Literal["continuous", "tokens"] = "continuous"
    bars: Annotated[list[MinuteBar], Field(min_length=30, max_length=30)]


def create_app(reload_each_request=False):
    """Create the normal service or a deliberately naive benchmark variant."""

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(2)
        start = perf_counter()
        models, selected = registry()
        # Fail startup if a required checkpoint is missing or has changed.
        loaded = {name: ModelRuntime(name) for name in models}
        app.state.models = {} if reload_each_request else loaded
        app.state.metadata = {
            "ready": True,
            "mode": "reload" if reload_each_request else "cached",
            "selected_model": selected,
            "models": models,
            "cpu_threads": torch.get_num_threads(),
            "startup_load_ms": (perf_counter() - start) * 1000,
        }
        yield
        app.state.models.clear()

    app = FastAPI(title="NQ half-hour forecast", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc):
        # Do not echo NaN/Infinity input values into the JSON error response.
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {
                        "loc": list(error["loc"]),
                        "msg": error["msg"],
                        "type": error["type"],
                    }
                    for error in exc.errors()
                ]
            },
        )

    @app.get("/health")
    def health():
        """Report loaded artifact identities without running a forecast."""
        return app.state.metadata

    @app.post("/predict")
    def predict(body: ForecastRequest):
        """Validate the current block and run the requested registered model."""
        start = perf_counter()
        try:
            model = (
                ModelRuntime(body.model_id)
                if reload_each_request
                else app.state.models[body.model_id]
            )
            loaded = perf_counter()
            result = model.predict([bar.model_dump() for bar in body.bars])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        result["timing_ms"]["model_load"] = (loaded - start) * 1000
        result["timing_ms"]["handler_total"] = (perf_counter() - start) * 1000
        return result

    return app


def main():
    """Bind only to localhost unless explicitly configured for a container."""
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8060)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--reload-each-request", action="store_true")
    args = parser.parse_args()
    uvicorn.run(
        create_app(args.reload_each_request),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
