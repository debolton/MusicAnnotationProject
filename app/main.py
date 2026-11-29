"""
Application composition root for the staged queue workflow.

Responsibilities retained here:

- application identity and paths;
- lazy loading of frozen model/operator dependencies;
- queue-store and worker construction;
- router registration;
- application startup and shutdown;
- static UI and home-page registration.

Upload expansion, mask review, correction processing, correction review,
evidence packaging and health/startup evidence are implemented in their
dedicated modules.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import yolo
from .a1_operator import A1Operator
from .a5_n88_operator import (
    A5N88Config,
)
from .batch_api import create_batch_router
from .correction_pipeline import (
    A5_N88_CHANNEL_ORDER,
    run_correction_stage,
)
from .correction_review_api import (
    create_correction_review_router,
)
from .health_api import create_health_router
from .mask_review_api import create_mask_review_router
from .packaging_api import create_packaging_router
from .pipelines import run_yolo_stage
from .queue_store import QueueStore
from .workers import StageWorker


# ---------------------------------------------------------------------------
# Application identity and paths
# ---------------------------------------------------------------------------

APP_VERSION = "4.9.0-alpha-queue"

ROOT = Path(__file__).resolve().parents[1]

MODEL = (
    ROOT
    / "frozen"
    / "yolo_detector"
    / "best.pt"
)

A5_N88_BUNDLE_DIR = (
    ROOT
    / "frozen"
    / "a5_notebook88"
)

QUEUE_DB = (
    ROOT
    / "runtime"
    / "queue.sqlite3"
)

STARTUP_EVIDENCE_DIR = (
    ROOT
    / "startup_evidence"
)

STATIC_DIR = (
    ROOT
    / "app"
    / "static"
)

TEMPLATE_PATH = (
    ROOT
    / "app"
    / "templates"
    / "index.html"
)


# ---------------------------------------------------------------------------
# Lazy dependency state
# ---------------------------------------------------------------------------

_model = None
_a1_operator = None
_a5_n88_config = None


def get_device() -> str:
    return (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


def get_model():
    global _model

    if _model is None:
        if not MODEL.is_file():
            raise RuntimeError(
                "Missing frozen YOLO detector: "
                f"{MODEL}"
            )

        _model = yolo.load(
            MODEL
        )

    return _model


def get_a1_operator() -> A1Operator:
    global _a1_operator

    if _a1_operator is None:
        _a1_operator = A1Operator(
            device=get_device(),
        )

    return _a1_operator


def get_a5_n88_config() -> A5N88Config:
    global _a5_n88_config

    if _a5_n88_config is None:
        if not A5_N88_BUNDLE_DIR.is_dir():
            raise RuntimeError(
                "Missing frozen A5-N88 bundle: "
                f"{A5_N88_BUNDLE_DIR}"
            )

        _a5_n88_config = A5N88Config(
            bundle_dir=A5_N88_BUNDLE_DIR,
            device=get_device(),
            clean_threshold=0.995,
            minimum_clean_run=2,
            ensemble_reducer="mean",
            channel_names=(
                A5_N88_CHANNEL_ORDER
            ),
        )

    return _a5_n88_config


# ---------------------------------------------------------------------------
# Queue and processing jobs
# ---------------------------------------------------------------------------

queue_store = QueueStore(
    QUEUE_DB
)


def yolo_job(
    sid: str,
) -> None:
    run_yolo_stage(
        sid,
        get_model(),
    )


def correction_job(
    sid: str,
) -> None:
    run_correction_stage(
        sid,
        a1_operator=get_a1_operator(),
        a5_n88_config=(
            get_a5_n88_config()
        ),
    )


worker = StageWorker(
    queue_store=queue_store,
    run_yolo=yolo_job,
    run_correction=correction_job,
)


# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(
    app: FastAPI,
):
    worker.start()

    try:
        yield

    finally:
        worker.stop()


app = FastAPI(
    title=(
        "Music Annotation Project Alpha "
        "- staged queue"
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Static UI
# ---------------------------------------------------------------------------

if not STATIC_DIR.is_dir():
    raise RuntimeError(
        "Static directory is missing: "
        f"{STATIC_DIR}"
    )

app.mount(
    "/static",
    StaticFiles(
        directory=STATIC_DIR
    ),
    name="static",
)


@app.get(
    "/",
    response_class=HTMLResponse,
)
def home():
    if not TEMPLATE_PATH.is_file():
        raise RuntimeError(
            "Application template is missing: "
            f"{TEMPLATE_PATH}"
        )

    return TEMPLATE_PATH.read_text(
        encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(
    create_batch_router(
        queue_store,
        yolo_job,
    )
)

app.include_router(
    create_mask_review_router(
        queue_store,
    )
)

app.include_router(
    create_correction_review_router(
        queue_store,
    )
)

app.include_router(
    create_packaging_router(
        queue_store,
        get_a1_operator=get_a1_operator,
        get_a5_n88_config=(
            get_a5_n88_config
        ),
        a5_n88_bundle_dir=(
            A5_N88_BUNDLE_DIR
        ),
    )
)

app.include_router(
    create_health_router(
        get_device=get_device,
        get_a1_operator=(
            get_a1_operator
        ),
        get_a5_n88_config=(
            get_a5_n88_config
        ),
        a5_n88_bundle_dir=(
            A5_N88_BUNDLE_DIR
        ),
        startup_evidence_dir=(
            STARTUP_EVIDENCE_DIR
        ),
    )
)