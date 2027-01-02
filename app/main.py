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
import logging

import torch
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.release_trainer.router import router as release_trainer_router
from app.yolo_library.router import router as yolo_library_router
from app.model_evaluation.router import router as model_evaluation_router
from app.dataset_ingestion.router import router as dataset_ingestion_router
from app.dataset_ingestion.paired_scan_ingestion import router as paired_scan_router
from app.dataset_ingestion.paired_scan_worker import IngestionWorker

from . import yolo
from .a1_operator import A1Operator
from .a5_n88_operator import (
    A5N88Config,
    A5N88Runner,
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
from .space_hardware import router as space_hardware_router
from .workers import (
    HeavyWorker,
    ServiceExecutor,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

log = logging.getLogger(__name__)



# ---------------------------------------------------------------------------
# Application identity and paths
# ---------------------------------------------------------------------------

APP_VERSION = "HF-07.0"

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
_a5_n88_runner = None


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

def get_a5_n88_runner() -> A5N88Runner:
    global _a5_n88_runner

    if _a5_n88_runner is None:
        _a5_n88_runner = A5N88Runner(get_a5_n88_config())

    return _a5_n88_runner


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
    *,
    authoritative_revision: int,
    job_id: str | None = None,
    worker_id: str | None = None,
    validate_current=None,
) -> None:
    run_correction_stage(
        sid,
        authoritative_revision=authoritative_revision,
        job_id=job_id,
        worker_id=worker_id,
        validate_current=validate_current,
        a1_operator=get_a1_operator(),
        a5_n88_runner=get_a5_n88_runner(),
    )


# ---------------------------------------------------------------------------
# Execution lanes
#
# HeavyWorker:
#     Durable queued model work only.
#     - YOLO
#     - correction
#
# ServiceExecutor:
#     Short blocking service operations only.
#     - page rendering
#     - mask-overlay composition
#     - image encoding
#     - other bounded lightweight transforms
#
# SQLite batch/status/listing queries should remain direct API operations.
# ---------------------------------------------------------------------------

heavy_worker = HeavyWorker(
    queue_store=queue_store,
    run_yolo=yolo_job,
    run_correction=correction_job,
)

service_executor = ServiceExecutor(
    max_workers=2,
    max_pending_tasks=8,
)

ingestion_worker = IngestionWorker()


# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(
    app: FastAPI,
):
    """
    Start application execution lanes after FastAPI has entered its
    lifecycle, and shut them down cleanly when the application exits.

    Stop the ingestion worker, service executor and heavy worker during
    shutdown. Worker shutdown remains cooperative: in-progress processing is
    not forcibly terminated.
    """

    log.info(
        "Starting application execution lanes."
    )

    try:
        heavy_worker.start()
        service_executor.start()
        ingestion_worker.start()

        #
        # Make the service lane available to routers or other application
        # components that receive the FastAPI Request object.
        #
        app.state.service_executor = (
            service_executor
        )

        app.state.heavy_worker = (
            heavy_worker
        )

        app.state.queue_store = (
            queue_store
        )

        log.info(
            "Application execution lanes started: "
            "heavy_worker=%s, "
            "service_executor=%s.",
            heavy_worker.is_running,
            service_executor.is_running,
        )

        yield

    finally:
        log.info(
            "Application shutdown requested."
        )

        try:
            ingestion_worker.stop()
        except Exception:
            log.exception(
                "Ingestion worker failed during shutdown."
            )

        #
        # Stop accepting lightweight service work first.
        #
        try:
            service_executor.stop(
                wait=True
            )

        except Exception:
            log.exception(
                "Service executor failed during shutdown."
            )

        #
        # Then stop the durable heavy-processing lane.
        #
        try:
            heavy_worker.stop()

        except Exception:
            log.exception(
                "Heavy worker failed during shutdown."
            )

        log.info(
            "Application execution lanes stopped."
        )


app = FastAPI(
    title=(
        "Music Annotation Removal Tool "
        "- staged queue"
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)

app.include_router(space_hardware_router)



# Read-only Space status. Do not report application health as HF runtime health.
@app.get("/api/system/space-status", tags=["system"])
async def mart_space_status():
    import asyncio
    import os
    import urllib.error
    import urllib.request
    import json
    from urllib.parse import quote

    device = get_device()
    space_id = os.getenv("HF_SPACE_ID", "debolton/MusicAnnotationProject-alpha").strip()
    if len(space_id.split("/")) != 2 or not all(space_id.split("/")):
        return {"stage": "UNKNOWN", "app": "RUNNING", "device": device, "detail": "Invalid HF_SPACE_ID", "space_id": space_id}

    def fetch():
        # The dedicated runtime endpoint returns stage for Docker Spaces.
        url = "https://huggingface.co/api/spaces/" + quote(space_id, safe="/") + "/runtime"
        headers = {"User-Agent": "MART-status/2.0", "Accept": "application/json"}
        token = os.getenv("HF_TOKEN", "").strip()
        if token:
            headers["Authorization"] = "Bearer " + token
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as response:
            return json.load(response)

    try:
        payload = await asyncio.to_thread(fetch)
        runtime = payload.get("runtime") if isinstance(payload, dict) else None
        data = runtime if isinstance(runtime, dict) else payload
        stage = str(data.get("stage") or "UNKNOWN").upper() if isinstance(data, dict) else "UNKNOWN"
        return {"stage": stage, "app": "RUNNING", "device": device, "detail": "HF runtime response", "space_id": space_id}
    except urllib.error.HTTPError as exc:
        detail = {401: "HF authentication rejected", 403: "HF access forbidden", 404: "Space or runtime endpoint not found", 429: "HF rate limited"}.get(exc.code, "HF HTTP error")
        return {"stage": "UNKNOWN", "app": "RUNNING", "device": device, "detail": detail, "http_status": exc.code, "error_type": "HTTPError", "space_id": space_id}
    except Exception as exc:
        # Return exception class, not potentially sensitive exception text or credentials.
        return {"stage": "UNKNOWN", "app": "RUNNING", "device": device, "detail": "HF request failed", "error_type": type(exc).__name__, "space_id": space_id}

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

templates = Jinja2Templates(
    directory=str(ROOT / "app" / "templates")
)

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request},
    )


# ---------------------------------------------------------------------------
# Workflow application pages and feature routers
# ---------------------------------------------------------------------------

# Step 1 - ingest data
app.include_router(dataset_ingestion_router)
@app.get('/dataset-ingestion',response_class=HTMLResponse)
def dataset_ingestion_page(request:Request):return templates.TemplateResponse('dataset_ingestion.html',{'request':request})

# Step 2 - review ingested data
app.include_router(yolo_library_router)
@app.get("/training-library", response_class=HTMLResponse)
def training_library_page(request: Request):
    return templates.TemplateResponse("training_library.html", {"request": request})

# Step 3 - create dataset release from reviewed data
app.include_router(release_trainer_router)
@app.get("/dataset-releases",response_class=HTMLResponse)
def dataset_releases_page(request: Request):
    return templates.TemplateResponse("dataset_releases.html",{"request": request})

# Step 4 - create new model based on dataset release
@app.get("/model-trainer",response_class=HTMLResponse)
def model_trainer_page(request: Request):
    return templates.TemplateResponse("model_trainer.html",{"request": request})

#Step 5 - evaluate new model
app.include_router(model_evaluation_router)
@app.get('/model-evaluation',response_class=HTMLResponse)
def model_evaluation_page(request:Request):
    return templates.TemplateResponse('model_evaluation.html',{'request':request})

# Step 6 - clean/annotated scan ingestion for A5_n88 training
app.include_router(paired_scan_router)
@app.get('/paired-scan-ingestion',response_class=HTMLResponse)
async def paired_scan_ingestion_page(request:Request):
    return templates.TemplateResponse('paired_scan_ingestion.html',{'request':request, 'review': False})

@app.get('/paired-scan-review', response_class=HTMLResponse)
async def paired_scan_review_page(request: Request):
    return templates.TemplateResponse('paired_scan_ingestion.html', {'request': request, 'review': True})

# Step 7 (UNUSUAL) - A5_N88 dataset creation (CONSIDER HOW THIS ATTACHES AS DIFFERENT TO OTHER PAGES)
from app.a5_dataset_release.a5_native_mount import mount_a5_native
mount_a5_native(app)

# Step 7A - N88 dataset creation (step 7 only goes as far as N87)
from app.a5_dataset_release.a5_n88_box5_router import router as n88_router
app.include_router(n88_router)
from app.a5_dataset_release.a5_n88_training_routes import router as n88_training_router
from app.a5_dataset_release.a5_n88_training_routes import page_router as n88_training_page_router
app.include_router(n88_training_router)
app.include_router(n88_training_page_router)
from app.a5_dataset_release.a5_selfserve_routes import router as selfserve_router
app.include_router(selfserve_router)
from app.a5_dataset_release.a5_pprint_routes import router as pprint_router
app.include_router(pprint_router)
from app.a5_dataset_release.a5_pprint_validation import router as pprint_validation_router
app.include_router(pprint_validation_router)
from app.a5_dataset_release.a5_premove_routes import router as premove_dataset_router
app.include_router(premove_dataset_router)
from app.a5_dataset_release.a5_pprint_v82_equivalence import router as v82_equivalence_router
app.include_router(v82_equivalence_router)

# Step 8 - p_print trainer
from app.pprint_training.pprint_training_mount import mount_pprint_training
mount_pprint_training(app)

# Step 8B - p_remove trainer
from app.premove_training.premove_mount import mount_premove_training
mount_premove_training(app)

# ---------------------------------------------------------------------------
# Step 9 - P_PRINT challenger assessment
# Frozen V8.2f incumbent versus development challenger
# CPU-only, read-only, no automatic promotion
# ---------------------------------------------------------------------------

from threading import Lock

from .final_evidence_upload import (
    get_s3_client,
    HF_EVIDENCE_BUCKET,
)

from .pprint_training.pprint_assessment_image_index import (
    make_verified_image_index,
)

from .pprint_training.pprint_resolve_release import (
    make_resolve_release,
)

from .pprint_training.pprint_assessment_loaders import (
    make_loaders,
)

from .pprint_training.pprint_assessment_adaptors import (
    configure_adaptors,
    incumbent_adapter,
    truth_adapter,
)

from .pprint_training.pprint_v82f_routes import (
    make_router,
)


# 1. Resolve original paired-scan evidence

verified_image_index = make_verified_image_index(
    get_s3_client,
    HF_EVIDENCE_BUCKET,
)


# 2. Resolve committed P_PRINT dataset releases

resolve_release = make_resolve_release(
    get_s3_client,
    HF_EVIDENCE_BUCKET,
    image_index=verified_image_index,
)


# 3. Create verified S3 page and truth loaders

page_loader, truth_loader = make_loaders(
    get_s3_client,
    HF_EVIDENCE_BUCKET,
    resolve_release,
)


# 4. Frozen model locations

P_PRINT_BUNDLE_DIR = (
    ROOT / "frozen" / "p_print_provider_v8_2f"
)

REMOVE_BUNDLE_DIR = (
    ROOT / "frozen" / "notebook52f_remove_bundle"
)


# 5. Lazy frozen-provider initialisation

_assessment_lock = Lock()
_assessment_configured = False


def ensure_assessment_configured():
    global _assessment_configured

    if _assessment_configured:
        return

    with _assessment_lock:
        if _assessment_configured:
            return

        configure_adaptors(
            page_loader=page_loader,
            truth_loader=truth_loader,
            p_print_bundle=P_PRINT_BUNDLE_DIR,
            remove_bundle=REMOVE_BUNDLE_DIR,
            device="cpu",
        )

        _assessment_configured = True


# 6. Assessment adapters

def assessment_incumbent_adapter(challenger):
    ensure_assessment_configured()
    return incumbent_adapter(challenger)


def assessment_truth_adapter(challenger):
    ensure_assessment_configured()
    return truth_adapter(challenger)


# 7. Register read-only assessment endpoint

app.include_router(
    make_router(
        get_s3_client,
        HF_EVIDENCE_BUCKET,
        assessment_incumbent_adapter,
        assessment_truth_adapter,
    )
)

# Step 9A - Temporary incumbent diagnostic

#from .pprint_training.pprint_incumbent_diagnostic_routes import (
#    make_diagnostic_router,
#)

#app.include_router(
#    make_diagnostic_router(
#        ensure_assessment_configured
#    )
#)
#from .pprint_training.mart_calibration_api import router as calibration_router
#app.include_router(calibration_router)
#from .pprint_training.pprint_release1_routes import router as release1_diagnostic_router
#app.include_router(release1_diagnostic_router)
#from .pprint_training.mart_doyen_audit_api import router as doyen_audit_router
#app.include_router(doyen_audit_router)


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(
    create_batch_router(
        queue_store,
    )
)

app.include_router(
    create_mask_review_router(
        queue_store,
        service_executor=service_executor,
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
# Isolated, opt-in CPU diagnostic routes. No production operator mutation.
from .mart_b05_api import router as mart_b05_router
app.include_router(mart_b05_router)
