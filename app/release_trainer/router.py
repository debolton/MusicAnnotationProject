from fastapi import APIRouter, HTTPException

from .models import ReleaseBuildRequest, TrainingRequest
from .release_builder import ReleaseBuilder
from .training import (
    active_run,
    cancel,
    capabilities,
    launch,
    status,
)


router = APIRouter(
    prefix="/api/release-trainer",
    tags=["release-trainer"],
)


def builder():
    try:
        return ReleaseBuilder()
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error


@router.get("/preflight")
def preflight(validation_percent: int = 20):
    try:
        return builder().preflight(validation_percent)
    except Exception as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error


@router.get("/releases")
def releases():
    return builder().list_releases()


@router.post("/releases")
def build_release(body: ReleaseBuildRequest):
    try:
        return builder().build(
            body.release_id,
            body.validation_percent,
            body.seed,
            body.note,
        )
    except Exception as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error


@router.get("/capabilities")
def caps():
    return capabilities()


@router.get("/training-runs/active")
def get_active_run():
    return active_run()


@router.post("/training-runs")
def train(body: TrainingRequest):
    try:
        return launch(
            body.release_id,
            body.strategy,
            body.foundation_checkpoint,
            body.architecture_label,
            body.epochs,
            body.imgsz,
            body.batch,
            body.device,
            body.patience,
            body.workers,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error


@router.get("/training-runs/{run_id}")
def run_status(run_id: str):
    try:
        return status(run_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Run not found",
        ) from error


@router.post("/training-runs/{run_id}/cancel")
def run_cancel(run_id: str):
    try:
        return cancel(run_id)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail="Run not found",
        ) from error