"""N88 source-grouped development trainer routes."""
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from . import a5_native_pipeline as native
from . import a5_n88_training_service as service

router = APIRouter(prefix='/api/a5-n88-training', tags=['A5 N88 trainer'])
ROOT = Path(__file__).resolve().parents[2]
templates = Jinja2Templates(directory=str(ROOT / 'app' / 'templates'))
page_router = APIRouter()


class CohortRequest(BaseModel):
    release_ids: list[str]


class TrainRequest(BaseModel):
    cohort_id: str
    premove_run_id: str | None = None


class LabelRequest(BaseModel):
    release_id: str
    pprint_run_id: str | None = None


@page_router.get('/a5-n88-trainer', include_in_schema=False, response_class=HTMLResponse)
def trainer_page(request: Request):
    return templates.TemplateResponse(
        request=request, name='a5_n88_trainer.html', context={})


def connection():
    from app.dataset_ingestion import storage
    return storage.client(), storage.settings.bucket


def invoke(fn, *args):
    try:
        return fn(*connection(), *args)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(409, f'{type(exc).__name__}: {exc}') from exc


@router.get('/datasets')
def datasets():
    return invoke(service.list_datasets)


@router.get('/premove-runs')
def premove_runs():
    from app.premove_training import premove_training_service
    runs = invoke(premove_training_service.list_runs)['runs']
    return {'runs': [run for run in runs if run.get('state') == 'completed']}


@router.get('/sources')
def sources(pprint_run_id: str | None = None):
    return invoke(service.list_n87_sources, pprint_run_id, True)


@router.post('/label-releases')
def build_labels(request: LabelRequest):
    from . import a5_selfserve_routes as selfserve
    try:
        s3, bucket = connection()
        for row in service.list_n87_sources(
                s3, bucket, request.pprint_run_id)['sources']:
            if row['release_id'] == request.release_id:
                if row['labels_built']:
                    raise HTTPException(409, 'Provisional labels already exist for this N87 release')
                if row['no_labels_exist']:
                    raise HTTPException(409, 'No labels exist for this N87 release')
        return selfserve.build_n88_provisional_labels(
            selfserve.Release(release_id=request.release_id,
                              pprint_run_id=request.pprint_run_id))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(409, f'Post-lock label build blocked: {type(exc).__name__}: {exc}') from exc


@router.post('/cohorts')
def create_cohort(request: CohortRequest):
    if len(request.release_ids) < 3 or len(set(request.release_ids)) != len(request.release_ids):
        raise HTTPException(422, 'Select at least three distinct labelled releases')
    return invoke(service.create_cohort, request.release_ids)


@router.get('/cohorts')
def list_cohorts():
    return invoke(service.list_cohorts)


@router.get('/cohorts/{cohort_id}')
def get_cohort(cohort_id: str):
    if not native.HEX.fullmatch(cohort_id):
        raise HTTPException(422, 'Invalid N88 cohort ID')
    try:
        cohort, frame, _ = service.load_cohort(*connection(), cohort_id)
        return {**cohort, 'samples': len(frame)}
    except Exception as exc:
        raise HTTPException(409, f'{type(exc).__name__}: {exc}') from exc


@router.post('/train', status_code=202)
def train(request: TrainRequest):
    if not native.HEX.fullmatch(request.cohort_id):
        raise HTTPException(422, 'Invalid N88 cohort ID')
    try:
        if request.premove_run_id:
            return service.start(*connection(), request.cohort_id, request.premove_run_id)
        return service.start(*connection(), request.cohort_id)
    except Exception as exc:
        raise HTTPException(409, f'Training launch blocked: {type(exc).__name__}: {exc}') from exc


@router.get('/runs/{run_id}')
def run_status(run_id: str):
    if not native.HEX.fullmatch(run_id):
        raise HTTPException(422, 'Invalid N88 run ID')
    return invoke(service.status, run_id)


@router.get('/runs/{run_id}/timings')
def run_timings(run_id: str):
    if not native.HEX.fullmatch(run_id):
        raise HTTPException(422, 'Invalid N88 run ID')
    from app import training_timing
    return invoke(training_timing.read, service.RUNS_PREFIX + run_id + '/timings/')


@router.post('/runs/{run_id}/cancel')
def cancel_run(run_id: str):
    if not native.HEX.fullmatch(run_id):
        raise HTTPException(422, 'Invalid N88 run ID')
    try:
        return service.cancel(run_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
