"""p_remove trainer API. Development only; no automatic promotion."""
import json
import re

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from . import premove_cohorts as cohorts
from . import premove_spec as spec

router = APIRouter(prefix="/api/premove-training", tags=["p_remove training"])

STAGES = [
    ("P1", "Define residual candidate population", "SPECIFIED"),
    ("P1", "Build and lock candidates from frozen V8.9 evidence", "IMPLEMENTED_IN_DATASET_PAGE"),
    ("P2", "Build predictors and clean-truth labels", "IMPLEMENTED_IN_DATASET_PAGE"),
    ("P2", "Assemble cohorts from p_remove datasets", "IMPLEMENTED"),
    ("P2", "Grouped OOF and whole-model B1/T1 training, cross-fitted calibration and incumbent comparison", "IMPLEMENTED"),
    ("P3", "Combined V8.9 challenger evaluation", "NOT_IMPLEMENTED"),
]


HEX = re.compile('^[a-f0-9]{64}$')


class Predictors(BaseModel):
    columns: list[str]


class Cohort(BaseModel):
    dataset_ids: list[str]


class CohortRun(BaseModel):
    cohort_id: str
    arm: str = 'b1'
    train_cap: int | None = Field(None, ge=10_000, le=3_000_000)
    epochs: int | None = Field(None, ge=1, le=50)
    mixed_precision: bool = False


def connection():
    from app.dataset_ingestion import storage as store
    return store.client(), store.settings.bucket


def check(value):
    if not HEX.fullmatch(value):
        raise HTTPException(422, 'Invalid ID')


def invoke(fn, *args):
    try:
        return fn(*connection(), *args)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f'{type(exc).__name__}: {exc}') from exc


@router.get("/specification")
def get_specification():
    document = spec.specification()
    return {"lock_id": spec.spec_lock_id(document), "specification": document}


@router.get("/stages")
def stages():
    return [{"priority": p, "stage": s, "status": st} for p, s, st in STAGES]


@router.post("/validate-predictors")
def validate_predictors(body: Predictors):
    try:
        return {"valid": True, "columns": spec.validate_predictors(body.columns)}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def _datasets(s3, bucket):
    from app.a5_dataset_release import a5_selfserve_routes as selfserve
    from app.a5_dataset_release import a5_native_pipeline as native
    details, locks, excluded = [], {}, 0
    for dataset_id in selfserve.list_commits(s3, bucket, cohorts.DATASETS):
        base = cohorts.DATASETS + dataset_id + '/'
        try:
            commit = json.loads(cohorts.get(s3, bucket, base + 'COMMIT.json'))
            files = commit.get('files', {})
            if commit.get('schema') != 'a5-build-only-v1' or any(n not in files for n in cohorts.REQUIRED_FILES):
                excluded += 1
                continue
            manifest = json.loads(cohorts.get(s3, bucket, base + 'dataset_manifest.json',
                                              files['dataset_manifest.json']))
            if manifest.get('status') != 'BUILD_COMPLETE_TRAINING_BLOCKED' or not manifest.get('candidates'):
                excluded += 1
                continue
            uses = manifest.get('source_group_intended_uses')
            if (not isinstance(uses, dict) or not uses
                    or any(use != 'model_training' for use in uses.values())):
                excluded += 1
                continue
            lock = json.loads(cohorts.get(s3, bucket, base + 'observable_lock.json',
                                          files['observable_lock.json']))
            details.append({'dataset_id': dataset_id, 'candidates': manifest['candidates'],
                            'pages': [r['page'] for r in lock.get('pages', []) if isinstance(r.get('page'), str)]})
            if 'source_identity.json' in files:
                identity = json.loads(cohorts.get(s3, bucket, base + 'source_identity.json',
                                                  files['source_identity.json']))
                locks[dataset_id] = identity.get('source_lock')
        except Exception as exc:
            raise HTTPException(502, f'Dataset discovery verification failed for {dataset_id}: {exc}') from exc
    names = selfserve._batch_names(s3, bucket, {v for v in locks.values() if v}) if locks else {}
    for d in details:
        d['batch_name'] = names.get(locks.get(d['dataset_id']))
    return {'datasets': [d['dataset_id'] for d in details], 'dataset_details': details, 'excluded': excluded}


@router.get('/datasets')
def datasets():
    return invoke(_datasets)


@router.get('/inspect')
def inspect(dataset_id: str):
    check(dataset_id)
    return invoke(cohorts.inspect_dataset, dataset_id)


@router.post('/cohorts')
def create_cohort(req: Cohort):
    if len(req.dataset_ids) < 2 or len(set(req.dataset_ids)) != len(req.dataset_ids):
        raise HTTPException(422, 'Select at least two distinct datasets')
    for i in req.dataset_ids:
        check(i)
    return invoke(cohorts.create, req.dataset_ids)


@router.get('/cohorts/{cohort_id}')
def inspect_cohort(cohort_id: str):
    check(cohort_id)
    return invoke(cohorts.load, cohort_id)


@router.post('/train-oof', status_code=202)
def train_oof(req: CohortRun):
    from . import premove_training_service as service
    check(req.cohort_id)
    try:
        s3, bucket = connection()
        info = cohorts.load(s3, bucket, req.cohort_id)
        if not info.get('enough_groups_for_grouped_oof'):
            raise ValueError(f"Grouped OOF needs at least {cohorts.OOF_GROUPS} source groups")
        return service.start(s3, bucket, req.cohort_id, req.arm, req.train_cap, req.epochs,
                             req.mixed_precision)
    except Exception as exc:
        raise HTTPException(409, f'Training launch blocked: {type(exc).__name__}: {exc}') from exc


@router.get('/runs/{run_id}')
def run_status(run_id: str):
    from . import premove_training_service as service
    check(run_id)
    return invoke(service.status, run_id)

@router.get('/runs/{run_id}/timings')
def run_timings(run_id: str):
    from app import training_timing
    from . import premove_training_service as service
    check(run_id)
    return invoke(training_timing.read, service.RUNS + run_id + '/timings/')


@router.get('/runs')
def list_runs():
    from . import premove_training_service as service
    return invoke(service.list_runs)


@router.post('/runs/{run_id}/cancel')
def cancel_run(run_id: str):
    from . import premove_training_service as service
    check(run_id)
    try:
        return service.cancel(run_id)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post('/runs/{run_id}/resume', status_code=202)
def resume_run(run_id: str):
    from . import premove_training_service as service
    check(run_id)
    try:
        return service.resume(*connection(),run_id)
    except Exception as exc:
        raise HTTPException(409,f'Resume launch blocked: {type(exc).__name__}: {exc}') from exc


class DeleteRun(BaseModel):
    confirm_run_id: str


@router.post('/runs/{run_id}/delete-partial')
def delete_partial_run(run_id: str, request: DeleteRun):
    from . import premove_training_service as service
    check(run_id)
    try:
        return service.delete_partial_run(*connection(),run_id,request.confirm_run_id)
    except Exception as exc:
        raise HTTPException(409,f'Deletion blocked: {type(exc).__name__}: {exc}') from exc
