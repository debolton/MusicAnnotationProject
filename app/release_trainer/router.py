from fastapi import APIRouter,HTTPException
from .models import ReleaseBuildRequest,TrainingRequest
from .release_builder import ReleaseBuilder
from .training import launch,status,cancel,capabilities
router=APIRouter(prefix='/api/release-trainer',tags=['release-trainer'])
def builder():
    try:return ReleaseBuilder()
    except Exception as e:raise HTTPException(503,str(e))
@router.get('/preflight')
def preflight(validation_percent:int=20):
    try:return builder().preflight(validation_percent)
    except Exception as e:raise HTTPException(409,str(e))
@router.get('/releases')
def releases():return builder().list_releases()
@router.post('/releases')
def build_release(body:ReleaseBuildRequest):
    try:return builder().build(body.release_id,body.validation_percent,body.seed,body.note)
    except Exception as e:raise HTTPException(409,str(e))
@router.get('/capabilities')
def caps():return capabilities()
@router.post('/training-runs')
def train(body: TrainingRequest):
    try:
        return launch(body.release_id, body.strategy, body.foundation_checkpoint,
                      body.architecture_label, body.epochs, body.imgsz, body.batch,
                      body.device, body.patience, body.workers)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        raise HTTPException(409, str(error)) from error

@router.get('/training-runs/{run_id}')
def run_status(run_id:str):
    try:return status(run_id)
    except FileNotFoundError:raise HTTPException(404,'Run not found')
@router.post('/training-runs/{run_id}/cancel')
def run_cancel(run_id:str):
    try:return cancel(run_id)
    except FileNotFoundError:raise HTTPException(404,'Run not found')
