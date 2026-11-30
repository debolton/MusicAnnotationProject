from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import HTMLResponse
from pathlib import Path
from .storage import HFTrainingStore
from .models import ReviewUpdate, MaskCorrection, ReleaseRequest, TrainingRequest
from .training import launch, status

router=APIRouter(prefix='/api/training-library',tags=['training-library'])

def store():
    try:return HFTrainingStore()
    except Exception as e: raise HTTPException(503,str(e))

@router.get('/items')
def items(): return store().index()

@router.get('/file')
def file(path:str):
    try: return Response(store().file_bytes(path),media_type='image/png',headers={'Cache-Control':'private, max-age=60'})
    except Exception as e: raise HTTPException(404,str(e))

@router.post('/items/{item_id}/review')
def review(item_id:str,body:ReviewUpdate):
    try:return store().review(item_id,body.status,body.reason,body.note,body.expected_revision)
    except Exception as e: raise HTTPException(409,str(e))

@router.post('/items/{item_id}/correct-mask')
def correct(item_id:str,body:MaskCorrection):
    try:return store().correct_mask(item_id,body.mask_png_base64,body.reason,body.note,body.expected_revision)
    except Exception as e: raise HTTPException(409,str(e))

@router.post('/duplicates/scan')
def duplicates(): return store().duplicate_scan()

@router.post('/releases')
def release(body:ReleaseRequest):
    # Release creation is intentionally fail-closed until the existing builder's exact manifest contract is wired in.
    raise HTTPException(501,'Wire this endpoint to the existing immutable dataset builder. Do not copy only visible files or mutate a prior release.')

@router.post('/training-runs')
def train(body:TrainingRequest):
    try:return launch(body.release_id,body.epochs,body.imgsz,body.batch,body.device)
    except Exception as e: raise HTTPException(409,str(e))

@router.get('/training-runs/{run_id}')
def train_status(run_id:str):
    try:return status(run_id)
    except FileNotFoundError: raise HTTPException(404,'Training run not found')
