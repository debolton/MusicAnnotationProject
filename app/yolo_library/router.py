from fastapi import APIRouter, HTTPException, Response, Body
from fastapi.responses import HTMLResponse, Response
from PIL import Image
import io, numpy as np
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

def _red_overlay(image_bytes: bytes, mask_bytes: bytes, alpha: float=.48) -> bytes:
    image=Image.open(io.BytesIO(image_bytes)).convert('RGB')
    mask=Image.open(io.BytesIO(mask_bytes)).convert('L')
    if image.size != mask.size: mask=mask.resize(image.size, Image.Resampling.NEAREST)
    a=np.asarray(image,dtype=np.float32); m=np.asarray(mask)>0
    red=np.zeros_like(a); red[...,0]=255
    a[m]=a[m]*(1-alpha)+red[m]*alpha
    out=Image.fromarray(np.clip(a,0,255).astype(np.uint8)); buf=io.BytesIO(); out.save(buf,'PNG'); return buf.getvalue()

@router.get('/items/{item_id}/annotated-preview')
def annotated_preview(item_id:str, alpha:float=.48):
    s=HFTrainingStore(); idx=s.index()['items']; item=next((x for x in idx if x['id']==item_id),None)
    if not item: raise HTTPException(404,'Training item not found')
    if not item.get('mask_path'): raise HTTPException(404,'No authoritative mask available')
    try:return Response(_red_overlay(s.file_bytes(item['image_path']),s.file_bytes(item['mask_path']),max(0,min(alpha,.9))),media_type='image/png',headers={'Cache-Control':'private, max-age=300'})
    except Exception as e: raise HTTPException(409,str(e))

@router.post('/batch-review')
def batch_review(payload:dict=Body(...)):
    ids=payload.get('item_ids') or []; status=payload.get('status'); reason=payload.get('reason','Batch review'); note=payload.get('note',''); expected=payload.get('expected_revision')
    if status not in {'approved','needs_review','quarantined'}: raise HTTPException(422,'Invalid status')
    if not ids or len(ids)>500: raise HTTPException(422,'Batch must contain 1-500 items')
    s=HFTrainingStore(); done=[]
    try:
        for iid in ids: done.append(s.review(iid,status,reason,note,expected)); expected=None
        return {'ok':True,'updated':len(done),'revision':s.revision()}
    except Exception as e: raise HTTPException(409,str(e))
