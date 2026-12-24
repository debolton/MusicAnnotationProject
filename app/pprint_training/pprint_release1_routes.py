"""CPU-only, read-only diagnostic API; no model training or promotion actions."""
from fastapi import APIRouter, HTTPException
from app.dataset_ingestion import storage as store
from .pprint_release1_diagnostics import from_s3
router=APIRouter(prefix='/api/pprint-training',tags=['p_print diagnostic assessment'])
@router.get('/development/runs/{run_id}/diagnostics')
def diagnostics(run_id:str):
    try:return from_s3(store.client(),store.settings.bucket,run_id)
    except ValueError as exc:raise HTTPException(422,str(exc)) from exc
    except Exception as exc:raise HTTPException(502,'Committed diagnostic evidence could not be verified: '+type(exc).__name__) from exc
