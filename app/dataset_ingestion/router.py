from fastapi import APIRouter,HTTPException
from .core import Ingester
from .models import ObjectSelection
router=APIRouter(prefix='/api/dataset-ingestion',tags=['dataset-ingestion'])
def service():
    try:return Ingester()
    except Exception as e:raise HTTPException(503,str(e))
@router.get('/scan')
def scan():
    try:return service().scan()
    except Exception as e:raise HTTPException(409,str(e))
@router.post('/preflight')
def preflight(body:ObjectSelection):
    try:return service().preflight(body.sample_ids)
    except Exception as e:raise HTTPException(409,str(e))
@router.post('/ingest')
def ingest(body:ObjectSelection):
    try:return service().ingest(body.sample_ids)
    except Exception as e:raise HTTPException(409,str(e))
