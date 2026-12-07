from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from .core import Ingester

router = APIRouter(prefix="/api/dataset-ingestion", tags=["dataset-ingestion"])

class ObjectSelection(BaseModel):
    sample_ids: list[str] = Field(default_factory=list)

class LockedObjectSelection(ObjectSelection):
    lock_id: str

def service() -> Ingester:
    try:
        return Ingester()
    except Exception as error:
        raise HTTPException(503, str(error)) from error

@router.get("/scan")
def scan():
    try:
        return service().scan()
    except Exception as error:
        raise HTTPException(409, str(error)) from error

@router.post("/lock")
def lock(body: ObjectSelection):
    try:
        return service().create_lock(body.sample_ids)
    except Exception as error:
        raise HTTPException(409, str(error)) from error

@router.post("/preflight")
def preflight(body: LockedObjectSelection):
    try:
        return service().preflight(body.sample_ids, body.lock_id)
    except Exception as error:
        raise HTTPException(409, str(error)) from error

@router.post("/ingest")
def ingest(body: LockedObjectSelection):
    try:
        return service().ingest(body.sample_ids, body.lock_id)
    except Exception as error:
        raise HTTPException(409, str(error)) from error
