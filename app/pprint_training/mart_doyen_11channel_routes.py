"""CPU-only downloadable audit route."""
import os
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from .mart_doyen_11channel import analyse, RUN_ID
router=APIRouter()
@router.get('/api/pprint/diagnostics/doyen-11-channel-audit')
def doyen_11_channel_audit(max_pages:int=Query(30,ge=1,le=100),per_group:int=Query(100,ge=1,le=500)):
    from ..final_evidence_upload import get_s3_client, HF_EVIDENCE_BUCKET
    try:
        data=analyse(get_s3_client(),HF_EVIDENCE_BUCKET,RUN_ID,max_pages,per_group)
    except Exception as exc:
        raise HTTPException(status_code=422,detail='11-channel evidence audit failed closed: '+str(exc)) from exc
    return Response(data,media_type='application/zip',headers={'Content-Disposition':'attachment; filename="MART_Doyen_11_Channel_Audit.zip"','Cache-Control':'no-store'})
