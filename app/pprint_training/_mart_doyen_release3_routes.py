from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
import io
from .mart_doyen_release3 import audit, RUN_ID
router=APIRouter()
@router.get('/api/pprint/diagnostics/doyen-release3-audit')
def download_doyen_release3(max_pages:int=Query(40,ge=1,le=100)):
    try:
        from ..final_evidence_upload import get_s3_client, HF_EVIDENCE_BUCKET
        data=audit(get_s3_client(),HF_EVIDENCE_BUCKET,RUN_ID,max_pages)
        return StreamingResponse(io.BytesIO(data),media_type='application/zip',headers={'Content-Disposition':'attachment; filename=MART_Doyen_Release3_Results.zip'})
    except Exception as exc:
        raise HTTPException(status_code=422,detail='Release 3 audit failed closed: '+str(exc)) from exc
