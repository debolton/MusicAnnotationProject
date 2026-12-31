import io
from fastapi import APIRouter,HTTPException
from fastapi.responses import StreamingResponse
from ..final_evidence_upload import get_s3_client,HF_EVIDENCE_BUCKET
from .mart_doyen_page08_numeric import run
router=APIRouter()
@router.get('/api/pprint/diagnostics/doyen-page08-numeric')
def download_numeric():
    try:
        result=run(get_s3_client(),HF_EVIDENCE_BUCKET)
        return StreamingResponse(io.BytesIO(result),media_type='application/zip',headers={'Content-Disposition':'attachment; filename=Doyen_Page08_Numeric.zip'})
    except Exception as exc:raise HTTPException(status_code=422,detail='Numeric audit failed closed: '+str(exc)) from exc
