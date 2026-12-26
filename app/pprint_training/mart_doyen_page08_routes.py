from fastapi import APIRouter,Query,HTTPException
from fastapi.responses import StreamingResponse
from .mart_doyen_page08_forensics import forensic_zip
from ..final_evidence_upload import get_s3_client,HF_EVIDENCE_BUCKET
import io
router=APIRouter()
@router.get('/api/pprint/diagnostics/doyen-page08-forensics')
def page08_forensics(max_examples:int=Query(20,ge=1,le=60)):
    try:
        result=forensic_zip(get_s3_client(),HF_EVIDENCE_BUCKET,max_examples)
        return StreamingResponse(io.BytesIO(result),media_type='application/zip',headers={'Content-Disposition':'attachment; filename=Doyen_Page08_Forensics.zip'})
    except Exception as exc:raise HTTPException(status_code=422,detail='Page08 forensic audit failed: '+str(exc)) from exc
