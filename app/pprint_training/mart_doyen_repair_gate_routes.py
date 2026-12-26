from fastapi import APIRouter,HTTPException
from fastapi.responses import StreamingResponse
import io
from .mart_doyen_repair_gate import audit
router=APIRouter()
@router.get('/api/pprint/diagnostics/doyen-repair-gate')
def doyen_repair_gate():
    try:
        from ..final_evidence_upload import get_s3_client,HF_EVIDENCE_BUCKET
        result=audit(get_s3_client(),HF_EVIDENCE_BUCKET)
        return StreamingResponse(io.BytesIO(result),media_type='application/zip',headers={'Content-Disposition':'attachment; filename=MART_Doyen_Repair_Gate_Results.zip'})
    except Exception as exc:
        raise HTTPException(status_code=422,detail='Repair gate failed closed: '+str(exc)) from exc
