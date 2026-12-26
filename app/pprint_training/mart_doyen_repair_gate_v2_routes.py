from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
import io
from .mart_doyen_repair_gate_v2 import audit
router=APIRouter()
@router.get('/api/pprint/diagnostics/doyen-repair-gate-v2')
def doyen_repair_gate_v2():
    try:
        from ..final_evidence_upload import get_s3_client, HF_EVIDENCE_BUCKET
        return StreamingResponse(io.BytesIO(audit(get_s3_client(),HF_EVIDENCE_BUCKET)),media_type='application/zip',headers={'Content-Disposition':'attachment; filename=MART_Doyen_Repair_Gate_v2_results.zip'})
    except Exception as exc:
        raise HTTPException(status_code=422,detail=f'Repair gate failed closed: {type(exc).__name__}: {exc}') from exc
