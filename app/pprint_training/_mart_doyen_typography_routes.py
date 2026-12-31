"""Additional read-only route, registered by existing mart_doyen_audit_api router."""
from fastapi import APIRouter,HTTPException,Query
from fastapi.responses import Response
from .mart_doyen_typography import run,RUN_ID
router=APIRouter()
@router.get('/api/pprint/diagnostics/doyen-typography-audit')
def doyen_typography_audit(run_id:str=RUN_ID,max_pages:int=Query(40,ge=1,le=100),rows_per_page:int=Query(150,ge=10,le=500)):
    from app.final_evidence_upload import get_s3_client,HF_EVIDENCE_BUCKET
    try:
        data=run(get_s3_client(),HF_EVIDENCE_BUCKET,run_id,max_pages,rows_per_page)
        return Response(content=data,media_type='application/zip',headers={'Content-Disposition':'attachment; filename="MART_Doyen_Typography_Audit_Results.zip"'})
    except Exception as exc:
        raise HTTPException(status_code=422,detail='Typography audit failed closed: '+str(exc)) from exc
