"""Router factory: explicit dependency injection; never invent frozen provider APIs."""
from fastapi import APIRouter,HTTPException
from .pprint_v82f_assessment import assess

def make_router(s3_factory,bucket,incumbent_adapter,truth_adapter=None):
 router=APIRouter(prefix='/pprint-assessment',tags=['P_PRINT comparison'])
 @router.get('/run/{run_id}')
 def run(run_id:str):
  try:return assess(s3_factory(),bucket,run_id,incumbent_adapter,truth_adapter)
  except (ValueError,KeyError) as exc:raise HTTPException(422,str(exc))
 return router
