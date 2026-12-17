"""Async assessment with genuine server-emitted stages and completed-page counts."""
import re, threading, uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException
from .pprint_v82f_assessment import assess

# Process-local registry: single worker only. Use shared durable storage for multi-worker deployments.
_POOL=ThreadPoolExecutor(max_workers=1,thread_name_prefix='pprint-assessment')
_LOCK=threading.RLock()
_JOBS={}
def _now():return datetime.now(timezone.utc).isoformat()
def make_router(s3_factory,bucket,incumbent_adapter,truth_adapter=None):
 router=APIRouter(prefix='/pprint-assessment',tags=['P_PRINT comparison'])
 def update(job_id,stage,completed,total,page):
  with _LOCK:
   j=_JOBS[job_id];j.update(stage=stage,completed_pages=completed,total_pages=total,current_page=page,updated_utc=_now())
 def worker(job_id,run_id):
  with _LOCK:_JOBS[job_id].update(state='RUNNING',updated_utc=_now())
  try:
   result=assess(s3_factory(),bucket,run_id,incumbent_adapter,truth_adapter,lambda *args:update(job_id,*args))
   with _LOCK:_JOBS[job_id].update(state='SUCCEEDED',stage='COMPLETE',result=result,updated_utc=_now())
  except Exception as exc:
   with _LOCK:_JOBS[job_id].update(state='FAILED',stage='FAILED',error=f'{type(exc).__name__}: {exc}',updated_utc=_now())
 @router.post('/jobs/{run_id}',status_code=202)
 def start(run_id:str):
  if not re.fullmatch('[0-9a-f]{64}',run_id):raise HTTPException(422,'Invalid run ID')
  with _LOCK:
   for key,j in _JOBS.items():
    if j['run_id']==run_id and j['state'] in ('QUEUED','RUNNING','SUCCEEDED'):return {'job_id':key,'state':j['state']}
   key=uuid.uuid4().hex
   _JOBS[key]=dict(job_id=key,run_id=run_id,state='QUEUED',stage='QUEUED',completed_pages=0,total_pages=None,current_page=None,created_utc=_now(),updated_utc=_now(),result=None,error=None)
  _POOL.submit(worker,key,run_id)
  return {'job_id':key,'state':'QUEUED'}
 @router.get('/jobs/status/{job_id}')
 def status(job_id:str):
  with _LOCK:
   if job_id not in _JOBS:raise HTTPException(404,'Unknown job (or server restarted)')
   return dict(_JOBS[job_id])
 @router.get('/run/{run_id}')
 def run(run_id:str):
  try:return assess(s3_factory(),bucket,run_id,incumbent_adapter,truth_adapter)
  except (ValueError,KeyError) as exc:raise HTTPException(422,str(exc))
 return router
