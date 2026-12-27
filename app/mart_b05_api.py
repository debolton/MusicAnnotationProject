"""Isolated CPU-only B0-B5 background endpoint; diagnostic candidate."""
from __future__ import annotations
import json, os, subprocess, sys, threading, uuid, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .mart_b05_s3 import stage
from .final_evidence_upload import get_s3_client, HF_EVIDENCE_BUCKET

router=APIRouter(prefix='/api/mart-ablation',tags=['MART diagnostics'])
ROOT=Path(__file__).resolve().parents[1]/'runtime'/'mart_ablation'
_POOL=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mart-b05-cpu')
_LOCK=threading.Lock()
_JOBS={}
class Page(BaseModel):
    lock_id:str
    page:str
    source:str
    supplement:dict=Field(default_factory=dict)
class RequestBody(BaseModel):
    pages:list[Page]=Field(min_length=1,max_length=12)

def _run(job_id, items):
    path=ROOT/job_id
    try:
        with _LOCK:_JOBS[job_id]['state']='STAGING'
        manifest=stage(get_s3_client(),HF_EVIDENCE_BUCKET,items,path/'evidence')
        from .mart_b05_fresh import add_yolo_confidence
        manifest=add_yolo_confidence(manifest)
        with _LOCK:_JOBS[job_id]['state']='RUNNING'
        output=path/'results'
        command=[sys.executable,'-m','app.mart_b05_benchmark','--manifest',str(manifest),'--output',str(output)]
        env=dict(os.environ);env['CUDA_VISIBLE_DEVICES']='';env['OMP_NUM_THREADS']='2'
        with (path/'runner.log').open('wb') as log:
            result=subprocess.run(command,cwd=Path(__file__).resolve().parents[1],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=7200,check=False)
        summary=json.loads((output/'summary.json').read_text()) if (output/'summary.json').is_file() else {}
        with _LOCK:_JOBS[job_id].update(state='COMPLETE' if result.returncode==0 and summary.get('attribution_allowed') else 'NOT_VALIDATED',summary=summary)
        with zipfile.ZipFile(path/'results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for file in sorted(output.rglob('*')):
                if file.is_file():z.write(file,file.relative_to(output))
    except Exception as exc:
        with _LOCK:_JOBS[job_id].update(state='FAILED',error=type(exc).__name__+': '+str(exc)[:300])

@router.post('/jobs',status_code=202)
def create_job(body:RequestBody):
    if not os.getenv('MART_B05_DIAGNOSTICS_ENABLED')=='1':
        raise HTTPException(403,'B0-B5 diagnostics disabled')
    with _LOCK:
        if any(v['state'] in ('QUEUED','STAGING','RUNNING') for v in _JOBS.values()):
            raise HTTPException(409,'Diagnostic job already running')
        job_id=uuid.uuid4().hex
        _JOBS[job_id]={'job_id':job_id,'state':'QUEUED'}
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/job_id).mkdir(exist_ok=False)
    _POOL.submit(_run,job_id,[p.model_dump() for p in body.pages])
    return _JOBS[job_id]

@router.get('/jobs/{job_id}')
def status(job_id:str):
    with _LOCK:
        if job_id not in _JOBS:raise HTTPException(404,'Unknown job (process restart clears in-memory state)')
        return dict(_JOBS[job_id])

@router.get('/jobs/{job_id}/results')
def results(job_id:str):
    status(job_id)
    file=ROOT/job_id/'results'/'summary.json'
    if not file.is_file():raise HTTPException(409,'Results not ready')
    return json.loads(file.read_text())

@router.get('/jobs/{job_id}/download')
def download(job_id:str):
    status(job_id)
    file=ROOT/job_id/'results.zip'
    if not file.is_file():raise HTTPException(409,'ZIP not ready')
    return FileResponse(file,filename='MART_B0_B5_'+job_id+'.zip')
