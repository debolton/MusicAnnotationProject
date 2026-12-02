from __future__ import annotations
import hashlib,json,os,re,shutil,subprocess,sys,threading,uuid
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
from huggingface_hub import CommitOperationAdd,HfApi,snapshot_download
from .config import settings

ROOT=Path(settings.run_root);ID=re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$');LOCK=threading.Lock();PROCS={}
def utc():return datetime.now(timezone.utc).isoformat()
def safe(v,n):
    if not ID.fullmatch(str(v or '')):raise ValueError(f'Invalid {n}.')
    return str(v)
def atomic(path,value):path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,sort_keys=True,default=str));tmp.replace(path)
def rdir(r):return ROOT/safe(r,'run ID')
def stat(r):
    p=rdir(r)/'status.json'
    if not p.exists():raise FileNotFoundError(r)
    return json.loads(p.read_text())
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def device(v):
    if v=='auto':
        try:
            import torch
            return '0' if torch.cuda.is_available() else 'cpu'
        except:return 'cpu'
    return v

def _upload(run_id,status):
    api=HfApi(token=settings.hf_token);run=rdir(run_id);out=run/'ultralytics';best=out/'weights/best.pt'
    manifest={'run_id':run_id,'created_utc':status['created_utc'],'finished_utc':status.get('finished_utc'),'dataset':{'repo_id':settings.dataset_repo,'repo_type':'dataset','release_id':status['release_id'],'revision':status['dataset_revision']},'base_model':{'path':settings.incumbent_path,'sha256':status['incumbent_sha256'],'role':'frozen_incumbent'},'configuration':{k:status[k] for k in ('epochs','imgsz','batch','device','patience','workers')},'best_pt_sha256':digest(best),'promotion_status':'not_promoted'}
    files=['weights/best.pt','weights/last.pt','results.csv','results.png','args.yaml','confusion_matrix.png','confusion_matrix_normalized.png','MaskPR_curve.png','MaskF1_curve.png']
    ops=[];dest=f'{settings.challengers_prefix}/{run_id}'
    for rel in files:
        p=out/rel
        if p.is_file():ops.append(CommitOperationAdd(path_in_repo=f'{dest}/{rel}',path_or_fileobj=str(p)))
    ops.append(CommitOperationAdd(path_in_repo=f'{dest}/training_manifest.json',path_or_fileobj=json.dumps(manifest,indent=2,sort_keys=True).encode()))
    commit=api.create_commit(repo_id=settings.model_repo,repo_type='model',operations=ops,commit_message=f'challenger: {run_id}')
    return commit.oid,manifest

def _worker(run_id,command):
    run=rdir(run_id);s=stat(run_id);s.update(state='running',started_utc=utc());atomic(run/'status.json',s)
    try:
        with (run/'training.log').open('w',buffering=1) as log:
            p=subprocess.Popen(command,cwd=run,stdout=log,stderr=subprocess.STDOUT,text=True,start_new_session=True);PROCS[run_id]=p;code=p.wait()
        s=stat(run_id);s.update(exit_code=code,finished_utc=utc())
        if s.get('state')=='cancelling':s['state']='cancelled'
        elif code:s['state']='failed'
        else:
            s['state']='uploading';atomic(run/'status.json',s);oid,manifest=_upload(run_id,s);s.update(state='completed',model_commit_oid=oid,best_checkpoint=f'{settings.challengers_prefix}/{run_id}/weights/best.pt',promotion_status='not_promoted',training_manifest=manifest)
        atomic(run/'status.json',s)
    except Exception as e:s=stat(run_id);s.update(state='failed',finished_utc=utc(),error=str(e));atomic(run/'status.json',s)
    finally:PROCS.pop(run_id,None)

def launch(release_id,epochs,imgsz,batch,requested_device,patience=30,workers=4):
    if not settings.hf_token:raise RuntimeError('HF_TOKEN is not configured.')
    incumbent=Path(settings.incumbent_path)
    if not incumbent.is_file():raise RuntimeError(f'Frozen incumbent not found: {incumbent}')
    run_id=f"train-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}";run=rdir(run_id);run.mkdir(parents=True);dataset=run/'dataset'
    local=snapshot_download(repo_id=settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision,allow_patterns=[f'{settings.releases_prefix}/{release_id}/**'],local_dir=str(dataset),token=settings.hf_token)
    release=Path(local)/settings.releases_prefix/release_id;yaml=release/'dataset.yaml'
    if not yaml.is_file():raise RuntimeError('Selected release does not contain dataset.yaml.')
    # dataset.yaml path '.' resolves against cwd, so train from release folder.
    dev=device(requested_device);out=run/'ultralytics';command=[sys.executable,'-m','ultralytics','train','task=segment',f'model={incumbent}',f'data={yaml}',f'epochs={epochs}',f'imgsz={imgsz}',f'batch={batch}',f'device={dev}',f'patience={patience}',f'workers={workers}',f'project={run}',f'name=ultralytics','exist_ok=False','plots=True','save=True']
    info=HfApi(token=settings.hf_token).repo_info(settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision)
    s={'run_id':run_id,'state':'queued','created_utc':utc(),'release_id':release_id,'dataset_revision':info.sha,'incumbent_sha256':digest(incumbent),'epochs':epochs,'imgsz':imgsz,'batch':batch,'device':dev,'patience':patience,'workers':workers,'promotion_status':'not_promoted'};atomic(run/'status.json',s);threading.Thread(target=_worker,args=(run_id,command),daemon=True).start();return s

def status(run_id):
    s=stat(run_id);log=rdir(run_id)/'training.log';s['log_tail']=log.read_text(errors='replace').splitlines()[-120:] if log.exists() else [];return s

def cancel(run_id):
    s=stat(run_id)
    if s['state'] in {'queued','running'}:s['state']='cancelling';atomic(rdir(run_id)/'status.json',s);p=PROCS.get(run_id);p and p.terminate()
    return status(run_id)

def capabilities():
    try:
        import torch,ultralytics
        cuda=torch.cuda.is_available();gpu=torch.cuda.get_device_name(0) if cuda else None;available=True
    except Exception:cuda=False;gpu=None;available=False
    return {'available':available,'cuda_available':cuda,'gpu_name':gpu,'incumbent_path':settings.incumbent_path,'incumbent_exists':Path(settings.incumbent_path).is_file(),'dataset_repo':settings.dataset_repo,'model_repo':settings.model_repo}
