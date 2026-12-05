from __future__ import annotations
import hashlib, json, os, re, subprocess, sys, threading, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download
from .config import settings

ROOT=Path(settings.run_root); ID=re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$'); PROCS={}
def utc(): return datetime.now(timezone.utc).isoformat()
def safe(v,n):
    if not ID.fullmatch(str(v or '')): raise ValueError(f'Invalid {n}.')
    return str(v)
def rdir(r): return ROOT/safe(r,'run ID')
def atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,default=str)); temporary.replace(path)
def status_file(r):
    path=rdir(r)/'status.json'
    if not path.exists(): raise FileNotFoundError(r)
    return json.loads(path.read_text())
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def choose_device(value):
    if value!='auto': return value
    try:
        import torch
        return '0' if torch.cuda.is_available() else 'cpu'
    except Exception: return 'cpu'

def resolve_initialisation(strategy, foundation_checkpoint):
    if strategy=='refresh_incumbent':
        checkpoint=Path(settings.incumbent_path)
        if not checkpoint.is_file(): raise RuntimeError(f'Frozen incumbent not found: {checkpoint}')
        return {'strategy':'refresh_incumbent','type':'approved_incumbent','checkpoint':str(checkpoint),'sha256':digest(checkpoint),'architecture':'current-incumbent'}, str(checkpoint)
    checkpoint=str(foundation_checkpoint or '').strip()
    if not checkpoint.endswith('.pt') or '/' in checkpoint or '\\' in checkpoint:
        raise ValueError('Invalid Ultralytics foundation checkpoint.')
    # Ultralytics resolves/downloads named checkpoints such as yolo11s-seg.pt.
    return {'strategy':'architecture_experiment','type':'foundation_pretrained','checkpoint':checkpoint,'sha256':None,'architecture':checkpoint.removesuffix('.pt')}, checkpoint

def _upload(run_id,run_status):
    api=HfApi(token=settings.hf_token); run=rdir(run_id); output=run/'ultralytics'; best=output/'weights/best.pt'
    initialisation=dict(run_status['initialisation'])
    downloaded=run/'foundation-cache'/Path(initialisation['checkpoint']).name
    if initialisation['type']=='foundation_pretrained' and downloaded.is_file(): initialisation['sha256']=digest(downloaded)
    manifest={'run_id':run_id,'created_utc':run_status['created_utc'],'finished_utc':run_status.get('finished_utc'),'experiment_type':run_status['strategy'],'architecture_label':run_status['architecture_label'],'initialisation':initialisation,'comparison_incumbent':{'path':settings.incumbent_path,'sha256':digest(settings.incumbent_path)},'dataset':{'repo_id':settings.dataset_repo,'repo_type':'dataset','release_id':run_status['release_id'],'revision':run_status['dataset_revision']},'configuration':{key:run_status[key] for key in ('epochs','imgsz','batch','device','patience','workers')},'output':{'best_pt_sha256':digest(best),'model_repo':settings.model_repo,'path':f"{settings.challengers_prefix}/{run_id}/weights/best.pt"},'promotion_status':'not_promoted'}
    operations=[]; destination=f'{settings.challengers_prefix}/{run_id}'
    for relative in ('weights/best.pt','weights/last.pt','results.csv','results.png','args.yaml','confusion_matrix.png','confusion_matrix_normalized.png','MaskPR_curve.png','MaskF1_curve.png'):
        path=output/relative
        if path.is_file(): operations.append(CommitOperationAdd(path_in_repo=f'{destination}/{relative}',path_or_fileobj=str(path)))
    operations.append(CommitOperationAdd(path_in_repo=f'{destination}/training_manifest.json',path_or_fileobj=json.dumps(manifest,indent=2,sort_keys=True).encode()))
    commit=api.create_commit(repo_id=settings.model_repo,repo_type='model',operations=operations,commit_message=f"challenger {run_id}: {run_status['strategy']} {run_status['architecture_label']}")
    return commit.oid,manifest

def _worker(run_id,command,environment):
    run=rdir(run_id); value=status_file(run_id); value.update(state='running',started_utc=utc(),command=command); atomic(run/'status.json',value)
    try:
        with (run/'training.log').open('w',buffering=1) as log:
            process=subprocess.Popen(command,cwd=run,env=environment,stdout=log,stderr=subprocess.STDOUT,text=True,start_new_session=True); PROCS[run_id]=process; code=process.wait()
        value=status_file(run_id); value.update(exit_code=code,finished_utc=utc())
        if value.get('state')=='cancelling': value['state']='cancelled'
        elif code: value['state']='failed'
        else:
            value['state']='uploading'; atomic(run/'status.json',value); oid,manifest=_upload(run_id,value)
            value.update(state='completed',model_commit_oid=oid,best_checkpoint=manifest['output']['path'],training_manifest=manifest,promotion_status='not_promoted')
        atomic(run/'status.json',value)
    except Exception as error:
        value=status_file(run_id); value.update(state='failed',finished_utc=utc(),error=str(error),promotion_status='not_promoted'); atomic(run/'status.json',value)
    finally: PROCS.pop(run_id,None)

def launch(release_id, strategy, foundation_checkpoint, architecture_label, epochs, imgsz, batch, requested_device, patience=30, workers=4):
    if not settings.hf_token: raise RuntimeError('HF_TOKEN is not configured.')
    initialisation,model_argument=resolve_initialisation(strategy,foundation_checkpoint)
    run_id=f"train-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"; run=rdir(run_id); run.mkdir(parents=True); dataset=run/'dataset'
    local=snapshot_download(repo_id=settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision,allow_patterns=[f'{settings.releases_prefix}/{release_id}/**'],local_dir=str(dataset),token=settings.hf_token)
    release=Path(local)/settings.releases_prefix/release_id; yaml=release/'dataset.yaml'
    if not yaml.is_file(): raise RuntimeError('Selected release does not contain dataset.yaml.')
    selected_device=choose_device(requested_device); output=run/'ultralytics'
    environment=os.environ.copy(); environment['PYTHONUNBUFFERED']='1'; environment['YOLO_CONFIG_DIR']=str(run/'foundation-cache')
    command = [
        sys.executable,
        '-c',
        'from ultralytics.cfg import entrypoint; entrypoint()',
        'segment',
        'train',
        f'model={model_argument}',
        f'data={yaml}',
        f'epochs={epochs}',
        f'imgsz={imgsz}',
        f'batch={batch}',
        f'device={selected_device}',
        f'patience={patience}',
        f'workers={workers}',
        f'project={run}',
        f'name={output.name}',
        'exist_ok=False',
        'plots=True',
        'save=True',
        'compile=False',
    ]
    revision=HfApi(token=settings.hf_token).repo_info(settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision).sha
    value={'run_id':run_id,'state':'queued','created_utc':utc(),'release_id':release_id,'dataset_revision':revision,'strategy':strategy,'architecture_label':architecture_label,'initialisation':initialisation,'epochs':epochs,'imgsz':imgsz,'batch':batch,'device':selected_device,'patience':patience,'workers':workers,'promotion_status':'not_promoted'}
    atomic(run/'status.json',value); threading.Thread(target=_worker,args=(run_id,command,environment),daemon=True).start(); return value

def status(run_id):
    value=status_file(run_id); log=rdir(run_id)/'training.log'; value['log_tail']=log.read_text(errors='replace').splitlines()[-120:] if log.exists() else []; return value
def cancel(run_id):
    value=status_file(run_id)
    if value['state'] in {'queued','running'}:
        value['state']='cancelling'; atomic(rdir(run_id)/'status.json',value); process=PROCS.get(run_id); process and process.terminate()
    return status(run_id)
def capabilities():
    try:
        import torch, ultralytics
        cuda=torch.cuda.is_available(); gpu=torch.cuda.get_device_name(0) if cuda else None; available=True
    except Exception: cuda=False;gpu=None;available=False
    return {'available':available,'cuda_available':cuda,'gpu_name':gpu,'incumbent_path':settings.incumbent_path,'incumbent_exists':Path(settings.incumbent_path).is_file(),'supported_presets':['yolo11n-seg.pt','yolo11s-seg.pt','yolo11m-seg.pt'],'custom_checkpoint_allowed':True,'note':'Custom Ultralytics segmentation checkpoint names are accepted. Availability is verified only when training starts.'}
