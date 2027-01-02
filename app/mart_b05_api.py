"""Isolated CPU-only B0-B5 background endpoint; diagnostic candidate."""
from __future__ import annotations
import csv, json, math, os, re, subprocess, sys, threading, uuid, zipfile
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import joblib
from fastapi import APIRouter, HTTPException
from fastapi import Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from .mart_b05_s3 import stage
from .final_evidence_upload import get_s3_client, HF_EVIDENCE_BUCKET

router=APIRouter(prefix='/api/mart-ablation',tags=['MART diagnostics'])
ROOT=Path(__file__).resolve().parents[1]/'runtime'/'mart_ablation'
_POOL=ThreadPoolExecutor(max_workers=1,thread_name_prefix='mart-b05-cpu')
_LOCK=threading.Lock()
_JOBS={}
_JOB_ID = re.compile(r'^[0-9a-f]{32}$')
_ARTIFACT_ID = re.compile(r'^page_[0-9]{3}$')
_RUN_ID = re.compile(r'^[0-9a-f]{64}$')
_VARIANTS = frozenset(('B0', 'CURRENT_INCUMBENT', 'CURRENT_MINUS_B0', 'B1', 'B2', 'B3', 'B4', 'B5',
                       'C0_INCUMBENTS', 'C1_PPRINT', 'C2_PREMOVE',
                       'C3_N88', 'C3_N88_BASELINE', 'C4_COMBINED', 'C4_NO_PREMOVE',
                       'C1_PPRINT_DELTA', 'C2_PREMOVE_DELTA',
                       'C3_N88_DELTA', 'C3_N88_BASELINE_DELTA',
                       'C4_COMBINED_DELTA', 'C4_NO_PREMOVE_DELTA'))
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / 'templates'))
class Page(BaseModel):
    lock_id:str
    page:str
    source:str
    supplement:dict=Field(default_factory=dict)
class RequestBody(BaseModel):
    pages:list[Page]=Field(min_length=1,max_length=12)
    advanced:bool=False
    pprint_run_id:str|None=None
    premove_run_id:str|None=None
    n88_run_id:str|None=None
    n88_baseline_run_id:str|None=None


def _get_verified(s3, bucket, key, expected, max_bytes=250_000_000):
    obj = s3.get_object(Bucket=bucket, Key=key)
    if obj.get('ContentLength', 0) > max_bytes:
        raise ValueError(f'Challenger artifact too large: {key}')
    raw = obj['Body'].read(max_bytes + 1)
    if len(raw) > max_bytes or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Challenger artifact hash mismatch: {key}')
    return raw


def _stage_pprint(s3, bucket, base, pprint_id, descriptor):
    from .pprint_training.pprint_final_training import FINAL_RUNS

    pprint_prefix = FINAL_RUNS + pprint_id + '/'
    pprint_commit = json.loads(s3.get_object(
        Bucket=bucket, Key=pprint_prefix + 'COMMIT.json')['Body'].read())
    if (pprint_commit.get('schema') != 'pprint-final-run-v1'
            or pprint_commit.get('run_id') != pprint_id
            or pprint_commit.get('promotion_authorised') is not False):
        raise ValueError('Selected p_print final run is not a committed development model')
    pprint_summary = json.loads(_get_verified(
        s3, bucket, pprint_prefix + 'summary.json',
        pprint_commit['files']['summary.json']))
    threshold = json.loads(_get_verified(
        s3, bucket, pprint_prefix + 'threshold.json',
        pprint_commit['files']['threshold.json']))
    if (pprint_summary.get('run_id') != pprint_id
            or pprint_summary.get('promotion_authorised') is not False
            or pprint_summary.get('status') != 'FINAL_DEVELOPMENT_SCORED'
            or isinstance(threshold.get('threshold'), bool)
            or not isinstance(threshold.get('threshold'), (int, float))
            or not math.isfinite(threshold['threshold'])
            or not 0.0 <= threshold['threshold'] <= 1.0):
        raise ValueError('Selected p_print run has no usable development threshold')
    pprint_dir = base / 'pprint'
    pprint_dir.mkdir()
    pprint_model = _get_verified(s3, bucket, pprint_prefix + 'model.pt',
                                 pprint_commit['files']['model.pt'])
    pprint_cal = _get_verified(s3, bucket, pprint_prefix + 'calibrator.joblib',
                               pprint_commit['files']['calibrator.joblib'])
    (pprint_dir / 'model.pt').write_bytes(pprint_model)
    (pprint_dir / 'calibrator.joblib').write_bytes(pprint_cal)
    (pprint_dir / 'threshold.json').write_text(json.dumps(threshold))
    descriptor.update(pprint_run_id=pprint_id, pprint_dir=str(pprint_dir),
                      pprint_threshold=float(threshold['threshold']))


def _stage_premove(s3, bucket, base, premove_id, descriptor):
    from .premove_training.premove_training_service import RUNS as PREMOVE_RUNS

    premove_prefix = PREMOVE_RUNS + premove_id + '/'
    premove_manifest = json.loads(s3.get_object(
        Bucket=bucket, Key=premove_prefix + 'run_manifest.json')['Body'].read())
    premove_result = json.loads(s3.get_object(
        Bucket=bucket, Key=premove_prefix + 'result.json')['Body'].read())
    arm = premove_manifest.get('arm')
    extension = '.pt' if arm == 't1' else '.joblib'
    model_name = 'models/whole' + extension
    calibrator_name = 'calibrators/whole.joblib'
    model_record = premove_manifest.get('files', {}).get(model_name)
    cal_record = premove_manifest.get('files', {}).get(calibrator_name)
    if (premove_manifest.get('schema') != 'premove-run-artifacts-v1'
            or premove_manifest.get('run_id') != premove_id
            or premove_manifest.get('role') != 'DEVELOPMENT_ONLY'
            or premove_result.get('schema') != 'premove-training-run-v1'
            or premove_result.get('run_id') != premove_id
            or premove_result.get('role') != 'DEVELOPMENT_ONLY'
            or premove_result.get('pprint_run_id') != premove_manifest.get('pprint_run_id')
            or premove_result.get('whole_model_status') != 'TRAINED'
            or not model_record or not cal_record or arm not in ('b1', 't1')):
        raise ValueError('Selected p_remove run has no verified whole model')
    premove_dir = base / 'premove'
    premove_dir.mkdir()
    model_bytes = _get_verified(s3, bucket, premove_prefix + model_name,
                                model_record['sha256'])
    cal_bytes = _get_verified(s3, bucket, premove_prefix + calibrator_name,
                              cal_record['sha256'])
    (premove_dir / ('whole' + extension)).write_bytes(model_bytes)
    (premove_dir / 'calibrator.joblib').write_bytes(cal_bytes)
    descriptor.update(premove_run_id=premove_id, premove_dir=str(premove_dir),
                      premove_arm=arm, premove_pprint_run_id=premove_manifest.get('pprint_run_id'),
                      premove_model=str(premove_dir / ('whole' + extension)),
                      premove_calibrator=str(premove_dir / 'calibrator.joblib'))


def _stage_n88(s3, bucket, base, n88_id, descriptor, baseline=False):
    from .a5_dataset_release.a5_n88_training_service import RUNS_PREFIX as N88_RUNS

    n88_prefix = N88_RUNS + n88_id + '/'
    n88_commit = json.loads(s3.get_object(
        Bucket=bucket, Key=n88_prefix + 'COMMIT.json')['Body'].read())
    n88_files = n88_commit.get('files') or {}
    if n88_commit.get('schema') != 'a5-n88-training-run-v1' or n88_commit.get('run_id') != n88_id:
        raise ValueError('Selected N88 run is not committed')
    n88_result = json.loads(_get_verified(
        s3, bucket, n88_prefix + 'result.json', n88_files['result.json']))
    if (n88_result.get('run_id') != n88_id
            or n88_result.get('role') != 'DEVELOPMENT_ONLY'
            or n88_result.get('training_ready_for_promotion') is not False
            or n88_result.get('labels_are_provisional') is not True):
        raise ValueError('Selected N88 run is not a development-only challenger')
    n88_dir = base / ('n88_baseline' if baseline else 'n88')
    n88_dir.mkdir()
    n88_model = _get_verified(s3, bucket, n88_prefix + 'models/whole.pt',
                              n88_files['models/whole.pt'])
    n88_cal = _get_verified(s3, bucket, n88_prefix + 'calibrators/whole.joblib',
                            n88_files['calibrators/whole.joblib'])
    n88_schema = _get_verified(s3, bucket, n88_prefix + 'channel_schema.json',
                                n88_files['channel_schema.json'])
    (n88_dir / 'whole.pt').write_bytes(n88_model)
    (n88_dir / 'whole.joblib').write_bytes(n88_cal)
    (n88_dir / 'channel_schema.json').write_bytes(n88_schema)
    schema = json.loads(n88_schema)
    premove_run_id = n88_result.get('premove_run_id')
    pprint_run_id = n88_result.get('pprint_run_id')
    channels = schema.get('channels') or []
    uses_premove = {'p_remove_value', 'p_remove_available'}.issubset(channels)
    if (schema.get('premove_run_id') != premove_run_id
            or schema.get('pprint_run_id') != pprint_run_id
            or uses_premove != bool(premove_run_id)
            or (premove_run_id and not _RUN_ID.fullmatch(premove_run_id))):
        raise ValueError('N88 p_remove training identity mismatch')
    if baseline:
        if premove_run_id:
            raise ValueError('N88 baseline must be trained without p_remove')
        descriptor.update(n88_baseline_run_id=n88_id, n88_baseline_dir=str(n88_dir),
                          n88_baseline_pprint_run_id=pprint_run_id)
    else:
        descriptor.update(n88_run_id=n88_id, n88_dir=str(n88_dir),
                          n88_premove_run_id=premove_run_id,
                          n88_pprint_run_id=pprint_run_id)


def _stage_challengers(s3, bucket, job_path, selections, strict_pack=False):
    base = job_path / 'challengers'
    base.mkdir()
    descriptor = {}
    for name, stage_model in (('pprint_run_id', _stage_pprint),
                              ('premove_run_id', _stage_premove),
                              ('n88_run_id', _stage_n88)):
        if selections.get(name):
            stage_model(s3, bucket, base, selections[name], descriptor)
    if selections.get('n88_baseline_run_id'):
        _stage_n88(s3, bucket, base, selections['n88_baseline_run_id'], descriptor, baseline=True)
    if descriptor.get('n88_premove_run_id') and (
            descriptor.get('n88_premove_run_id') != descriptor.get('premove_run_id')):
        raise ValueError('Select the p_remove run used to train the selected N88 model')
    if (descriptor.get('n88_premove_run_id')
            and descriptor.get('n88_pprint_run_id') != descriptor.get('premove_pprint_run_id')):
        raise ValueError('N88 and p_remove training inputs use different p_print runs')
    for key, label in (('premove_pprint_run_id', 'p_remove'),
                       ('n88_pprint_run_id', 'N88'),
                       ('n88_baseline_pprint_run_id', 'baseline N88')):
        lineage = descriptor.get(key)
        if lineage is not None and lineage != descriptor.get('pprint_run_id'):
            raise ValueError(f'Select the p_print run used to train the selected {label} model')
    if strict_pack:
        selected_pprint = descriptor.get('pprint_run_id')
        if (not selected_pprint
                or descriptor.get('premove_pprint_run_id') != selected_pprint
                or descriptor.get('n88_pprint_run_id') != selected_pprint):
            raise ValueError('Challenger pack must use one p_print run across all selected models')
        if descriptor.get('n88_premove_run_id') != descriptor.get('premove_run_id'):
            raise ValueError('Challenger N88 must be trained with the selected p_remove run')

    descriptor_path = base / 'manifest.json'
    descriptor_path.write_text(json.dumps(descriptor, indent=2))
    return descriptor_path


def _run(job_id, items, selections=None, advanced=False):
    path=ROOT/job_id
    try:
        with _LOCK:_JOBS[job_id]['state']='STAGING'
        manifest=stage(get_s3_client(),HF_EVIDENCE_BUCKET,items,path/'evidence')
        from .mart_b05_fresh import add_yolo_confidence
        manifest=add_yolo_confidence(manifest)
        command=[sys.executable,'-m','app.mart_b05_benchmark','--manifest',str(manifest),
                 '--output',str(path/'results')]
        if not advanced:
            command.append('--quick')
        if selections:
            with _LOCK:_JOBS[job_id]['state']='STAGING_CHALLENGERS'
            descriptor = _stage_challengers(get_s3_client(), HF_EVIDENCE_BUCKET,
                                             path, selections, strict_pack=not advanced)
            command.extend(['--challengers', str(descriptor)])
        with _LOCK:_JOBS[job_id]['state']='RUNNING'
        output=path/'results'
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


@router.get('/sources')
def sources():
    from .a5_dataset_release import a5_native_pipeline as native
    from .a5_dataset_release import a5_selfserve_routes as selfserve
    s3, bucket = native.connection()
    locks = selfserve.list_commits(s3, bucket, native.PREFIX)
    names = selfserve._batch_names(s3, bucket, set(locks))
    return {'releases': [{'lock_id': lock, 'name': names.get(lock)} for lock in locks]}


@router.get('/n88-runs')
def n88_runs():
    from .a5_dataset_release import a5_n88_training_service as n88
    from .a5_dataset_release import a5_selfserve_routes as selfserve
    from .a5_dataset_release import a5_native_pipeline as native
    s3, bucket = native.connection()
    runs = []
    for run_id in selfserve.list_commits(s3, bucket, n88.RUNS_PREFIX):
        prefix = n88.RUNS_PREFIX + run_id + '/'
        commit = json.loads(s3.get_object(Bucket=bucket, Key=prefix + 'COMMIT.json')['Body'].read())
        files = commit.get('files') or {}
        if (commit.get('schema') != 'a5-n88-training-run-v1'
                or commit.get('run_id') != run_id
                or not all(files.get(name) for name in
                           ('result.json', 'models/whole.pt', 'calibrators/whole.joblib', 'channel_schema.json'))):
            continue
        result = json.loads(_get_verified(s3, bucket, prefix + 'result.json', files['result.json']))
        if (result.get('run_id') == run_id and result.get('role') == 'DEVELOPMENT_ONLY'
                and result.get('training_ready_for_promotion') is False
                and result.get('labels_are_provisional') is True):
            runs.append({'run_id': run_id, 'model': result.get('model'), 'pages': result.get('pages'),
                         'premove_run_id': result.get('premove_run_id'),
                         'pprint_run_id': result.get('pprint_run_id')})
    return {'runs': runs}


@router.get('/premove-runs')
def premove_runs():
    from .premove_training import premove_training_service as premove

    s3, bucket = get_s3_client(), HF_EVIDENCE_BUCKET
    runs = []
    for run in premove.list_runs(s3, bucket)['runs']:
        if run.get('state') != 'completed' or run.get('arm') not in ('b1', 't1'):
            continue
        run_id = run['run_id']
        prefix = premove.RUNS + run_id + '/'
        try:
            manifest = json.loads(s3.get_object(
                Bucket=bucket, Key=prefix + 'run_manifest.json')['Body'].read())
            result = json.loads(s3.get_object(
                Bucket=bucket, Key=prefix + 'result.json')['Body'].read())
        except Exception as exc:
            code = getattr(exc, 'response', {}).get('Error', {}).get('Code')
            if code in ('404', 'NoSuchKey', 'NotFound'):
                continue
            raise
        extension = '.pt' if run['arm'] == 't1' else '.joblib'
        model_name = 'models/whole' + extension
        calibrator_name = 'calibrators/whole.joblib'
        if not isinstance(manifest, dict) or not isinstance(result, dict):
            continue
        files = manifest.get('files') or {}
        if not isinstance(files, dict):
            continue
        model_record, calibrator_record = files.get(model_name), files.get(calibrator_name)
        if (not isinstance(model_record, dict) or not isinstance(calibrator_record, dict)
                or manifest.get('schema') != 'premove-run-artifacts-v1'
                or manifest.get('run_id') != run_id
                or manifest.get('arm') != run['arm']
                or manifest.get('role') != 'DEVELOPMENT_ONLY'
                or result.get('schema') != 'premove-training-run-v1'
                or result.get('run_id') != run_id
                or result.get('role') != 'DEVELOPMENT_ONLY'
                or result.get('whole_model_status') != 'TRAINED'
                or result.get('pprint_run_id') != manifest.get('pprint_run_id')
                or not all(isinstance(record.get('sha256'), str)
                           and re.fullmatch(r'[0-9a-f]{64}', record['sha256'])
                           for record in (model_record, calibrator_record))):
            continue
        for name, record in ((model_name, model_record), (calibrator_name, calibrator_record)):
            try:
                artifact = s3.head_object(Bucket=bucket, Key=prefix + name)
            except Exception as exc:
                code = getattr(exc, 'response', {}).get('Error', {}).get('Code')
                if code in ('404', 'NoSuchKey', 'NotFound'):
                    break
                raise
            if artifact.get('ContentLength') != record.get('bytes'):
                break
        else:
            runs.append({**run, 'pprint_run_id': result.get('pprint_run_id')})
    return {'runs': runs}


@router.get('/jobs')
def list_jobs():
    with _LOCK:
        return {'jobs': [dict(job) for job in _JOBS.values()]}


@router.post('/jobs',status_code=202)
def create_job(body:RequestBody):
    if not os.getenv('MART_B05_DIAGNOSTICS_ENABLED')=='1':
        raise HTTPException(403,'B0-B5 diagnostics disabled')
    if body.n88_baseline_run_id and not body.advanced:
        raise HTTPException(422, 'The N88 comparison model requires advanced diagnostics')
    selections = {name: getattr(body, name) for name in
                  ('pprint_run_id', 'premove_run_id', 'n88_run_id', 'n88_baseline_run_id')}
    if any(value and not _RUN_ID.fullmatch(value) for value in selections.values()):
        raise HTTPException(422, 'Invalid challenger run ID')
    if not any(selections.values()):
        selections = None
    elif not body.advanced and not all(
            selections.get(name) for name in ('pprint_run_id', 'premove_run_id', 'n88_run_id')):
        raise HTTPException(422, 'Quick review requires a complete p_print / p_remove / N88 challenger pack')
    with _LOCK:
        if any(v['state'] in ('QUEUED','STAGING','STAGING_CHALLENGERS','RUNNING')
               for v in _JOBS.values()):
            raise HTTPException(409,'Diagnostic job already running')
        job_id=uuid.uuid4().hex
        _JOBS[job_id]={'job_id':job_id,'state':'QUEUED','challenger_comparison':bool(selections),
                       'page': body.pages[0].page, 'source': body.pages[0].source}
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/job_id).mkdir(exist_ok=False)
    _POOL.submit(_run,job_id,[p.model_dump() for p in body.pages],selections,body.advanced)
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


@router.get('/jobs/{job_id}/challengers')
def challenger_results(job_id: str):
    status(job_id)
    file = ROOT / job_id / 'results' / 'challenger_results.csv'
    if not file.is_file():
        return {'rows': []}
    with file.open(newline='') as stream:
        return {'rows': list(csv.DictReader(stream))}

@router.get('/jobs/{job_id}/download')
def download(job_id:str):
    status(job_id)
    file=ROOT/job_id/'results.zip'
    if not file.is_file():raise HTTPException(409,'ZIP not ready')
    return FileResponse(file,filename='MART_B0_B5_'+job_id+'.zip')


@router.get('/jobs/{job_id}/pages')
def pages(job_id: str):
    status(job_id)
    if not _JOB_ID.fullmatch(job_id):
        raise HTTPException(422, 'Invalid job ID')
    manifest_path = ROOT / job_id / 'evidence' / 'manifest.json'
    if not manifest_path.is_file():
        raise HTTPException(409, 'Page evidence is not ready')
    manifest = json.loads(manifest_path.read_text())
    return {'pages': [
        {'id': page['artifact_id'], 'page': page['page'], 'source': page['source']}
        for page in manifest['pages'] if _ARTIFACT_ID.fullmatch(page['artifact_id'])
    ]}


@router.get('/jobs/{job_id}/pages/{artifact_id}/image/{image}')
def page_image(job_id: str, artifact_id: str, image: str):
    roster = pages(job_id)['pages']
    if not _ARTIFACT_ID.fullmatch(artifact_id) or not any(p['id'] == artifact_id for p in roster):
        raise HTTPException(404, 'Unknown page')
    if image in ('observed', 'clean', 'seed'):
        path = ROOT / job_id / 'evidence' / artifact_id / (image + '.png')
    elif image in _VARIANTS:
        path = ROOT / job_id / 'results' / f'{artifact_id}_{image}.png'
    else:
        raise HTTPException(404, 'Unknown image')
    if not path.is_file():
        raise HTTPException(404, 'Image not available for this job')
    return FileResponse(path, media_type='image/png', headers={'Cache-Control': 'no-store'})


@router.get('/viewer', include_in_schema=False, response_class=HTMLResponse)
def viewer(request: Request):
    return templates.TemplateResponse(request=request, name='mart_ablation_viewer.html')
