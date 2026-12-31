"""p_print trainer API with asynchronous OOF jobs and S3-backed status."""
import logging
import re
import json
import time
import threading
from functools import partial
from fastapi import APIRouter,HTTPException
from pydantic import BaseModel
from app.dataset_ingestion import storage as store
from . import pprint_training_service as service
from . import pprint_jobs as jobs
from . import pprint_prepare as preparation
router=APIRouter(prefix='/api/pprint-training',tags=['p_print training'])
logger=logging.getLogger(__name__)
HEX=re.compile('^[a-f0-9]{64}$')
class Dataset(BaseModel):dataset_id:str
class Cohort(BaseModel):dataset_ids:list[str]
class CohortRun(BaseModel):cohort_id:str
class FinalRunRequest(BaseModel):
    cohort_id:str
    auxiliary_cohort_id:str
    development_run_id:str
    calibration_groups:list[str]
    threshold_groups:list[str]

class CombinedRunRequest(BaseModel):
    cohort_id:str
    auxiliary_cohort_id:str
    calibration_groups:list[str]
    threshold_groups:list[str]

def connection():return store.client(),store.settings.bucket
def check(value):
    if not HEX.fullmatch(value):raise HTTPException(422,'Invalid ID')
def invoke(fn,*args):
    try:return fn(*connection(),*args)
    except HTTPException:raise
    except Exception as exc:
        logger.exception('p_print training request failed')
        raise HTTPException(422,'The training request could not be completed.') from exc
@router.get('/datasets')
def datasets():
    s3,bucket=connection();ids=[];token=None
    while True:
        kw={'Bucket':bucket,'Prefix':service.DATASETS,'MaxKeys':1000}
        if token:kw['ContinuationToken']=token
        r=s3.list_objects_v2(**kw)
        for obj in r.get('Contents',[]):
            key=obj['Key']
            if key.endswith('/COMMIT.json'):
                id=key[len(service.DATASETS):-len('/COMMIT.json')]
                if HEX.fullmatch(id):ids.append(id)
        if not r.get('IsTruncated'):break
        token=r.get('NextContinuationToken')
        if not token:raise HTTPException(502,'Incomplete S3 listing')
    from . import pprint_cohorts as cohorts
    from app.a5_dataset_release import a5_selfserve_routes as native_routes
    eligible=[];details=[];excluded=0
    locks={}
    for dataset_id in sorted(set(ids)):
        try:
            description=cohorts.discoverable_details(s3,bucket,dataset_id)
            if description is not None:
                eligible.append(dataset_id)
                details.append({'dataset_id':dataset_id,**description})
                base=service.DATASETS+dataset_id+'/'
                commit=native_routes.native.json_at(s3,bucket,base+'COMMIT.json')
                identity=native_routes._pprint_identity(s3,bucket,base,dataset_id,commit)
                if identity:locks[dataset_id]=identity['lock_id']
            else:excluded+=1
        except Exception as exc:
            # A corrupt or unreadable committed dataset must not silently enter training.
            logger.exception('Dataset discovery verification failed')
            raise HTTPException(502,'Dataset discovery verification failed.') from exc
    if locks:
        try:
            batch_names=native_routes._batch_names(s3,bucket,set(locks.values()))
        except Exception as exc:
            logger.exception('Batch name discovery failed')
            raise HTTPException(502,'Batch name discovery failed.') from exc
        for detail in details:
            detail['batch_name']=batch_names.get(locks.get(detail['dataset_id']))
    return {'datasets':eligible,'dataset_details':details,'excluded':excluded}
@router.get('/inspect')
def inspect(dataset_id:str):check(dataset_id);return invoke(service.inspect,dataset_id)
@router.post('/smoke-test')
def smoke_test(req:Dataset):check(req.dataset_id);return invoke(service.smoke_run,req.dataset_id)
@router.get('/runs')
def runs():return {'runs':invoke(service.runs)}
@router.post('/cohorts')
def create_cohort(req:Cohort):
    if len(req.dataset_ids)<2 or len(set(req.dataset_ids))!=len(req.dataset_ids):
        raise HTTPException(422,'Select at least two distinct datasets')
    for id in req.dataset_ids:check(id)
    result=invoke(service.create_cohort,req.dataset_ids)
    _invalidate_cohort_inventory()
    return result
@router.get('/cohorts/{cohort_id}')
def inspect_cohort(cohort_id:str):check(cohort_id);return invoke(service.inspect_cohort,cohort_id)

@router.get('/jobs/{job_id}/timings')
def job_timings(job_id:str):
    from app import training_timing
    check(job_id)
    return invoke(training_timing.read,jobs.PREFIX+job_id+'/timings/')

@router.post('/train-oof',status_code=202)
def train_oof(req:CohortRun):
    check(req.cohort_id)
    try:
        s3,bucket=connection()
        verified=preparation.ready(s3,bucket,req.cohort_id)
        if verified.get('ready') is not True:raise ValueError('Prepared evidence not verified')
        info=service.inspect_cohort(s3,bucket,req.cohort_id)
        if info.get('trainable') is False or info.get('training_eligible') is False:raise ValueError('Cohort is not training eligible')
        return jobs.start(s3,bucket,req.cohort_id,service.train_oof,epochs=12,batch=32,fold_mode='c1_grouped10')
    except Exception as exc:
        logger.exception('Training launch blocked')
        raise HTTPException(409,'Training launch blocked.') from exc

@router.post('/final/preflight')
def final_preflight(req:FinalRunRequest):
    from . import pprint_final_training as final
    for value in (req.cohort_id,req.auxiliary_cohort_id,req.development_run_id):check(value)
    return invoke(lambda s3,bucket: final.inspect_inputs(
        s3,bucket,req.cohort_id,req.auxiliary_cohort_id,req.calibration_groups,
        req.threshold_groups,req.development_run_id)[0])

@router.post('/final/train',status_code=202)
def final_train(req:FinalRunRequest):
    from . import pprint_final_training as final
    for value in (req.cohort_id,req.auxiliary_cohort_id,req.development_run_id):check(value)
    try:
        s3,bucket=connection()
        final.inspect_inputs(s3,bucket,req.cohort_id,req.auxiliary_cohort_id,
                             req.calibration_groups,req.threshold_groups,req.development_run_id)
        for cid in (req.cohort_id,req.auxiliary_cohort_id):
            if preparation.ready(s3,bucket,cid).get('ready') is not True:
                raise ValueError('Both cohorts require verified CPU preparation')
        runner=partial(final.train_final,auxiliary_cohort_id=req.auxiliary_cohort_id,
                       calibration_groups=req.calibration_groups,threshold_groups=req.threshold_groups,
                       development_run_id=req.development_run_id)
        return jobs.start(s3,bucket,req.cohort_id,runner,epochs=12,batch=32,job_kind='final')
    except HTTPException:raise
    except Exception as exc:
        logger.exception('Final training launch blocked')
        raise HTTPException(409,'Final training launch blocked.') from exc

def _combined_runner(auxiliary_cohort_id,calibration_groups,threshold_groups):
    from . import pprint_final_training as final
    workflow={'auxiliary_cohort_id':auxiliary_cohort_id,
              'calibration_groups':calibration_groups,'threshold_groups':threshold_groups}
    def run(s3,bucket,cohort_id,*,epochs,batch,progress,should_cancel,job_id,
            max_folds,resume_run_id,fold_mode):
        oof=service.train_oof(s3,bucket,cohort_id,epochs=epochs,batch=batch,
            progress=progress,should_cancel=should_cancel,job_id=job_id,
            max_folds=max_folds,resume_run_id=resume_run_id,fold_mode=fold_mode,
            workflow=workflow)
        progress(stage='oof_completed',phase='oof_completed',oof_run_id=oof['run_id'],
                 run_id=oof['run_id'],progress_percent=76)
        trained=final.train_final(s3,bucket,cohort_id,auxiliary_cohort_id=auxiliary_cohort_id,
            calibration_groups=calibration_groups,threshold_groups=threshold_groups,
            development_run_id=oof['run_id'],epochs=epochs,batch=batch,progress=progress,
            should_cancel=should_cancel,job_id=job_id)
        return {'run_id':trained['run_id'],'oof_run_id':oof['run_id'],
                'final_run_id':trained['run_id'],'oof_status':oof['status'],
                'final_status':trained['status']}
    return run


@router.post('/combined/preflight')
def combined_preflight(req:CombinedRunRequest):
    from . import pprint_final_training as final
    check(req.cohort_id);check(req.auxiliary_cohort_id)
    return invoke(lambda s3,bucket:final.inspect_inputs(
        s3,bucket,req.cohort_id,req.auxiliary_cohort_id,
        req.calibration_groups,req.threshold_groups,None)[0])


@router.post('/combined/train',status_code=202)
def combined_train(req:CombinedRunRequest):
    from . import pprint_final_training as final
    check(req.cohort_id);check(req.auxiliary_cohort_id)
    try:
        s3,bucket=connection()
        final.inspect_inputs(s3,bucket,req.cohort_id,req.auxiliary_cohort_id,
                             req.calibration_groups,req.threshold_groups,None)
        for cid in (req.cohort_id,req.auxiliary_cohort_id):
            if preparation.ready(s3,bucket,cid).get('ready') is not True:
                raise ValueError('Both cohorts require verified CPU preparation')
        return jobs.start(s3,bucket,req.cohort_id,
            _combined_runner(req.auxiliary_cohort_id,req.calibration_groups,req.threshold_groups),
            epochs=12,batch=32,job_kind='combined')
    except HTTPException:raise
    except Exception as exc:
        logger.exception('Combined training launch blocked')
        raise HTTPException(409,'Combined training launch blocked.') from exc

@router.get('/final/runs/{run_id}')
def final_run(run_id:str):
    from . import pprint_final_training as final
    check(run_id)
    return invoke(final.inspect_run,run_id)

@router.get('/final-runs')
def final_runs():
    from . import pprint_final_training as final
    s3,bucket=connection()
    ids=_list_ids(s3,bucket,final.FINAL_RUNS,'/COMMIT.json')
    return {'runs':[final.inspect_run(s3,bucket,rid) for rid in sorted(ids)]}

@router.get('/jobs')
def list_jobs():return {'jobs':invoke(jobs.list_jobs)}
@router.get('/jobs/{job_id}')
def status(job_id:str):check(job_id);return invoke(jobs.monitored,job_id)
@router.post('/jobs/{job_id}/cancel')
def cancel(job_id:str):check(job_id);return invoke(jobs.request_cancel,job_id)

@router.post('/prepare',status_code=202)
def prepare(req:CohortRun):
    check(req.cohort_id)
    result=invoke(preparation.start,req.cohort_id)
    _invalidate_cohort_inventory()
    return result
@router.get('/prepare/{cohort_id}')
def preparation_status(cohort_id:str):
    check(cohort_id)
    return invoke(preparation.ready,cohort_id)

# Listing is advisory. Never use this cache to authorise GPU training.
_inventory_lock=threading.Lock()
_inventory_cache={}

def _invalidate_cohort_inventory():
    with _inventory_lock:
        _inventory_cache.clear()

def _list_ids(s3,bucket,prefix,suffix):
    ids=set(); token=None
    while True:
        kw={'Bucket':bucket,'Prefix':prefix,'MaxKeys':1000}
        if token:kw['ContinuationToken']=token
        response=s3.list_objects_v2(**kw)
        for obj in response.get('Contents',[]):
            path=obj['Key']
            if path.startswith(prefix) and path.endswith(suffix):
                cid=path[len(prefix):-len(suffix)]
                if HEX.fullmatch(cid):ids.add(cid)
        if not response.get('IsTruncated'):break
        token=response.get('NextContinuationToken')
        if not token:raise HTTPException(502,'Incomplete cohort inventory')
    return ids

def _small_json(s3,bucket,key):
    try:return json.loads(s3.get_object(Bucket=bucket,Key=key)['Body'].read())
    except s3.exceptions.NoSuchKey:return None
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') in ('NoSuchKey','404','NotFound'):return None
        raise

@router.get('/cohorts')
def list_cohorts():
    s3,bucket=connection()
    with _inventory_lock:
        cached=_inventory_cache.get(bucket)
        if cached and time.monotonic()-cached[0]<30:return {'cohorts':cached[1]}
    from . import pprint_cohorts as cohorts
    probe='0'*64
    ready_prefix=preparation.key(probe,'READY.json').split(probe,1)[0]
    ids=_list_ids(s3,bucket,cohorts.COHORTS,'/COMMIT.json') | _list_ids(s3,bucket,ready_prefix,'/READY.json')
    found=[]
    for cid in sorted(ids):
        try:
            # Lightweight metadata only; do not hash or download prepared page archives.
            commit=_small_json(s3,bucket,cohorts.COHORTS+cid+'/COMMIT.json')
            ready=_small_json(s3,bucket,preparation.key(cid,'READY.json'))
            # Historical cohort layouts may not use this guessed COMMIT path.
            # Reuse the proven inspector for those cases, once per 30-second cache window.
            if not isinstance(commit,dict):
                info=service.inspect_cohort(s3,bucket,cid)
            else:
                # The compact COMMIT record alone does not prove training eligibility.
                info=service.inspect_cohort(s3,bucket,cid)
            if not isinstance(ready,dict):
                found.append({**info,'cohort_id':cid,'ready':False,'trainable':False,
                              'state':'NOT_PREPARED'});continue
            # The READY record is a display hint. Do not promote a cohort when
            # its authoritative definition explicitly rejects training.
            allowed=info.get('trainable') is not False and info.get('training_eligible') is not False
            found.append({**info,'cohort_id':cid,'ready':bool(allowed),
                          'trainable':bool(allowed),'state':'READY_RECORDED' if allowed else 'NOT_ELIGIBLE',
                          'pages':info.get('pages',ready.get('pages_total',ready.get('pages',0))),
                          'source_groups':info.get('source_groups',ready.get('source_groups',0)),
                          'verification':'required_at_training'})
        except Exception as exc:
            logger.exception('Cohort verification failed')
            found.append({'cohort_id':cid,'ready':False,'trainable':False,'state':'UNVERIFIED',
                          'error':'Cohort verification failed.'})
    with _inventory_lock:_inventory_cache[bucket]=(time.monotonic(),found)
    return {'cohorts':found}

@router.get('/runs/details')
def run_details():
    s3,bucket=connection()
    results=[]
    for rid in service.runs(s3,bucket):
        try:
            base=service.RUNS+rid+'/'
            commit=__import__('json').loads(service.read(s3,bucket,base+'COMMIT.json'))
            if commit.get('schema')!='pprint-development-run-v1':continue
            files=commit.get('files',{})
            if 'development_summary.json' not in files:continue
            summary=__import__('json').loads(service.read(s3,bucket,base+'development_summary.json',files['development_summary.json']))
            if summary.get('status')!='DEVELOPMENT_OOF_SCORED':continue
            selection=summary.get('pooled_oof_threshold') or {}
            results.append({'run_id':rid,'cohort_id':summary.get('cohort_id'),'folds':summary.get('folds'),'eligible':summary.get('eligible'),'status':summary.get('status'),
                            'threshold':selection.get('threshold'),'threshold_status':selection.get('status')})
        except Exception:
            continue
    return {'runs':results}

# Temporary Swagger-accessible development test. Never produces a full OOF COMMIT.
from typing import Literal
class OneFoldRequest(BaseModel):
    cohort_id: str
    profile: Literal['baseline_b32_e12','intermediate_b128_e12','extended_b256_e24']

@router.post('/development-test/one-fold',status_code=202,
             summary='Start a one-fold p_print training comparison')
def start_one_fold(req:OneFoldRequest):
    check(req.cohort_id)
    raise HTTPException(409,'One-fold development testing is unavailable until separate fold evidence handling is implemented')


class ResumeRequest(BaseModel):
    cohort_id: str
    run_id: str
    fold_mode: str | None = None
    epochs: int | None = None
    batch: int | None = None

@router.post('/development/resume',status_code=202)
def resume_development(req:ResumeRequest):
    check(req.cohort_id);check(req.run_id)
    return _resume_oof_run(req.run_id,req.cohort_id,req.fold_mode,req.epochs,req.batch)

@router.get('/development/recoverable-runs')
def recoverable_runs():
    return {'runs':invoke(jobs.recovery_inventory)}

class ResumeSelected(BaseModel):
    run_id: str

@router.post('/development/resume-selected',status_code=202)
def resume_selected(req:ResumeSelected):
    check(req.run_id)
    return _resume_oof_run(req.run_id)

def _resume_oof_run(run_id,cohort_id=None,fold_mode=None,epochs=None,batch=None):
    try:
        s3,bucket=connection()
        metadata=jobs.resume_metadata(s3,bucket,run_id)
        if cohort_id is not None and cohort_id!=metadata['cohort_id']:
            raise ValueError('Run belongs to a different cohort')
        if fold_mode is not None and fold_mode!=metadata['fold_mode']:
            raise ValueError('Fold mode differs from the saved run')
        if epochs is not None and epochs!=metadata['epochs']:
            raise ValueError('Epoch count differs from the saved run')
        if batch is not None and batch!=metadata['batch']:
            raise ValueError('Batch size differs from the saved run')
        if preparation.ready(s3,bucket,metadata['cohort_id']).get('ready') is not True:
            raise ValueError('CPU preparation is not READY for this cohort')
        workflow=metadata.get('workflow')
        if workflow is not None:
            if not isinstance(workflow,dict):raise ValueError('Saved combined workflow metadata is invalid')
            auxiliary=workflow.get('auxiliary_cohort_id')
            calibration=workflow.get('calibration_groups')
            threshold=workflow.get('threshold_groups')
            check(auxiliary)
            from . import pprint_final_training as final
            final.inspect_inputs(s3,bucket,metadata['cohort_id'],auxiliary,calibration,threshold,None)
            if preparation.ready(s3,bucket,auxiliary).get('ready') is not True:
                raise ValueError('Auxiliary cohort is not READY for this workflow')
            runner=_combined_runner(auxiliary,calibration,threshold)
            return jobs.start(s3,bucket,metadata['cohort_id'],runner,
                epochs=metadata['epochs'],batch=metadata['batch'],
                resume_run_id=run_id,fold_mode=metadata['fold_mode'],job_kind='combined')
        return jobs.start(s3,bucket,metadata['cohort_id'],service.train_oof,
                          epochs=metadata['epochs'],batch=metadata['batch'],
                          resume_run_id=run_id,fold_mode=metadata['fold_mode'])
    except Exception as exc:
        logger.exception('Development resume blocked')
        raise HTTPException(409,'Resume launch blocked.') from exc

class DeleteEmptyRun(BaseModel):
    run_id: str
    confirm_run_id: str
@router.post('/development/delete-partial-run')
@router.post('/development/delete-empty-run')
def delete_empty_run(req:DeleteEmptyRun):
    check(req.run_id)
    if req.confirm_run_id!=req.run_id:raise HTTPException(422,'Type the complete run ID to confirm')
    try:
        s3,bucket=connection()
        return jobs.delete_empty_run(s3,bucket,req.run_id,req.confirm_run_id)
    except Exception as exc:
        logger.exception('Partial run deletion blocked')
        raise HTTPException(409,'Deletion blocked.') from exc

class LeaseRequest(BaseModel):
    cohort_id: str
    owner_job_id: str | None = None

@router.post('/development/inspect-lease')
def inspect_lease(req:LeaseRequest):
    check(req.cohort_id)
    return invoke(jobs.inspect_lease,req.cohort_id)

@router.post('/development/clear-terminal-lease')
def clear_terminal_lease(req:LeaseRequest):
    check(req.cohort_id)
    if not req.owner_job_id:raise HTTPException(422,'Owner job ID required')
    check(req.owner_job_id)
    try:
        return invoke(jobs.clear_terminal_lease,req.cohort_id,req.owner_job_id)
    except HTTPException:raise
