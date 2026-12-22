"""In-process background jobs with S3 progress, cooperative cancellation and fail-closed recovery.
One worker per Space process; S3 conditional lease prevents duplicate active jobs.
"""
from __future__ import annotations
import json, threading, uuid, time, os
from datetime import datetime,timezone
from botocore.exceptions import ClientError
from . import pprint_cohorts as cohort

PREFIX='music_annotation_evidence/v89_p_print/jobs/'
TERMINAL={'COMPLETED','FAILED','CANCELLED','INTERRUPTED'}
_LOCK=threading.Lock()
_ACTIVE={}

def utc():return datetime.now(timezone.utc).isoformat()
def key(jid,name):return PREFIX+jid+'/'+name
def put(s3,bucket,jid,state):
    state={**state,'updated_utc':utc()}
    s3.put_object(Bucket=bucket,Key=key(jid,'status.json'),Body=json.dumps(state,sort_keys=True).encode(),ContentType='application/json')
    return state
def get(s3,bucket,jid):
    if not cohort.HEX.fullmatch(jid):raise ValueError('Invalid job ID')
    return json.loads(cohort.get(s3,bucket,key(jid,'status.json')))
def cancelled(s3,bucket,jid):
    try:return json.loads(cohort.get(s3,bucket,key(jid,'cancel.json'))).get('cancel_requested') is True
    except ClientError as exc:
        if exc.response.get('Error',{}).get('Code') in ('NoSuchKey','404'):return False
        raise

def request_cancel(s3,bucket,jid):
    status=get(s3,bucket,jid)
    if status['state'] in TERMINAL:return status
    s3.put_object(Bucket=bucket,Key=key(jid,'cancel.json'),Body=json.dumps({'cancel_requested':True,'requested_utc':utc()}).encode())
    return {**status,'cancel_requested':True}

# Explicit comparison profiles. All other previously permitted 12-epoch jobs remain adaptive.
COMPARISON_PROFILES = {
    (32, 12): 'baseline_b32_e12',
    (128, 12): 'intermediate_b128_e12',
    (256, 24): 'extended_b256_e24',
}
def training_profile(batch, epochs):
    batch=int(batch); epochs=int(epochs)
    if (batch,epochs) in COMPARISON_PROFILES:
        return COMPARISON_PROFILES[(batch,epochs)], True
    if 1 <= epochs <= 12 and 16 <= batch <= 512:
        return 'adaptive_legacy', False
    raise ValueError('Unapproved training settings; 24 epochs requires batch 256')

def start(s3,bucket,cohort_id,runner,epochs=12,batch=256,max_folds=None,resume_run_id=None,fold_mode='logo'):
    if not cohort.HEX.fullmatch(cohort_id):raise ValueError('Invalid cohort ID')
    # Validate cohort before scheduling; Doyen's one group is blocked.
    definition,_,_,_=cohort.load(s3,bucket,cohort_id)
    if fold_mode not in ('logo','grouped10'):raise ValueError('Invalid fold mode')
    if resume_run_id and not cohort.HEX.fullmatch(resume_run_id):raise ValueError('Invalid resume run')
    jid=uuid.uuid4().hex+uuid.uuid4().hex
    profile_name, fixed_batch = training_profile(batch,epochs)
    if max_folds not in (None,1):raise ValueError("Only one-fold development tests are supported")
    initial={'job_id':jid,'cohort_id':cohort_id,'state':'QUEUED','stage':'queued',
             'progress_percent':0,'fold':0,'folds_total':(10 if fold_mode=='grouped10' else definition['source_groups']),
             'epoch':0,'epochs_total':epochs,'cancel_requested':False,
             'run_id':resume_run_id,'resume_run_id':resume_run_id,'fold_mode':fold_mode,'error':None,'training_profile':profile_name,'fixed_batch':fixed_batch,'requested_batch_size':int(batch),'development_test':max_folds==1,'max_folds':max_folds,'started_utc':utc(),'worker_generation':uuid.uuid4().hex}
    # An in-process job is not durable across Space restarts. State persists to S3.
    with _LOCK:
        active=[x for x,t in _ACTIVE.items() if t.is_alive()]
        if active:raise RuntimeError('A training job is already active in this Space process')
        # Fail closed: a single cohort lease; stale leases require manual investigation.
        lease_key=PREFIX+'leases/'+cohort_id+'.json'
        s3.put_object(Bucket=bucket,Key=lease_key,Body=json.dumps({'job_id':jid,'cohort_id':cohort_id}).encode(),IfNoneMatch='*')
        try:put(s3,bucket,jid,initial)
        except BaseException:
            s3.delete_object(Bucket=bucket,Key=lease_key)
            raise
        def worker():
            current=dict(initial)
            def report(**fields):
                current.update(fields)
                put(s3,bucket,jid,current)
            try:
                report(state='RUNNING',stage='loading_cohort')
                result=runner(s3,bucket,cohort_id,epochs=epochs,batch=batch,
                              progress=report,should_cancel=lambda:cancelled(s3,bucket,jid),job_id=jid,max_folds=max_folds,resume_run_id=resume_run_id,fold_mode=fold_mode)
                if cancelled(s3,bucket,jid):
                    report(state='CANCELLED',stage='cancelled',cancel_requested=True)
                elif max_folds==1:
                    report(state='COMPLETED',stage='completed_development_test',development_result='COMPLETED_DEVELOPMENT_TEST',progress_percent=100,
                           run_id=result.get('run_id'))
                else:
                    report(state='COMPLETED',stage='completed',progress_percent=100,
                           run_id=result.get('run_id'))
            except TrainingCancelled:
                report(state='CANCELLED',stage='cancelled',cancel_requested=True)
            except Exception as exc:
                report(state='FAILED',stage='failed',error=f'{type(exc).__name__}: {exc}')
            finally:
                # The lease cannot expire or be taken over. Only its original worker releases it.
                try:
                    lease=json.loads(cohort.get(s3,bucket,lease_key))
                    if lease.get('job_id')==jid:
                        s3.delete_object(Bucket=bucket,Key=lease_key)
                finally:
                    with _LOCK:_ACTIVE.pop(jid,None)
        t=threading.Thread(target=worker,name='pprint-oof-'+jid[:8],daemon=True)
        _ACTIVE[jid]=t;t.start()
    return initial

class TrainingCancelled(Exception):pass

def list_jobs(s3,bucket):
    names=[];token=None
    while True:
        args={'Bucket':bucket,'Prefix':PREFIX,'MaxKeys':1000}
        if token:args['ContinuationToken']=token
        r=s3.list_objects_v2(**args)
        for obj in r.get('Contents',[]):
            k=obj['Key']
            if k.endswith('/status.json'):
                jid=k[len(PREFIX):-len('/status.json')]
                if cohort.HEX.fullmatch(jid):names.append(jid)
        if not r.get('IsTruncated'):break
        token=r.get('NextContinuationToken')
        if not token:raise RuntimeError('Incomplete S3 listing')
    return sorted(set(names),reverse=True)

def monitored(s3,bucket,jid):
    state=get(s3,bucket,jid)
    # A different HF replica cannot inspect this process's worker registry.
    # Never mutate persisted status solely because a local thread is absent.
    if state['state'] in ('RUNNING','QUEUED'):
        with _LOCK:
            local=jid in _ACTIVE
            live=local and _ACTIVE[jid].is_alive()
        if not local:
            return {**state,'worker_observed_locally':None,
                    'monitor_warning':'Worker may run on another replica or may have been interrupted.'}
        if not live:
            return {**state,'worker_observed_locally':False,
                    'monitor_warning':'Local worker ended; persisted status may be stale.'}
    return state

# Release A.1: read-only interrupted run discovery.
def _read_json(s3,bucket,key):
    return json.loads(cohort.get(s3,bucket,key))

def _optional_json(s3,bucket,key):
    try:return _read_json(s3,bucket,key)
    except ClientError as exc:
        if exc.response.get('Error',{}).get('Code') in ('NoSuchKey','404','NotFound'):return None
        raise

def _keys(s3,bucket,prefix):
    token=None
    while True:
        kw={'Bucket':bucket,'Prefix':prefix,'MaxKeys':1000}
        if token:kw['ContinuationToken']=token
        page=s3.list_objects_v2(**kw)
        for obj in page.get('Contents',[]):yield obj['Key']
        if not page.get('IsTruncated'):break
        token=page.get('NextContinuationToken')
        if not token:raise RuntimeError('Incomplete S3 listing')

def recovery_inventory(s3,bucket):
    """Advisory inventory only. Resumption always rechecks the evidence and lease."""
    from . import pprint_fold_plan
    from .pprint_resume import _read as verified_read
    out=[]
    for path in _keys(s3,bucket,cohort.RUNS):
        if not path.endswith('/run_started.json'):continue
        rid=path[len(cohort.RUNS):-len('/run_started.json')]
        if not cohort.HEX.fullmatch(rid):continue
        base=cohort.RUNS+rid+'/'
        try:
            started=_read_json(s3,bucket,path)
            if started.get('status')!='RUNNING_DEVELOPMENT' or started.get('max_folds') is not None:continue
            if _optional_json(s3,bucket,base+'COMMIT.json') is not None:continue
            cid=started.get('cohort_id')
            if not isinstance(cid,str) or not cohort.HEX.fullmatch(cid):continue
            plan_bytes=cohort.get(s3,bucket,base+'fold_plan.json')
            plan=json.loads(plan_bytes)
            if started.get('fold_plan_sha256')!=plan.get('sha256'):raise ValueError('Fold plan identity mismatch')
            definition,_,_,_=cohort.load(s3,bucket,cid)
            mode=plan.get('mode','logo')
            total=10 if mode=='grouped10' else int(definition['source_groups'])
            # Evidence is fully verified again inside train_oof; here only read commit identities.
            committed=[]
            for fold in range(1,total+1):
                c=_optional_json(s3,bucket,base+f'fold_evidence/fold{fold}_COMMIT.json')
                if c is None:continue
                if c.get('run_id')!=rid or c.get('cohort_id')!=cid or c.get('fold')!=fold or c.get('fold_plan_sha256')!=plan['sha256']:
                    raise ValueError('Fold commit identity mismatch')
                committed.append(fold)
            # Fail closed for gaps: the resume service itself verifies every committed fold.
            lease=_optional_json(s3,bucket,PREFIX+'leases/'+cid+'.json')
            out.append({'run_id':rid,'cohort_id':cid,'fold_mode':plan.get('mode','logo'),
                        'epochs':started.get('epochs'),'batch':started.get('requested_batch_size'),
                        'folds_total':total,'committed_folds':committed,'completed_folds':len(committed),
                        'next_fold':next((f for f in range(1,total+1) if f not in committed),total+1),
                        'lease_present':lease is not None,'lease_job_id':lease.get('job_id') if isinstance(lease,dict) else None,
                        'can_request_resume':lease is None and bool(committed),
                        'status':'LOCKED_CHECK_WORKER' if lease else ('RECOVERY_AVAILABLE' if committed else 'NO_COMMITTED_FOLDS')})
        except Exception as exc:
            out.append({'run_id':rid,'status':'EVIDENCE_REVIEW_REQUIRED','error':str(exc),'can_request_resume':False})
    return sorted(out,key=lambda x:x['run_id'])
