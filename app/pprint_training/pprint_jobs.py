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
