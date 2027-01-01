"""In-process background jobs with S3 progress and cooperative cancellation.
Like p_remove, worker exclusion is local to this Space process.
"""
from __future__ import annotations
import json, threading, uuid, time, os, re
from botocore.exceptions import ClientError
from app.training_status import StatusUploader
from . import pprint_cohorts as cohort

PREFIX='music_annotation_evidence/v89_p_print/jobs/'
TERMINAL={'COMPLETED','FAILED','CANCELLED','INTERRUPTED'}
_LOCK=threading.Lock()
_ACTIVE={}
_STATUS_ERROR_LOCK=threading.Lock()
_STATUS_ERRORS={}

from app.common import utc_now as utc
def key(jid,name):return PREFIX+jid+'/'+name
def put(s3,bucket,jid,state):
    state={**state,'updated_utc':utc()}
    s3.put_object(Bucket=bucket,Key=key(jid,'status.json'),Body=json.dumps(state,sort_keys=True).encode(),ContentType='application/json')
    return state
def get(s3,bucket,jid):
    if not cohort.HEX.fullmatch(jid):raise ValueError('Invalid job ID')
    state=json.loads(cohort.get(s3,bucket,key(jid,'status.json')))
    with _STATUS_ERROR_LOCK:
        if jid in _STATUS_ERRORS:state['status_upload_error']=_STATUS_ERRORS[jid]
    return state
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

def start(s3,bucket,cohort_id,runner,epochs=12,batch=32,max_folds=None,resume_run_id=None,fold_mode='c1_grouped10',defer_cohort_check=False,job_kind='oof'):
    if not cohort.HEX.fullmatch(cohort_id):raise ValueError('Invalid cohort ID')
    if job_kind not in ('oof','combined'):raise ValueError('Invalid job kind')
    # Validate cohort before scheduling; Doyen's one group is blocked.
    definition={'source_groups':0} if defer_cohort_check and resume_run_id else cohort.load(s3,bucket,cohort_id)[0]
    if 'source_group_intended_uses' in definition:
        cohort.assert_training_purposes(definition)
    if fold_mode not in ('logo','grouped10','c1_grouped10'):raise ValueError('Invalid fold mode')
    if resume_run_id and not cohort.HEX.fullmatch(resume_run_id):raise ValueError('Invalid resume run')
    jid=uuid.uuid4().hex+uuid.uuid4().hex
    profile_name, fixed_batch = training_profile(batch,epochs)
    if max_folds not in (None,1):raise ValueError("Only one-fold development tests are supported")
    initial={'job_id':jid,'cohort_id':cohort_id,'job_kind':job_kind,'state':'QUEUED','stage':'queued',
             'progress_percent':0,'fold':0,'folds_total':(10 if fold_mode in ('grouped10','c1_grouped10') else definition['source_groups']),
             'epoch':0,'epochs_total':epochs,'cancel_requested':False,
             'run_id':resume_run_id,'resume_run_id':resume_run_id,'fold_mode':fold_mode,'error':None,'training_profile':profile_name,'fixed_batch':fixed_batch,'requested_batch_size':int(batch),'development_test':max_folds==1,'max_folds':max_folds,'started_utc':utc(),'worker_generation':uuid.uuid4().hex}
    # An in-process job is not durable across Space restarts. State persists to S3.
    with _LOCK:
        active=[x for x,t in _ACTIVE.items() if t.is_alive()]
        if active:raise RuntimeError('A training job is already active in this Space process')
        put(s3,bucket,jid,initial)
        def worker():
            current=dict(initial)
            last_write=0.0
            last_cancel_check=0.0
            cancel_cached=False
            def status_error(exc):
                with _STATUS_ERROR_LOCK:
                    if exc is None:_STATUS_ERRORS.pop(jid,None)
                    else:_STATUS_ERRORS[jid]=f'{type(exc).__name__}: {exc}'
            uploader=StatusUploader(lambda state:put(s3,bucket,jid,state),status_error,
                                    f'Failed to upload p_print training status for {jid}')
            def should_cancel_cached():
                nonlocal last_cancel_check,cancel_cached
                now=time.monotonic()
                if not cancel_cached and (last_cancel_check==0.0 or now-last_cancel_check>=0.5):
                    cancel_cached=cancelled(s3,bucket,jid)
                    last_cancel_check=now
                return cancel_cached
            def report(**fields):
                nonlocal last_write
                current.update(fields)
                now=time.monotonic()
                force=(fields.get('state') in TERMINAL or
                       fields.get('stage') in ('epoch_complete','completed_development_test',
                                                'completed','failed','cancelled','scoring_heldout',
                                                'verified_fold_reused','preparing_fold') or
                       'training_timing_last_epoch' in fields or
                       'last_fold_evidence_saved' in fields or
                       'staging_page' in fields or
                       'run_id' in fields)
                if force or last_write==0.0 or now-last_write>=5.0:
                    uploader.submit(current)
                    last_write=time.monotonic()
            try:
                report(state='RUNNING',stage='loading_cohort')
                result=runner(s3,bucket,cohort_id,epochs=epochs,batch=batch,
                              progress=report,should_cancel=should_cancel_cached,job_id=jid,max_folds=max_folds,resume_run_id=resume_run_id,fold_mode=fold_mode)
                if should_cancel_cached():
                    report(state='CANCELLED',stage='cancelled',cancel_requested=True)
                elif max_folds==1:
                    report(state='COMPLETED',stage='completed_development_test',development_result='COMPLETED_DEVELOPMENT_TEST',progress_percent=100,
                           run_id=result.get('run_id'))
                else:
                    completed={'state':'COMPLETED','stage':'completed','phase':'completed',
                               'progress_percent':100,
                               'run_id':result.get('final_run_id',result.get('run_id'))}
                    for name in ('oof_run_id','final_run_id','oof_status','final_status'):
                        if name in result:completed[name]=result[name]
                    report(**completed)
            except TrainingCancelled:
                report(state='CANCELLED',stage='cancelled',cancel_requested=True)
            except Exception as exc:
                report(state='FAILED',stage='failed',error=f'{type(exc).__name__}: {exc}')
            finally:
                try:
                    uploader.close(current)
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
    if state['state'] in ('RUNNING','QUEUED'):
        with _LOCK:
            local=jid in _ACTIVE
            live=local and _ACTIVE[jid].is_alive()
        if not live:
            return {**state,'state':'INTERRUPTED','stage':'recoverable',
                    'worker_observed_locally':False}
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

def _workflow_final(s3,bucket,run_id,cohort_id,workflow,epochs,batch):
    from . import pprint_final_training as final
    for path in _keys(s3,bucket,final.FINAL_RUNS):
        if not path.endswith('/COMMIT.json'):continue
        final_id=path[len(final.FINAL_RUNS):-len('/COMMIT.json')]
        if not cohort.HEX.fullmatch(final_id):continue
        summary=final.inspect_run(s3,bucket,final_id)
        if (summary.get('development_run_id')==run_id
                and summary.get('development_cohort_id')==cohort_id
                and summary.get('auxiliary_cohort_id')==workflow.get('auxiliary_cohort_id')
                and summary.get('epochs')==epochs and summary.get('batch')==batch
                and sorted(summary.get('calibration_groups',[]))==sorted(workflow.get('calibration_groups',[]))
                and sorted(summary.get('threshold_groups',[]))==sorted(workflow.get('threshold_groups',[]))):
            return summary
    return None

def recovery_inventory(s3,bucket):
    """Discover incomplete runs; resumption rechecks their evidence."""
    out=[]
    with _LOCK:
        active=any(t.is_alive() for t in _ACTIVE.values())
    for path in _keys(s3,bucket,cohort.RUNS):
        if not path.endswith('/run_started.json'):continue
        rid=path[len(cohort.RUNS):-len('/run_started.json')]
        if not cohort.HEX.fullmatch(rid):continue
        base=cohort.RUNS+rid+'/'
        try:
            started=_read_json(s3,bucket,path)
            if started.get('status')!='RUNNING_DEVELOPMENT' or started.get('max_folds') is not None:continue
            cid=started.get('cohort_id')
            if not isinstance(cid,str) or not cohort.HEX.fullmatch(cid):continue
            completed=_optional_json(s3,bucket,base+'COMMIT.json') is not None
            workflow=started.get('workflow')
            if completed:
                if workflow is None:continue
                if not isinstance(workflow,dict):raise ValueError('Saved combined workflow metadata is invalid')
                if _workflow_final(s3,bucket,rid,cid,workflow,started.get('epochs'),
                                   started.get('requested_batch_size')):continue
            plan_bytes=cohort.get(s3,bucket,base+'fold_plan.json')
            plan=json.loads(plan_bytes)
            if started.get('fold_plan_sha256')!=plan.get('sha256'):raise ValueError('Fold plan identity mismatch')
            definition,_,_,_=cohort.load(s3,bucket,cid)
            mode=plan.get('mode','logo')
            total=10 if mode in ('grouped10','c1_grouped10') else int(definition['source_groups'])
            # Evidence is fully verified again inside train_oof; here only read commit identities.
            committed=[]
            for fold in range(1,total+1):
                c=_optional_json(s3,bucket,base+f'fold_evidence/fold{fold}_COMMIT.json')
                if c is None:continue
                if c.get('run_id')!=rid or c.get('cohort_id')!=cid or c.get('fold')!=fold or c.get('fold_plan_sha256')!=plan['sha256']:
                    raise ValueError('Fold commit identity mismatch')
                committed.append(fold)
            out.append({'run_id':rid,'cohort_id':cid,'fold_mode':plan.get('mode','logo'),
                        'epochs':started.get('epochs'),'batch':started.get('requested_batch_size'),
                        'folds_total':total,'committed_folds':committed,'completed_folds':len(committed),
                        'next_fold':next((f for f in range(1,total+1) if f not in committed),total+1),
                        'oof_completed':completed,
                        'can_request_resume':not active,
                        'status':'RUNNING' if active else ('FINAL_MODEL_INCOMPLETE' if completed else 'INTERRUPTED')})
        except Exception as exc:
            out.append({'run_id':rid,'status':'EVIDENCE_REVIEW_REQUIRED','error':str(exc),'can_request_resume':False})
    return sorted(out,key=lambda x:x['run_id'])


def delete_empty_run(s3,bucket,run_id,confirmation):
    """Delete an uncommitted partial run after verifying every object belongs to its training record."""
    if not cohort.HEX.fullmatch(run_id) or confirmation != run_id:
        raise ValueError('Full run ID confirmation required')
    base=cohort.RUNS+run_id+'/'
    with _LOCK:
        keys=list(_keys(s3,bucket,base))
        if not keys:raise ValueError('Run no longer exists')
        if len(keys)>1000:raise ValueError('Too many run objects; manual evidence review required')
        if any(k==base+'COMMIT.json' for k in keys):
            raise ValueError('Completed runs cannot be deleted')
        allowed_roots={'run_started.json','fold_plan.json','development_summary.json'}
        known=all(
            k[len(base):] in allowed_roots
            or re.fullmatch(r'(?:models/fold\d+\.pt|history/fold\d+\.csv|'
                            r'calibrators/fold\d+(?:_diagnostics)?\.(?:joblib|json)|'
                            r'fold_evidence/fold\d+_(?:COMMIT|stable|eligible|calibration)\.(?:json|parquet)|'
                            r'fold_evidence/fold\d+_provenance\.json|'
                            r'tables/oof_predictions\.parquet|threshold/pooled_oof_selection\.json)',
                            k[len(base):]) is not None
            for k in keys
        )
        if not known:
            raise ValueError('Unknown run evidence present; deletion prohibited')
        started=_optional_json(s3,bucket,base+'run_started.json')
        if started is not None:
            cid=started.get('cohort_id')
            if not isinstance(cid,str) or not cohort.HEX.fullmatch(cid):
                raise ValueError('Cannot establish cohort identity; deletion prohibited')
        else:
            raise ValueError('Run identity missing; deletion prohibited')
        if any(t.is_alive() for t in _ACTIVE.values()):
            raise ValueError('A training job is active in this process')
        # Audit before mutation; immutable tombstone is outside the run prefix.
        audit=PREFIX+'deletion_audit/'+run_id+'/'+uuid.uuid4().hex+'.json'
        s3.put_object(Bucket=bucket,Key=audit,Body=json.dumps({'run_id':run_id,'keys':keys,'deleted_utc':utc(),'schema':'pprint-partial-run-deletion-v1'},sort_keys=True).encode(),IfNoneMatch='*')
        if set(_keys(s3,bucket,base))!=set(keys):
            raise ValueError('Run changed during deletion; stopped')
        response=s3.delete_objects(Bucket=bucket,Delete={'Objects':[{'Key':k} for k in keys],'Quiet':False})
        if response.get('Errors'):raise RuntimeError('S3 deletion errors: '+str(response['Errors']))
        return {'deleted':True,'run_id':run_id,'objects':len(keys)}


def resume_metadata(s3,bucket,run_id):
    if not cohort.HEX.fullmatch(run_id):raise ValueError('Invalid run ID')
    base=cohort.RUNS+run_id+'/'
    started=_read_json(s3,bucket,base+'run_started.json')
    plan=_read_json(s3,bucket,base+'fold_plan.json')
    cid=started.get('cohort_id')
    if not isinstance(cid,str) or not cohort.HEX.fullmatch(cid):raise ValueError('Invalid saved cohort')
    if started.get('status')!='RUNNING_DEVELOPMENT' or started.get('max_folds') is not None:raise ValueError('Not a resumable full run')
    if started.get('fold_plan_sha256')!=plan.get('sha256'):raise ValueError('Fold plan mismatch')
    mode=plan.get('mode','logo')
    if mode not in ('logo','grouped10','c1_grouped10'):raise ValueError('Unknown fold mode')
    epochs=int(started['epochs']);batch=int(started['requested_batch_size'])
    training_profile(batch,epochs)
    completed=_optional_json(s3,bucket,base+'COMMIT.json') is not None
    workflow=started.get('workflow')
    if completed:
        if not isinstance(workflow,dict):raise ValueError('Run already committed')
        if _workflow_final(s3,bucket,run_id,cid,workflow,epochs,batch):raise ValueError('Combined run already completed')
    return {'cohort_id':cid,'fold_mode':mode,'epochs':epochs,'batch':batch,
            'workflow':workflow,'oof_completed':completed}
