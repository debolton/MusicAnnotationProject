"""Unified p_print service: inspect, smoke, cohort and OOF training.
Same existing S3 bucket; frozen V8.9 remains untouched.
"""
import hashlib, io, json, uuid, os
from .pprint_gpu_lane import gpu_lane
from .pprint_channel_cache import ChannelProvider
from .pprint_run_tensor_cache import RunTensorCache, InsufficientDisk
from . import pprint_prepare
from datetime import datetime, timezone
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.isotonic import IsotonicRegression
from . import pprint_cohorts as cohort
from .pprint_trainer import CHANNELS, TopologyCNN, patches, smoke, train_fold, predict, save_model, padded

DATASETS=cohort.DATASETS
RUNS=cohort.RUNS
COHORTS=cohort.COHORTS

def sha(data):return hashlib.sha256(data).hexdigest()
def read(s3,bucket,key,expected=None):return cohort.get(s3,bucket,key,expected)
def dataset_info(s3,bucket,dataset_id):
    r=cohort.committed(s3,bucket,dataset_id)
    return DATASETS+dataset_id+'/',r['files'],r['manifest'],None,r['stable']
def inspect(s3,bucket,dataset_id):
    prefix,files,manifest,lock,stable=dataset_info(s3,bucket,dataset_id)
    classes=sorted(int(x) for x in stable.label.unique());groups=stable.source_group.nunique()
    return {'dataset_id':dataset_id,'pages':int(stable.page.nunique()),'source_groups':int(groups),
            'stable_samples':len(stable),'classes':classes,'smoke_test_allowed':classes==[0,1],
            'oof_data_prerequisites_met':groups>=3 and classes==[0,1],
            'oof_training_allowed':False,'oof_status':'COHORT_REQUIRED',
            'training_authorised':False}

def smoke_run(s3,bucket,dataset_id):
    prefix,files,manifest,lock,stable=dataset_info(s3,bucket,dataset_id)
    selected=None;page=None
    for candidate,q in stable.groupby('page',sort=True):
        if set(q.label.unique())=={0,1}:
            page=candidate;selected=pd.concat([g.head(16) for _,g in q.groupby('label',sort=True)],ignore_index=True);break
    if selected is None:raise ValueError('No page contains both supervised classes')
    name=f'observable_channel_cache/{page}/observable_channels.npz'
    raw=read(s3,bucket,prefix+name,files[name])
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        if set(z.files)!=set(CHANNELS):raise ValueError('Channel schema mismatch')
        arrays={k:z[k] for k in CHANNELS}
    checkpoint,diag=smoke(arrays,selected)
    run_id=sha((dataset_id+uuid.uuid4().hex).encode());base=RUNS+run_id+'/'
    record={'schema':'pprint-technical-smoke-v1','dataset_id':dataset_id,'run_id':run_id,
            'page':page,'created_utc':datetime.now(timezone.utc).isoformat(),
            'checkpoint_sha256':sha(checkpoint),'diagnostics':diag,'status':'SMOKE_TEST_ONLY',
            'oof_training':False,'calibration_performed':False,'training_authorised':False,
            'model_promotion_authorised':False}
    artifacts={'models/smoke_checkpoint.pt':checkpoint,'training_manifest.json':json.dumps(record,indent=2).encode()}
    for name,data in artifacts.items():s3.put_object(Bucket=bucket,Key=base+name,Body=data)
    s3.put_object(Bucket=bucket,Key=base+'COMMIT.json',Body=json.dumps({'schema':'pprint-smoke-commit-v1','files':{k:sha(v) for k,v in artifacts.items()},'training_authorised':False}).encode())
    return record

def runs(s3,bucket):
    ids=[];token=None
    while True:
        kw={'Bucket':bucket,'Prefix':RUNS,'MaxKeys':1000}
        if token:kw['ContinuationToken']=token
        r=s3.list_objects_v2(**kw)
        for obj in r.get('Contents',[]):
            key=obj['Key']
            if key.endswith('/COMMIT.json'):
                identity=key[len(RUNS):-len('/COMMIT.json')]
                if len(identity)==64 and all(c in '0123456789abcdef' for c in identity):ids.append(identity)
        if not r.get('IsTruncated'):break
        token=r.get('NextContinuationToken')
        if not token:raise RuntimeError('Incomplete S3 listing')
    return sorted(set(ids))

def create_cohort(s3,bucket,dataset_ids):return cohort.create(s3,bucket,dataset_ids)

def inspect_cohort(s3,bucket,cohort_id):
    definition,releases,stable,eligible=cohort.load(s3,bucket,cohort_id)
    return {'cohort_id':cohort_id,'dataset_ids':[r['dataset_id'] for r in releases],
            'pages':definition['pages'],'source_groups':definition['source_groups'],
            'stable_samples':len(stable),'eligible_pixels':len(eligible),
            'trainable':stable.source_group.nunique()>=3 and set(stable.label.unique())=={0,1},
            'training_authorised':False}

def train_oof(s3,bucket,cohort_id,epochs=12,batch=512,progress=None,should_cancel=None,job_id=None,max_folds=None,resume_run_id=None,fold_mode="c1_grouped10"):
    from .pprint_jobs import TrainingCancelled
    def check_cancel():
        if should_cancel and should_cancel():raise TrainingCancelled('User requested cancellation')
    def report(**fields):
        if progress:progress(**fields)
    if max_folds not in (None, 1): raise ValueError('Only one-fold development tests are supported')
    if fold_mode not in ('logo','grouped10','c1_grouped10'): raise ValueError('Invalid fold mode')
    if resume_run_id is not None: raise RuntimeError('Resume requires the verified fold-evidence training implementation; no run was changed')
    check_cancel()
    if not pprint_prepare.ready(s3,bucket,cohort_id).get('ready'):raise RuntimeError('CPU preparation is not READY for this cohort')
    if not torch.cuda.is_available():raise RuntimeError('Full OOF training requires a CUDA GPU')
    if not 1<=epochs<=12 or not 16<=batch<=512:raise ValueError('Unapproved training settings')
    definition,releases,stable,eligible=cohort.load(s3,bucket,cohort_id)
    stable=stable.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
    eligible=eligible.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
    if stable.source_group.nunique()<3:raise ValueError('Three independent groups required')
    lookup={r['dataset_id']:r for r in releases}
    @lru_cache(maxsize=2)
    def provider(ds,page):
        name=f'observable_channel_cache/{page}/observable_channels.npz';r=lookup[ds]
        raw=read(s3,bucket,DATASETS+ds+'/'+name,r['files'][name])
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            if set(z.files)!=set(CHANNELS):raise ValueError('Channel schema mismatch')
            arrays={k:z[k] for k in CHANNELS}
        return padded(arrays)
    from . import pprint_fold_plan
    foldmap, fold_plan = pprint_fold_plan.build(stable, mode=fold_mode)
    stable['fold']=stable.source_group.map(foldmap)
    eligible['fold']=eligible.source_group.map(foldmap)
    raw_stable=np.full(len(stable),np.nan);raw_eligible=np.full(len(eligible),np.nan)
    run_id=sha((cohort_id+uuid.uuid4().hex).encode());prefix=RUNS+run_id+'/'
    inventory={}
    def put(name,data):
        if not isinstance(data,bytes):data=json.dumps(data,indent=2).encode()
        s3.put_object(Bucket=bucket,Key=prefix+name,Body=data)
        inventory[name]=sha(data)
    put('run_started.json',{'cohort_id':cohort_id,'status':'RUNNING_DEVELOPMENT','training_authorised':False,'fold_plan_sha256':fold_plan['sha256'],'fold_mode':fold_mode})
    put('fold_plan.json',fold_plan)
    total_folds=len(foldmap)
    if max_folds is None and total_folds != 10: raise ValueError('Pooled threshold selection requires exactly ten source-group folds')
    if max_folds == 1: raise RuntimeError('One-fold test requires separate development evidence handling; no GPU work started')

    cache_enabled = os.getenv("PPRINT_CACHE_ENABLED", "0") == "1"
    cache_upload = os.getenv("PPRINT_CACHE_UPLOAD", "0") == "1"
    
    cache_counts = {
        "local_hit": 0,
        "remote_hit": 0,
        "built": 0,
    }
    
    def cache_event(status, count):
        cache_counts[status] += int(count)

    if cache_enabled:
        report(stage='building_cache',phase='building_cache',cache_stats=dict(cache_counts))
        cached_provider=ChannelProvider(provider,stable,eligible,
            progress=lambda status,n,size: (cache_event(status,n), report(stage='staging_page_channels',phase='staging_page_channels',cache_stats=dict(cache_counts),cache_bytes=size)),cancel=should_cancel,upload=False)
        report(stage='cache_ready',phase='cache_ready',cache_stats=dict(cache_counts))
    else:
        cached_provider=provider

    tensor_cache=None
    training_provider=cached_provider
    if os.getenv('PPRINT_TENSOR_CACHE','1')=='1':
        try:
            report(stage='building_training_tensors',phase='building_training_tensors',tensor_completed=0)
            tensor_cache=RunTensorCache(cached_provider,stable,eligible,patches,cancel=should_cancel,
                progress=lambda done,total,required: report(stage='building_training_tensors',phase='building_training_tensors',tensor_completed=done,tensor_total=total,tensor_bytes_required=required))
            training_provider=tensor_cache
            report(stage='training_tensors_ready',phase='training_tensors_ready',tensor_total=tensor_cache.total_patches,tensor_build_seconds=tensor_cache.build_seconds,tensor_bytes_required=tensor_cache.required_bytes)
        except InsufficientDisk as e:
            report(stage='tensor_cache_disk_fallback',phase='tensor_cache_disk_fallback',tensor_cache_warning=str(e))
    try:
        for fold in sorted(stable.fold.unique()):
            check_cancel()
            report(stage='preparing_fold',phase='preparing_fold',fold=int(fold),folds_total=total_folds,epoch=0,epochs_total=epochs,progress_percent=int(75*(fold-1)/total_folds))
            tr=stable[stable.fold!=fold];te=stable[stable.fold==fold];allheld=eligible[eligible.fold==fold]
            if set(tr.label.unique())!={0,1}:raise ValueError('Training fold lacks class')
            def on_epoch(epoch,loss):
                check_cancel()
                report(cache_stats=dict(cache_counts),stage='epoch_complete',phase='epoch_complete',fold=int(fold),epoch=int(epoch),epoch_completed=int(epoch),latest_loss=float(loss),progress_percent=int(75*((fold-1)+epoch/epochs)/total_folds))
            def on_batch(epoch,done,total,phase):
                check_cancel()
                report(stage=phase,phase=phase,fold=int(fold),epoch=int(epoch),
                       epoch_completed=int(epoch-1),batch_completed=int(done),batches_total=int(total),
                       progress_percent=int(75*((fold-1)+(epoch-1+done/max(total,1))/epochs)/total_folds))
            model,history=train_fold(tr,training_provider,'cuda',epochs,batch,on_epoch=on_epoch,on_batch=on_batch,gpu_guard=lambda:gpu_lane(cancelled=should_cancel),cache_enabled=False,cache_upload=False,cache_event=None)
            check_cancel()
            report(cache_stats=dict(cache_counts),stage='scoring_heldout',phase='scoring_heldout',fold=int(fold),epoch=epochs,batch_completed=0,batches_total=0)
            raw_stable[te.index]=predict(model,te,training_provider,'cuda',batch,gpu_guard=lambda:gpu_lane(cancelled=should_cancel),cache_enabled=False,cache_upload=False,cache_event=None)
            check_cancel()
            raw_eligible[allheld.index]=predict(model,allheld,training_provider,'cuda',batch,gpu_guard=lambda:gpu_lane(cancelled=should_cancel),cache_enabled=False,cache_upload=False,cache_event=None)
            put(f'models/fold{fold}.pt',save_model(model))
            put(f'history/fold{fold}.csv',pd.DataFrame(history).to_csv(index=False).encode())
            del model;torch.cuda.empty_cache()
        if not np.isfinite(raw_stable).all() or not np.isfinite(raw_eligible).all():raise RuntimeError('Incomplete OOF scores')
        check_cancel()
        report(cache_stats=dict(cache_counts),stage='calibrating',phase='calibrating',progress_percent=80)
        calibrated=np.full(len(eligible),np.nan)
        import joblib
        for fold in sorted(stable.fold.unique()):
            check_cancel()
            tr=stable.fold!=fold;te=eligible.fold==fold
            iso=IsotonicRegression(out_of_bounds='clip').fit(raw_stable[tr],stable.loc[tr,'label'])
            calibrated[te]=iso.predict(raw_eligible[te]);b=io.BytesIO();joblib.dump(iso,b)
            put(f'calibrators/fold{fold}.joblib',b.getvalue())
        if not np.isfinite(calibrated).all():raise RuntimeError('Incomplete calibration')
        check_cancel()
        report(stage='publishing',progress_percent=95)
        # Single post-fold selection on labelled stable OOF predictions only.
        # Stable predictions are calibrated by models fitted without their fold.
        from .pprint_threshold import select_threshold
        stable_calibrated=np.full(len(stable),np.nan)
        for fold in sorted(stable.fold.unique()):
            check_cancel()
            tr=stable.fold!=fold;te=stable.fold==fold
            iso=IsotonicRegression(out_of_bounds='clip').fit(raw_stable[tr],stable.loc[tr,'label'])
            stable_calibrated[te]=iso.predict(raw_stable[te])
        if not np.isfinite(stable_calibrated).all(): raise RuntimeError('Incomplete stable calibrated OOF')
        stable_oof=stable[['fold','source_group','label']].copy()
        stable_oof['p_print']=stable_calibrated
        threshold_result=select_threshold(stable_oof)
        threshold_result.update(run_id=run_id, cohort_id=cohort_id)
        put('threshold/pooled_oof_selection.json',threshold_result)
        eligible['raw_print']=raw_eligible;eligible['p_print']=calibrated
        # Diagnostic probabilities only: no unsafe claim of registered policy equivalence.
        eligible['decision']='UNCERTAIN'
        eligible.loc[calibrated>=.995,'decision']='PRINT_CANDIDATE'
        buffer=io.BytesIO();eligible.to_parquet(buffer,index=False);put('tables/oof_predictions.parquet',buffer.getvalue())
        summary={'schema':'pprint-oof-development-v1','run_id':run_id,'cohort_id':cohort_id,
                 'folds':len(foldmap),'eligible':len(eligible),'status':'DEVELOPMENT_OOF_SCORED',
                 'policy_replay':'NOT_VALIDATED','catastrophic_safety':'NOT_TESTED',
                 'independent_validation':'NOT_TESTED','training_authorised':False,
                 'model_promotion_authorised':False,
                 'pooled_oof_threshold':threshold_result}
        put('development_summary.json',summary)
        check_cancel()
        s3.put_object(Bucket=bucket,Key=prefix+'COMMIT.json',Body=json.dumps({'schema':'pprint-development-run-v1','files':inventory,'training_authorised':False}).encode())
        return summary

    finally:
        if tensor_cache is not None:tensor_cache.close()
