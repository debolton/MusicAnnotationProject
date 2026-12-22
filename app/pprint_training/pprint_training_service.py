"""Unified p_print service: inspect, smoke, cohort and OOF training.
Same existing S3 bucket; frozen V8.9 remains untouched.
"""
import hashlib, io, json, uuid, os
from .pprint_gpu_lane import gpu_lane
from .pprint_channel_cache import ChannelProvider
from .pprint_streaming_provider import StreamingPageProvider
from . import pprint_prepare
from datetime import datetime, timezone
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from .pprint_fold_plan import build as build_fold_plan
from .pprint_resume import committed_fold
from sklearn.isotonic import IsotonicRegression
from . import pprint_cohorts as cohort
from .pprint_trainer import CHANNELS, TopologyCNN, patches, smoke, train_fold, predict, save_model, padded, choose_fold_batch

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

def train_oof(s3,bucket,cohort_id,epochs=12,batch=32,progress=None,should_cancel=None,job_id=None,max_folds=None,resume_run_id=None,fold_mode="c1_grouped10"):
    from .pprint_jobs import TrainingCancelled
    def check_cancel():
        if should_cancel and should_cancel():raise TrainingCancelled('User requested cancellation')
    def report(**fields):
        if progress:progress(**fields)
    check_cancel()
    if not pprint_prepare.ready(s3,bucket,cohort_id).get('ready'):raise RuntimeError('CPU preparation is not READY for this cohort')
    if not torch.cuda.is_available():raise RuntimeError('Full OOF training requires a CUDA GPU')
    from .pprint_jobs import training_profile
    profile_name, fixed_batch = training_profile(batch,epochs)
    if max_folds not in (None,1):raise ValueError("Only one-fold development tests are supported")
    definition,releases,stable,eligible=cohort.load(s3,bucket,cohort_id)
    stable=stable.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
    eligible=eligible.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
    if stable.source_group.nunique()<3:raise ValueError('Three independent groups required')
    lookup={r['dataset_id']:r for r in releases}
    # Archive identity and SHA-256 come from the committed dataset manifest.
    # The job owns a bounded local disk cache; no full patch tensor is allocated.
    provider=StreamingPageProvider(s3,bucket,DATASETS,lookup,CHANNELS,padded,patches,
                                   job_id=job_id,should_cancel=should_cancel,
                                   progress=lambda **fields: report(**fields))
    foldmap,fold_plan=build_fold_plan(stable,fold_mode)
    stable['fold']=stable.source_group.map(foldmap)
    eligible['fold']=eligible.source_group.map(foldmap)
    raw_stable=np.full(len(stable),np.nan);raw_eligible=np.full(len(eligible),np.nan)
    run_id=resume_run_id or sha((cohort_id+uuid.uuid4().hex).encode());prefix=RUNS+run_id+'/'
    report(run_id=run_id,resume_run_id=resume_run_id,fold_mode=fold_mode)
    inventory={}
    if resume_run_id:
        inventory['run_started.json']=sha(read(s3,bucket,prefix+'run_started.json'))
        inventory['fold_plan.json']=sha(read(s3,bucket,prefix+'fold_plan.json'))
    def put(name,data):
        if not isinstance(data,bytes):data=json.dumps(data,indent=2).encode()
        s3.put_object(Bucket=bucket,Key=prefix+name,Body=data)
        inventory[name]=sha(data)
    if resume_run_id:
        from botocore.exceptions import ClientError
        try:
            s3.head_object(Bucket=bucket,Key=prefix+'COMMIT.json')
        except ClientError as exc:
            if exc.response.get('Error',{}).get('Code') not in ('404','NoSuchKey','NotFound'):raise
        else:raise ValueError('Already completed; cannot resume')
        started=json.loads(read(s3,bucket,prefix+'run_started.json'))
        if (started.get('cohort_id')!=cohort_id or started.get('epochs')!=epochs or started.get('requested_batch_size')!=batch or started.get('training_profile')!=profile_name or started.get('fold_plan_sha256')!=fold_plan['sha256'] or started.get('max_folds')!=max_folds):raise ValueError('Resume configuration mismatch')
    else:
        put('fold_plan.json',fold_plan)
        put('run_started.json',{'fold_plan_sha256':fold_plan['sha256'],'cohort_id':cohort_id,'status':'RUNNING_DEVELOPMENT','training_authorised':False,'training_profile':profile_name,'requested_batch_size':int(batch),'epochs':int(epochs),'fixed_batch':fixed_batch,'max_folds':max_folds,'optimizer':'AdamW','learning_rate':0.001,'weight_decay':0.0001,'seed':42,'sampler':'PageBatchSampler'})
    total_folds=len(set(foldmap.values()))

    cache_counts={'local_hit':0,'remote_hit':0,'built':0}
    training_provider=provider
    report(stage='streaming_training_ready',phase='streaming_training_ready',
           tensor_cache_mode='disabled',tensor_bytes_required=0,
           page_cache_limit_bytes=provider.memory_limit)
    try:
        for fold in sorted(stable.fold.unique()):
            check_cancel()
            report(stage='preparing_fold',phase='preparing_fold',fold=int(fold),folds_total=total_folds,epoch=0,epochs_total=epochs,progress_percent=int(75*(fold-1)/total_folds))
            tr=stable[stable.fold!=fold];te=stable[stable.fold==fold];allheld=eligible[eligible.fold==fold]
            if resume_run_id:
                recovered=committed_fold(s3,bucket,prefix,int(fold),cohort_id,run_id,te,allheld,fold_plan,epochs,profile_name,fixed_batch,int(batch))
                if recovered is not None:
                    raw_stable[te.index],raw_eligible[allheld.index],_,saved=recovered
                    inventory.update(saved)
                    commit_name=f'fold_evidence/fold{fold}_COMMIT.json'
                    inventory[commit_name]=sha(read(s3,bucket,prefix+commit_name))
                    report(last_completed_fold=int(fold),last_fold_evidence_saved=True,stage='verified_fold_reused')
                    continue
            if set(tr.label.unique())!={0,1}:raise ValueError('Training fold lacks class')
            def on_epoch(epoch,loss):
                check_cancel()
                report(cache_stats=dict(cache_counts),stage='epoch_complete',phase='epoch_complete',fold=int(fold),epoch=int(epoch),epoch_completed=int(epoch),latest_loss=float(loss),progress_percent=int(75*((fold-1)+epoch/epochs)/total_folds))
            def on_batch(epoch,done,total,phase):
                check_cancel()
                report(stage=phase,phase=phase,fold=int(fold),epoch=int(epoch),
                       epoch_completed=int(epoch-1),batch_completed=int(done),batches_total=int(total),
                       progress_percent=int(75*((fold-1)+(epoch-1+done/max(total,1))/epochs)/total_folds),
                         memory_cache_bytes=provider.cache_bytes,archive_downloads=provider.downloads)
            if fixed_batch:
                selected_batch,bench=int(batch),[]
                report(selected_batch_size=selected_batch,batch_benchmark=[],training_profile=profile_name,batch_selection='fixed_comparison')
            else:
                selected_batch,bench=choose_fold_batch(tr,training_provider,'cuda',maximum=batch,gpu_guard=lambda:gpu_lane(cancelled=should_cancel),report=lambda **f:report(**f))
            def on_diagnostics(data):
                report(**({"training_tensor_assessment":data} if data.get("phase")=="memory_assessment" else {"training_timing_last_epoch":data}))
            with gpu_lane(cancelled=should_cancel):
                model,history=train_fold(tr,training_provider,'cuda',epochs,selected_batch,on_epoch=on_epoch,on_batch=on_batch,gpu_guard=None,cache_enabled=False,cache_upload=False,cache_event=None,on_diagnostics=on_diagnostics)
            check_cancel()
            report(cache_stats=dict(cache_counts),stage='scoring_heldout',phase='scoring_heldout',fold=int(fold),epoch=epochs,batch_completed=0,batches_total=0)
            with gpu_lane(cancelled=should_cancel):
                raw_stable[te.index]=predict(model,te,training_provider,'cuda',selected_batch,gpu_guard=None,cache_enabled=False,cache_upload=False,cache_event=None)
            check_cancel()
            with gpu_lane(cancelled=should_cancel):
                raw_eligible[allheld.index]=predict(model,allheld,training_provider,'cuda',selected_batch,gpu_guard=None,cache_enabled=False,cache_event=None)
            put(f'models/fold{fold}.pt',save_model(model))
            put(f'history/fold{fold}.csv',pd.DataFrame(history).to_csv(index=False).encode())
            # Persist raw held-out predictions and their row identities before fold commit.
            stable_part=te.copy();stable_part['raw_print']=raw_stable[te.index]
            eligible_part=allheld.copy();eligible_part['raw_print']=raw_eligible[allheld.index]
            if not np.isfinite(stable_part.raw_print).all() or not np.isfinite(eligible_part.raw_print).all():
                raise RuntimeError('Nonfinite fold held-out predictions')
            for kind,table in [('stable',stable_part),('eligible',eligible_part)]:
                b=io.BytesIO();table.to_parquet(b,index=False)
                put(f'fold_evidence/fold{fold}_{kind}.parquet',b.getvalue())
            fold_files=[f'models/fold{fold}.pt',f'history/fold{fold}.csv',
                        f'fold_evidence/fold{fold}_stable.parquet',f'fold_evidence/fold{fold}_eligible.parquet']
            put(f'fold_evidence/fold{fold}_COMMIT.json',{
                'schema':'pprint-fold-evidence-v1','cohort_id':cohort_id,'run_id':run_id,
                'fold':int(fold),'heldout_source_groups':sorted(str(g) for g in te.source_group.unique()),'fold_plan_sha256':fold_plan['sha256'],
                'epochs':int(epochs),'batch_size':int(selected_batch),'training_profile':profile_name,'batch_selection':('fixed' if fixed_batch else 'adaptive'),'optimizer_updates_per_epoch':int(sum((len(g)+selected_batch-1)//selected_batch for _,g in tr.groupby(['dataset_id','page'],sort=False))),
                'stable_rows':int(len(te)),'eligible_rows':int(len(allheld)),
                'files':{name:inventory[name] for name in fold_files},
                'training_authorised':False,'complete_run':False})
            report(last_completed_fold=int(fold),last_fold_evidence_saved=True)

            if max_folds==1:
                check_cancel()
                result={'schema':'pprint-one-fold-development-test-v1','status':'COMPLETED_DEVELOPMENT_TEST',
                        'run_id':run_id,'cohort_id':cohort_id,'training_profile':profile_name,
                        'fold':int(fold),'heldout_source_groups':sorted(str(g) for g in te.source_group.unique()),'fold_plan_sha256':fold_plan['sha256'],
                        'epochs':int(epochs),'batch_size':int(selected_batch),
                        'fold_commit':f'fold_evidence/fold{fold}_COMMIT.json',
                        'training_authorised':False,'model_promotion_authorised':False,
                        'full_oof':False,'calibration_performed':False}
                put('development_test_summary.json',result)
                report(stage='completed_development_test',phase='completed_development_test',last_completed_fold=int(fold))
                return result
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
        eligible['raw_print']=raw_eligible;eligible['p_print']=calibrated
        # Diagnostic probabilities only: no unsafe claim of registered policy equivalence.
        eligible['decision']='UNCERTAIN'
        eligible.loc[calibrated>=.995,'decision']='PRINT_CANDIDATE'
        buffer=io.BytesIO();eligible.to_parquet(buffer,index=False);put('tables/oof_predictions.parquet',buffer.getvalue())
        summary={'schema':'pprint-oof-development-v1','run_id':run_id,'cohort_id':cohort_id,
                 'folds':total_folds,'fold_plan_sha256':fold_plan['sha256'],'eligible':len(eligible),'status':'DEVELOPMENT_OOF_SCORED','training_profile':profile_name,'epochs':int(epochs),'requested_batch_size':int(batch),
                 'policy_replay':'NOT_VALIDATED','catastrophic_safety':'NOT_TESTED',
                 'independent_validation':'NOT_TESTED','training_authorised':False,
                 'model_promotion_authorised':False}
        put('development_summary.json',summary)
        check_cancel()
        s3.put_object(Bucket=bucket,Key=prefix+'COMMIT.json',Body=json.dumps({'schema':'pprint-development-run-v1','files':inventory,'training_authorised':False}).encode())
        return summary

    finally:
        provider.close()
