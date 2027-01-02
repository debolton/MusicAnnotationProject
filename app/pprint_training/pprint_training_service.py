"""Unified p_print service: inspect, smoke, cohort and OOF training.
Same existing S3 bucket; frozen V8.9 remains untouched.
"""
import io, json, os, uuid
from .pprint_gpu_lane import gpu_lane
from .pprint_streaming_provider import StreamingPageProvider
from . import pprint_prepare
from datetime import datetime, timezone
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

from app.common import sha256_bytes as sha
def read(s3,bucket,key,expected=None):return cohort.get(s3,bucket,key,expected)
def dataset_info(s3,bucket,dataset_id):
    r=cohort.committed(s3,bucket,dataset_id)
    return DATASETS+dataset_id+'/',r['files'],r['manifest'],None,r['stable']
def inspect(s3,bucket,dataset_id):
    prefix,files,manifest,lock,stable=dataset_info(s3,bucket,dataset_id)
    classes=sorted(int(x) for x in stable.label.unique());groups=stable.source_group.nunique()
    return {'dataset_id':dataset_id,'pages':int(stable.page.nunique()),'source_groups':int(groups),
            'source_group_names':sorted(stable.source_group.astype(str).unique().tolist()),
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
    trainable=False
    blocked_reason=None
    try:
        cohort.assert_training_purposes(definition)
        from . import pprint_fold_plan
        mapping,_=pprint_fold_plan.build(stable,mode='c1_grouped10')
        pprint_fold_plan.calibration_groups(stable,mapping)
        if not set(eligible.source_group).issubset(mapping):
            raise ValueError('Eligible source group missing from fold plan')
        trainable=True
    except ValueError as exc:
        blocked_reason=str(exc)
    return {'cohort_id':cohort_id,'dataset_ids':[r['dataset_id'] for r in releases],
            'pages':definition['pages'],'source_groups':definition['source_groups'],
            'source_group_names':sorted(eligible.source_group.astype(str).unique().tolist()),
            'source_group_intended_uses':definition['source_group_intended_uses'],
            'stable_samples':len(stable),'eligible_pixels':len(eligible),
            'trainable':trainable,'training_blocked_reason':blocked_reason,
            'training_authorised':False}

def _scored_parquet(frame, scores):
    scored=frame[['dataset_id','page','source_group','y','x','label','fold']].copy()
    scored['raw_print']=np.asarray(scores,dtype=np.float64)
    buffer=io.BytesIO()
    scored.to_parquet(buffer,index=False)
    return buffer.getvalue()


def train_oof(s3,bucket,cohort_id,epochs=12,batch=512,progress=None,should_cancel=None,
              job_id=None,max_folds=None,resume_run_id=None,fold_mode="c1_grouped10",
              workflow=None):
    from .pprint_jobs import TrainingCancelled,training_profile
    def check_cancel():
        if should_cancel and should_cancel():raise TrainingCancelled('User requested cancellation')
    def report(**fields):
        if progress:progress(**fields)
    if max_folds not in (None, 1): raise ValueError('Only one-fold development tests are supported')
    if fold_mode not in ('logo','grouped10','c1_grouped10'): raise ValueError('Invalid fold mode')
    check_cancel()
    if not pprint_prepare.ready(s3,bucket,cohort_id).get('ready'):raise RuntimeError('CPU preparation is not READY for this cohort')
    if not torch.cuda.is_available():raise RuntimeError('Full OOF training requires a CUDA GPU')
    if not 1<=epochs<=12 or not 16<=batch<=512:raise ValueError('Unapproved training settings')
    definition,releases,stable,eligible=cohort.load(s3,bucket,cohort_id)
    cohort.assert_training_purposes(definition)
    stable=stable.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
    eligible=eligible.sort_values(['source_group','dataset_id','page','y','x']).reset_index(drop=True)
    if stable.source_group.nunique()<3:raise ValueError('Three independent groups required')
    lookup={r['dataset_id']:r for r in releases}
    from . import pprint_fold_plan,pprint_resume
    foldmap,fold_plan=pprint_fold_plan.build(stable,mode=fold_mode)
    calibration_groups=pprint_fold_plan.calibration_groups(stable,foldmap)
    stable['fold']=stable.source_group.map(foldmap)
    eligible['fold']=eligible.source_group.map(foldmap)
    if stable.fold.isna().any() or eligible.fold.isna().any():
        raise ValueError('Eligible or stable source group missing from fold plan')
    raw_stable=np.full(len(stable),np.nan)
    raw_eligible=np.full(len(eligible),np.nan)
    calibrated=np.full(len(eligible),np.nan)
    total_folds=len(set(foldmap.values()))
    if max_folds is None and total_folds!=10:raise ValueError('Pooled threshold selection requires exactly ten source-group folds')
    if max_folds==1:raise RuntimeError('One-fold test requires separate development evidence handling; no GPU work started')
    profile_name,fixed_batch=training_profile(batch,epochs)
    if resume_run_id is None:
        run_id=sha((cohort_id+uuid.uuid4().hex).encode())
    else:
        saved_started=json.loads(read(s3,bucket,RUNS+resume_run_id+'/run_started.json'))
        saved_plan=json.loads(read(s3,bucket,RUNS+resume_run_id+'/fold_plan.json'))
        if (saved_started.get('status')!='RUNNING_DEVELOPMENT'
                or saved_started.get('cohort_id')!=cohort_id
                or saved_started.get('fold_mode')!=fold_mode
                or saved_started.get('epochs')!=epochs
                or saved_started.get('requested_batch_size')!=batch
                or saved_started.get('workflow')!=workflow
                or saved_started.get('fold_plan_sha256')!=fold_plan['sha256']
                or saved_plan!=fold_plan):
            raise ValueError('Resume configuration does not match the saved run')
        run_id=resume_run_id
    prefix=RUNS+run_id+'/'
    inventory={}
    def put(name,data):
        if not isinstance(data,bytes):data=json.dumps(data,sort_keys=True,allow_nan=False).encode()
        s3.put_object(Bucket=bucket,Key=prefix+name,Body=data)
        inventory[name]=sha(data)
    if resume_run_id is None:
        put('run_started.json',{'cohort_id':cohort_id,'status':'RUNNING_DEVELOPMENT',
             'training_authorised':False,'fold_plan_sha256':fold_plan['sha256'],'fold_mode':fold_mode,
             'epochs':epochs,'requested_batch_size':batch,'max_folds':None,
             'training_profile':profile_name,'batch_selection':'fixed' if fixed_batch else 'adaptive',
             'workflow':workflow})
        put('fold_plan.json',fold_plan)
    else:
        started_bytes=read(s3,bucket,prefix+'run_started.json')
        plan_bytes=read(s3,bucket,prefix+'fold_plan.json')
        saved_plan=json.loads(plan_bytes)
        if saved_plan!=fold_plan:raise ValueError('Saved fold plan differs from the current verified cohort')
        inventory['run_started.json']=sha(started_bytes)
        inventory['fold_plan.json']=sha(plan_bytes)

    training_provider=StreamingPageProvider(
        s3,bucket,DATASETS,lookup,CHANNELS,padded,patches,job_id=job_id,
        should_cancel=should_cancel,progress=report,
        raw_pages=torch.cuda.is_available() and os.getenv('PPRINT_GPU_PATCHES','1')!='0'
        and os.getenv('PPRINT_GPU_RAW_PAGES','1')!='0')
    try:
        for fold_value in sorted(stable.fold.unique()):
            fold=int(fold_value)
            check_cancel()
            calibration_group=calibration_groups[fold]
            tr=stable[(stable.fold!=fold)&(stable.source_group!=calibration_group)]
            calibration=eligible[(eligible.source_group==calibration_group)&eligible.label.isin([0,1])]
            stable_held=stable[stable.fold==fold]
            allheld=eligible[eligible.fold==fold]
            saved=pprint_resume.committed_fold(
                s3,bucket,prefix,fold,cohort_id,run_id,stable_held,allheld,calibration,
                fold_plan,epochs,profile_name,fixed_batch,batch)
            if saved is not None:
                stable_scores,eligible_scores,calibration_scores,_,files=saved
                raw_stable[stable_held.index]=stable_scores
                raw_eligible[allheld.index]=eligible_scores
                calibrator=IsotonicRegression(out_of_bounds='clip').fit(
                    calibration_scores,calibration.label.to_numpy())
                calibrated[allheld.index]=calibrator.predict(eligible_scores)
                inventory.update(files)
                commit_key=f'fold_evidence/fold{fold}_COMMIT.json'
                inventory[commit_key]=sha(read(s3,bucket,prefix+commit_key))
                report(stage='verified_fold_reused',phase='verified_fold_reused',fold=fold,
                       folds_total=total_folds,epoch=epochs,epochs_total=epochs,
                       progress_percent=int(75*fold/total_folds),last_fold_evidence_saved=fold)
                continue
            report(stage='preparing_fold',phase='preparing_fold',fold=fold,folds_total=total_folds,
                   epoch=0,epochs_total=epochs,latest_loss=None,loss_is_live=False,
                   progress_percent=int(75*(fold-1)/total_folds))
            if set(tr.label.unique())!={0,1}:raise ValueError('Training fold lacks class')
            if set(calibration.label.unique())!={0,1}:raise ValueError('Calibration group lacks class')
            def on_epoch(epoch,loss):
                check_cancel()
                report(stage='epoch_complete',phase='epoch_complete',fold=fold,epoch=int(epoch),
                       epoch_completed=int(epoch),latest_loss=float(loss),loss_is_live=False,
                       progress_percent=int(75*((fold-1)+epoch/epochs)/total_folds))
            def on_batch(epoch,done,total,phase):
                check_cancel()
                report(stage=phase,phase=phase,fold=fold,epoch=int(epoch),
                       epoch_completed=int(epoch-1),batch_completed=int(done),batches_total=int(total),
                       **({'loss_is_live':False} if done==0 else {}),
                       progress_percent=int(75*((fold-1)+(epoch-1+done/max(total,1))/epochs)/total_folds))
            def on_diagnostics(diagnostic):
                if diagnostic.get('phase') != 'epoch_profile':return
                from app import training_timing
                event={'training_phase':'oof','run_id':run_id,'fold':fold,**diagnostic}
                if job_id:
                    event=training_timing.write(s3,bucket,'music_annotation_evidence/v89_p_print/jobs/'+job_id+'/timings/',event)
                report(training_timing_last_epoch=event)
            model,history=train_fold(
                tr,training_provider,'cuda',epochs,batch,on_epoch=on_epoch,on_batch=on_batch,
                gpu_guard=lambda:gpu_lane(cancelled=should_cancel),cache_enabled=False,
                cache_upload=False,cache_event=None,on_diagnostics=on_diagnostics)
            check_cancel()
            report(stage='scoring_heldout',phase='scoring_heldout',fold=fold,epoch=epochs,
                   batch_completed=0,batches_total=0)
            raw_calibration=predict(
                model,calibration,training_provider,'cuda',batch,
                gpu_guard=lambda:gpu_lane(cancelled=should_cancel),cache_enabled=False,
                cache_upload=False,cache_event=None)
            check_cancel()
            raw_stable[stable_held.index]=predict(
                model,stable_held,training_provider,'cuda',batch,
                gpu_guard=lambda:gpu_lane(cancelled=should_cancel),cache_enabled=False,
                cache_upload=False,cache_event=None)
            raw_eligible[allheld.index]=predict(
                model,allheld,training_provider,'cuda',batch,
                gpu_guard=lambda:gpu_lane(cancelled=should_cancel),cache_enabled=False,
                cache_upload=False,cache_event=None)
            calibrator=IsotonicRegression(out_of_bounds='clip').fit(raw_calibration,calibration.label)
            calibrated[allheld.index]=calibrator.predict(raw_eligible[allheld.index])
            import joblib
            buffer=io.BytesIO();joblib.dump(calibrator,buffer)
            put(f'calibrators/fold{fold}.joblib',buffer.getvalue())
            put(f'calibrators/fold{fold}_diagnostics.json',{
                'schema':'pprint-calibration-diagnostic-v1','fold':fold,
                'calibration_group':calibration_group,'rows':len(calibration),
                'truth_counts':{str(label):int((calibration.label==label).sum()) for label in (0,1)},
                'raw_min':float(raw_calibration.min()),'raw_max':float(raw_calibration.max()),
                'calibrated_min':float(calibrator.y_thresholds_.min()),
                'calibrated_max':float(calibrator.y_thresholds_.max()),'out_of_bounds':'clip'})
            with gpu_lane(cancelled=should_cancel):
                checkpoint = save_model(model)
            put(f'models/fold{fold}.pt',checkpoint)
            put(f'history/fold{fold}.csv',pd.DataFrame(history).to_csv(index=False).encode())
            put(f'fold_evidence/fold{fold}_stable.parquet',_scored_parquet(stable_held,raw_stable[stable_held.index]))
            put(f'fold_evidence/fold{fold}_eligible.parquet',_scored_parquet(allheld,raw_eligible[allheld.index]))
            put(f'fold_evidence/fold{fold}_calibration.parquet',_scored_parquet(calibration,raw_calibration))
            put(f'fold_evidence/fold{fold}_provenance.json',{
                'schema':'pprint-fold-provenance-v1','fold':fold,'fold_plan_sha256':fold_plan['sha256'],
                'training_groups':sorted(tr.source_group.astype(str).unique().tolist()),
                'calibration_groups':[calibration_group],
                'heldout_groups':sorted(allheld.source_group.astype(str).unique().tolist()),
                'training_pages':tr[['dataset_id','page']].drop_duplicates().astype(str).sort_values(['dataset_id','page']).values.tolist(),
                'calibration_pages':calibration[['dataset_id','page']].drop_duplicates().astype(str).sort_values(['dataset_id','page']).values.tolist(),
                'heldout_pages':allheld[['dataset_id','page']].drop_duplicates().astype(str).sort_values(['dataset_id','page']).values.tolist(),
                'training_rows':len(tr),'calibration_rows':len(calibration),'heldout_rows':len(allheld)})
            fold_files=[f'models/fold{fold}.pt',f'history/fold{fold}.csv',
                f'calibrators/fold{fold}.joblib',f'calibrators/fold{fold}_diagnostics.json',
                f'fold_evidence/fold{fold}_stable.parquet',f'fold_evidence/fold{fold}_eligible.parquet',
                f'fold_evidence/fold{fold}_calibration.parquet',
                f'fold_evidence/fold{fold}_provenance.json']
            put(f'fold_evidence/fold{fold}_COMMIT.json',{
                'schema':'pprint-fold-evidence-v1','cohort_id':cohort_id,'run_id':run_id,'fold':fold,
                'fold_plan_sha256':fold_plan['sha256'],'epochs':epochs,'training_profile':profile_name,
                'batch_selection':'fixed' if fixed_batch else 'adaptive',
                'batch_size':batch if fixed_batch else None,
                'heldout_source_groups':sorted(str(g) for g in stable_held.source_group.unique()),
                'stable_rows':len(stable_held),'eligible_rows':len(allheld),
                'calibration_rows':len(calibration),
                'files':{name:inventory[name] for name in fold_files}})
            report(stage='verified_fold_saved',phase='verified_fold_saved',fold=fold,
                   folds_total=total_folds,epoch=epochs,epochs_total=epochs,
                   progress_percent=int(75*fold/total_folds),last_fold_evidence_saved=fold)
            del model;torch.cuda.empty_cache()
        if (not np.isfinite(raw_stable).all() or not np.isfinite(raw_eligible).all()
                or not np.isfinite(calibrated).all()):raise RuntimeError('Incomplete OOF scores or calibration')
        check_cancel()
        report(stage='publishing',progress_percent=95)
        from .pprint_threshold import select_page_policy,apply_page_policy
        eligible['raw_print']=raw_eligible;eligible['p_print']=calibrated
        threshold_result=select_page_policy(eligible)
        threshold_result.update(run_id=run_id,cohort_id=cohort_id)
        put('threshold/pooled_oof_selection.json',threshold_result)
        selected=apply_page_policy(eligible,threshold_result['threshold'])
        if threshold_result['threshold'] is not None:
            tp=int((selected&(eligible.label.to_numpy()==1)).sum())
            fp=int((selected&(eligible.label.to_numpy()==0)).sum())
            if (tp,fp)!=(threshold_result['tp'],threshold_result['fp']):
                raise RuntimeError('Threshold selection and page-policy replay disagree')
        eligible['decision']='UNCERTAIN'
        eligible.loc[selected,'decision']='PRINT_CANDIDATE'
        buffer=io.BytesIO();eligible.to_parquet(buffer,index=False);put('tables/oof_predictions.parquet',buffer.getvalue())
        summary={'schema':'pprint-oof-development-v1','run_id':run_id,'cohort_id':cohort_id,
                 'folds':total_folds,'eligible':len(eligible),'status':'DEVELOPMENT_OOF_SCORED',
                 'policy_replay':'DEVELOPMENT_PAGE_POLICY_REPLAYED','catastrophic_safety':'NOT_TESTED',
                 'independent_validation':'NOT_TESTED','training_authorised':False,
                 'model_promotion_authorised':False,'pooled_oof_threshold':threshold_result}
        put('development_summary.json',summary)
        check_cancel()
        s3.put_object(Bucket=bucket,Key=prefix+'COMMIT.json',Body=json.dumps(
            {'schema':'pprint-development-run-v1','files':inventory,'training_authorised':False},
            sort_keys=True).encode(),IfNoneMatch='*')
        return summary
    finally:
        training_provider.close()
