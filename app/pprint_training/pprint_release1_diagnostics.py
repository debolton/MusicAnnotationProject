"""Read-only C.2 OOF diagnostic report; does not evaluate or alter promotion gates."""
from __future__ import annotations
import hashlib, io, json, re
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from . import pprint_cohorts as cohorts

HEX=re.compile(r'^[0-9a-f]{64}$')
THRESHOLD=0.995

def _metric(y,s):
    if len(y)==0 or len(np.unique(y))!=2:return {'roc_auc':None,'average_precision':None,'brier':None,'reason':'Both binary classes required'}
    return {'roc_auc':float(roc_auc_score(y,s)),'average_precision':float(average_precision_score(y,s)), 'brier':float(brier_score_loss(y,s))}

def assess_frame(df, *, threshold=THRESHOLD, page_policy=False):
    required={'dataset_id','page','source_group','fold','label','raw_print','p_print','decision','x','y'}
    if required-set(df):raise ValueError('Missing OOF columns: '+str(sorted(required-set(df))))
    if df.empty or df[list(required)].isna().any().any():raise ValueError('Empty or null OOF evidence')
    if not df.label.isin([0,1,2]).all():raise ValueError('Invalid labels')
    if not df.decision.isin(['UNCERTAIN','PRINT_CANDIDATE','ANNOTATION']).all():raise ValueError('Invalid decisions')
    if df.duplicated(['dataset_id','page','y','x']).any():raise ValueError('Duplicate coordinates')
    for col in ('x','y'):
        values=pd.to_numeric(df[col],errors='raise').to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values<0).any() or (values!=np.floor(values)).any():
            raise ValueError('Invalid coordinates: '+col)
    for col in ('raw_print','p_print'):
        if not np.isfinite(df[col]).all() or not df[col].between(0,1).all():raise ValueError('Invalid probability '+col)
    if (df.fold.astype(int)!=df.fold).any() or (df.fold<1).any():raise ValueError('Invalid fold numbers')
    if page_policy:
        from .pprint_threshold import apply_page_policy
        selected=apply_page_policy(df,threshold)
    else:
        selected=df.p_print.to_numpy()>=threshold
    expected=np.where(selected,'PRINT_CANDIDATE','UNCERTAIN')
    decision_matches=bool(np.array_equal(expected,df.decision.to_numpy()))
    def report(group):
        binary=group[group.label.isin([0,1])]
        y=binary.label.to_numpy(dtype=int)
        raw=binary.raw_print.to_numpy(dtype=float)
        cal=binary.p_print.to_numpy(dtype=float)
        return {'rows':int(len(group)),'truth_counts':{str(i):int((group.label==i).sum()) for i in (0,1,2)},
            'binary_rows':int(len(binary)),'print_prevalence':float(y.mean()) if len(y) else None,
            'raw':_metric(y,raw),'calibrated':_metric(y,cal),
            'calibrated_max_observed':float(group.p_print.max()),
            'raw_max_observed':float(group.raw_print.max()),
            'raw_ge_threshold':int((group.raw_print>=threshold).sum()) if threshold is not None else None,
            'calibrated_ge_threshold':int((group.p_print>=threshold).sum()) if threshold is not None else None,
            'decision_counts':{v:int((group.decision==v).sum()) for v in ('PRINT_CANDIDATE','ANNOTATION','UNCERTAIN')}}
    folds=[]
    for fold,g in df.groupby('fold',sort=True):
        folds.append({'fold':int(fold),'groups':sorted(g.source_group.astype(str).unique().tolist()),**report(g)})
    groups=[]
    for group,g in df.groupby('source_group',sort=True):
        groups.append({'source_group':str(group),'folds':sorted(int(x) for x in g.fold.unique()),**report(g)})
    pages=[]
    for (dataset_id,page),g in df.groupby(['dataset_id','page'],sort=True):
        pages.append({'dataset_id':str(dataset_id),'page':str(page),
                      'source_groups':sorted(g.source_group.astype(str).unique().tolist()),**report(g)})
    issues=[]
    if not decision_matches:issues.append('DECISION_REPLAY_MISMATCH')
    if any(len(g['folds']) != 1 for g in groups):issues.append('SOURCE_GROUP_FOLD_CONFLICT')
    if threshold is None:issues.append('NO_FEASIBLE_DEVELOPMENT_THRESHOLD')
    elif all(f['calibrated_max_observed']<threshold for f in folds):issues.append('POLICY_UNREACHABLE_ON_OBSERVED_OOF')
    elif any(f['calibrated_max_observed']<threshold for f in folds):issues.append('POLICY_UNREACHABLE_ON_SOME_FOLDS')
    if any(f['raw']['roc_auc'] is not None and f['raw']['roc_auc']<.5 for f in folds):issues.append('MODEL_DISCRIMINATION_CONCERN')
    if any(f['raw']['roc_auc'] is not None and f['calibrated']['roc_auc'] is not None and f['calibrated']['roc_auc']<f['raw']['roc_auc']-.01 for f in folds):issues.append('CALIBRATION_DISCRIMINATION_CONCERN')
    return {'schema':'mart-pprint-release1-diagnostic-v1','promotion_authorised':False,'diagnostic_only':True,
        'threshold':threshold,'decision_replay_matches':decision_matches,'summary':report(df),
        'folds':folds,'source_groups':groups,'pages':pages,'issues':issues,
        'limitations':['Observed OOF maximum does not by itself prove fitted calibrator ceiling; inspect saved calibrators separately.',
                       'Raw OOF discrimination does not establish incremental benefit over frozen incumbent.',
                       'Pixel observations are correlated; no pixel-IID confidence interval is claimed.',
                       'Ground-truth label 2 is excluded from binary metrics but retained in population counts.',
                       'Existing D1-D12 and I1-I12 gates are not modified or re-evaluated.']}

def from_s3(s3,bucket,run_id):
    if not HEX.fullmatch(run_id):raise ValueError('Invalid run ID')
    base=cohorts.RUNS+run_id+'/'
    commit_bytes=cohorts.get(s3,bucket,base+'COMMIT.json')
    commit=json.loads(commit_bytes)
    if commit.get('schema')!='pprint-development-run-v1':raise ValueError('Not a complete development OOF run')
    files=commit.get('files',{})
    name='tables/oof_predictions.parquet'
    if name not in files:raise ValueError('OOF table absent from commit')
    data=cohorts.get(s3,bucket,base+name,files[name])
    df=pd.read_parquet(io.BytesIO(data))
    from .pprint_v82f_assessment import verify_oof_frame
    verify_oof_frame(s3,bucket,run_id,commit,df)
    policy_name='threshold/pooled_oof_selection.json'
    policy=None
    if policy_name in files:
        policy=json.loads(cohorts.get(s3,bucket,base+policy_name,files[policy_name]))
    if policy and policy.get('schema')=='pprint-page-oof-threshold-v1':
        if policy.get('run_id') != run_id:raise ValueError('Policy run identity mismatch')
        result=assess_frame(df,threshold=policy.get('threshold'),page_policy=True)
    else:
        result=assess_frame(df)
        from .pprint_threshold import select_page_policy
        candidate=select_page_policy(df)
        candidate['usage']='RETROSPECTIVE_DIAGNOSTIC_ONLY'
        candidate['limitations']=['Does not alter recorded decisions or authorise a policy.',
                                  'Legacy fold calibration provenance must be independently verified.']
        result['retrospective_threshold_candidate']=candidate
    result['policy']=policy
    calibration=[]
    for fold in result['folds']:
        name=f"calibrators/fold{fold['fold']}_diagnostics.json"
        if name not in files:
            calibration.append({'fold':fold['fold'],'status':'NOT_RECORDED'})
            continue
        record=json.loads(cohorts.get(s3,bucket,base+name,files[name]))
        if record.get('schema')!='pprint-calibration-diagnostic-v1' or record.get('fold')!=fold['fold']:
            raise ValueError('Calibration diagnostic identity mismatch')
        ceiling=record.get('calibrated_max')
        if not isinstance(ceiling,(int,float)) or not np.isfinite(ceiling) or not 0<=ceiling<=1:
            raise ValueError('Invalid calibrator ceiling')
        record['threshold_reachable']=None if result['threshold'] is None else ceiling>=result['threshold']
        calibration.append(record)
    result['calibration']=calibration
    if any(c.get('threshold_reachable') is False for c in calibration):
        result['issues'].append('POLICY_UNREACHABLE_ON_FITTED_CALIBRATOR')
    result['run_id']=run_id
    result['commit_sha256']=hashlib.sha256(commit_bytes).hexdigest()
    result['oof_sha256']=hashlib.sha256(data).hexdigest()
    return result
