"""Fail-closed read and replay of committed fold evidence."""
import hashlib,io,json
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

def _read(s3,bucket,key,expected=None):
    obj=s3.get_object(Bucket=bucket,Key=key)
    if obj.get('ContentLength',0)>250000000:raise ValueError('Oversized evidence')
    data=obj['Body'].read(250000001)
    if len(data)>250000000:raise ValueError('Oversized evidence')
    if expected and hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Fold SHA mismatch: '+key)
    return data

def committed_fold(s3,bucket,prefix,fold,cohort_id,run_id,stable,eligible,calibration,
                   plan,epochs,profile,fixed_batch,batch):
    key=prefix+f'fold_evidence/fold{fold}_COMMIT.json'
    try:raw=_read(s3,bucket,key)
    except ClientError as exc:
        if exc.response.get('Error',{}).get('Code') in ('404','NoSuchKey','NotFound'):return None
        raise
    c=json.loads(raw)
    if c.get('schema')!='pprint-fold-evidence-v1' or c.get('cohort_id')!=cohort_id or c.get('run_id')!=run_id or c.get('fold')!=int(fold):raise ValueError('Fold identity mismatch')
    if c.get('fold_plan_sha256')!=plan['sha256'] or c.get('epochs')!=epochs or c.get('training_profile')!=profile:raise ValueError('Fold configuration mismatch')
    if bool(c.get('batch_selection')=='fixed')!=bool(fixed_batch):raise ValueError('Fold batch selection mismatch')
    if fixed_batch and c.get('batch_size')!=batch:raise ValueError('Fold batch size mismatch')
    if c.get('heldout_source_groups')!=sorted(str(g) for g in stable.source_group.unique()):raise ValueError('Heldout groups mismatch')
    names=[f'models/fold{fold}.pt',f'history/fold{fold}.csv',
           f'calibrators/fold{fold}.joblib',
           f'calibrators/fold{fold}_diagnostics.json',
           f'fold_evidence/fold{fold}_stable.parquet',
           f'fold_evidence/fold{fold}_eligible.parquet',
           f'fold_evidence/fold{fold}_calibration.parquet',
           f'fold_evidence/fold{fold}_provenance.json']
    if set(c.get('files',{}))!=set(names):raise ValueError('Incomplete fold inventory')
    data={n:_read(s3,bucket,prefix+n,c['files'][n]) for n in names}
    def scores(name,expected):
        t=pd.read_parquet(io.BytesIO(data[name]))
        cols=['dataset_id','page','source_group','y','x','label','fold']
        if len(t)!=len(expected) or not set(cols+['raw_print']).issubset(t.columns):raise ValueError('Fold rows mismatch')
        if not t[cols].reset_index(drop=True).equals(expected[cols].reset_index(drop=True)):raise ValueError('Fold sample identity mismatch')
        values=t.raw_print.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or np.any((values<0)|(values>1)):raise ValueError('Invalid predictions')
        return values
    if (c.get('stable_rows')!=len(stable) or c.get('eligible_rows')!=len(eligible)
            or c.get('calibration_rows')!=len(calibration)):raise ValueError('Fold counts mismatch')
    return (scores(names[4],stable),scores(names[5],eligible),
            scores(names[6],calibration),c,{n:c['files'][n] for n in names})
