"""Read existing S3 p_print datasets and publish immutable smoke-test records."""
import hashlib,io,json,uuid
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from .pprint_trainer import CHANNELS,smoke

DATASETS='music_annotation_evidence/v89_p_print/datasets/'
RUNS='music_annotation_evidence/v89_p_print/training_runs/'
MAX_OBJECT=180_000_000

def sha(data):return hashlib.sha256(data).hexdigest()
def read(s3,bucket,key,expected=None):
    obj=s3.get_object(Bucket=bucket,Key=key)
    if obj.get('ContentLength',0)>MAX_OBJECT:raise ValueError('Object too large')
    raw=obj['Body'].read(MAX_OBJECT+1)
    if len(raw)>MAX_OBJECT:raise ValueError('Object too large')
    if expected and sha(raw)!=expected:raise ValueError('S3 SHA mismatch: '+key)
    return raw

def inventory(s3,bucket,dataset_id):
    prefix=DATASETS+dataset_id+'/'
    commit=json.loads(read(s3,bucket,prefix+'COMMIT.json'))
    if commit.get('schema')!='a5-build-only-v1' or not isinstance(commit.get('files'),dict):
        raise ValueError('Unrecognised dataset COMMIT')
    files=commit['files']
    for required in ('dataset_manifest.json','observable_lock.json','stable_training_sample.parquet'):
        if required not in files:raise ValueError('Missing committed '+required)
    return prefix,files

def dataset_info(s3,bucket,dataset_id):
    prefix,files=inventory(s3,bucket,dataset_id)
    def obj(name):return read(s3,bucket,prefix+name,files[name])
    manifest=json.loads(obj('dataset_manifest.json'))
    lock=json.loads(obj('observable_lock.json'))
    if tuple(lock.get('channels',[]))!=CHANNELS or lock.get('patch')!=33:raise ValueError('Wrong channel schema')
    if manifest.get('training_authorised') is not False or manifest.get('development_only') is not True:
        raise ValueError('Unexpected dataset authority')
    stable=pd.read_parquet(io.BytesIO(obj('stable_training_sample.parquet')))
    needed={'page','source_group','y','x','label'}
    if not needed.issubset(stable):raise ValueError('Stable sample schema mismatch')
    if stable.duplicated(['page','y','x']).any() or not stable.label.isin([0,1]).all():
        raise ValueError('Invalid supervised sample')
    if stable.source_group.isna().any():raise ValueError('Missing source group')
    groups=stable.source_group.astype(str)
    if groups.eq('').any():raise ValueError('Missing source group')
    return prefix,files,manifest,lock,stable

def inspect(s3,bucket,dataset_id):
    prefix,files,manifest,lock,stable=dataset_info(s3,bucket,dataset_id)
    groups=int(stable.source_group.nunique());classes=sorted(int(x) for x in stable.label.unique())
    return {'dataset_id':dataset_id,'pages':int(stable.page.nunique()),'source_groups':groups,
            'stable_samples':len(stable),'classes':classes,
            'smoke_test_allowed':set(classes)=={0,1},
            'oof_data_prerequisites_met':groups>=3 and set(classes)=={0,1},
            'oof_training_allowed':False,
            'oof_status':'NOT_IMPLEMENTED',
            'training_authorised':False}

def smoke_run(s3,bucket,dataset_id):
    prefix,files,manifest,lock,stable=dataset_info(s3,bucket,dataset_id)
    if set(stable.label.unique())!={0,1}:raise ValueError('Both classes required')
    # Bound memory and compute: one page with both classes, up to 16 per class.
    selected=None
    for page,q in stable.groupby('page',sort=True):
        if set(q.label.unique())=={0,1}:
            selected=pd.concat([g.head(16) for _,g in q.groupby('label',sort=True)],ignore_index=True)
            break
    if selected is None:raise ValueError('No page contains both classes')
    name=f'observable_channel_cache/{page}/observable_channels.npz'
    if name not in files:raise ValueError('Missing compressed channel archive: '+name)
    raw=read(s3,bucket,prefix+name,files[name])
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        if not set(CHANNELS).issubset(z.files):raise ValueError('Missing channels')
        arrays={k:z[k] for k in CHANNELS}
    h,w=arrays['obs'].shape
    if not ((selected.y>=0)&(selected.y<h)&(selected.x>=0)&(selected.x<w)).all():
        raise ValueError('Sample outside page')
    checkpoint,diagnostics=smoke(arrays,selected)
    run_id=sha((dataset_id+uuid.uuid4().hex).encode())
    base=RUNS+run_id+'/'
    record={'schema':'pprint-technical-smoke-v1','dataset_id':dataset_id,
            'run_id':run_id,'page':page,'created_utc':datetime.now(timezone.utc).isoformat(),
            'source_dataset_commit_sha256':sha(read(s3,bucket,prefix+'COMMIT.json')),
            'checkpoint_sha256':sha(checkpoint),'diagnostics':diagnostics,
            'status':'SMOKE_TEST_ONLY','oof_training':False,
            'calibration_performed':False,'training_authorised':False,
            'model_promotion_authorised':False}
    artifacts={'models/smoke_checkpoint.pt':checkpoint,
               'training_manifest.json':json.dumps(record,indent=2).encode()}
    for name,data in artifacts.items():s3.put_object(Bucket=bucket,Key=base+name,Body=data)
    commit={'schema':'pprint-smoke-commit-v1','files':{k:sha(v) for k,v in artifacts.items()},
            'training_authorised':False}
    s3.put_object(Bucket=bucket,Key=base+'COMMIT.json',Body=json.dumps(commit).encode())
    return record

def runs(s3,bucket):
    result=[];token=None
    while True:
        args={'Bucket':bucket,'Prefix':RUNS,'MaxKeys':1000}
        if token:args['ContinuationToken']=token
        listing=s3.list_objects_v2(**args)
        for obj in listing.get('Contents',[]):
            key=obj['Key']
            if key.endswith('/COMMIT.json'):
                run=key[len(RUNS):-len('/COMMIT.json')]
                if len(run)==64 and all(c in '0123456789abcdef' for c in run):result.append(run)
        if not listing.get('IsTruncated'):break
        token=listing.get('NextContinuationToken')
        if not token:raise RuntimeError('Incomplete S3 listing')
    return sorted(set(result))
