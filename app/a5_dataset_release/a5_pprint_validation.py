"""Read-only p_print S3 integrity and schema audit. No promotion or model training."""
import hashlib, io, json, re
import logging
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from . import a5_native_pipeline as native
from . import a5_selfserve_routes as store

router=APIRouter(prefix='/api/a5-native',tags=['p_print validation'])
logger=logging.getLogger(__name__)
PREFIX='music_annotation_evidence/v89_p_print/datasets/'
CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
HEX=re.compile(r'^[0-9a-f]{64}$')
class Request(BaseModel):
    dataset_id:str

from app.common import sha256_bytes as digest
def array_digest(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def audit_dataset(s3,bucket,dataset_id):
    if not HEX.fullmatch(dataset_id):raise HTTPException(422,'Invalid dataset ID')
    prefix=PREFIX+dataset_id+'/'
    commit=native.json_at(s3,bucket,prefix+'COMMIT.json')
    if commit.get('schema')!='a5-build-only-v1':raise HTTPException(409,'Unexpected COMMIT schema')
    files=commit.get('files')
    if not isinstance(files,dict) or not files:raise HTTPException(409,'Empty COMMIT inventory')
    failures=[];checks={};read_cache={}
    def checked(name):
        if name not in files:raise ValueError('Not committed: '+name)
        raw=native.read(s3,bucket,prefix+name)
        if digest(raw)!=files[name]:raise ValueError('SHA-256 mismatch: '+name)
        return raw
    for name in sorted(files):
        if name.startswith('/') or '..' in name.split('/') or chr(92) in name:
            failures.append('Unsafe inventory path: '+name);continue
        try:
            # Stream only small objects through the legacy 40MB reader;
            # compressed channel archives must be bounded and independently hashed.
            obj=s3.get_object(Bucket=bucket,Key=prefix+name)
            length=obj.get('ContentLength',0)
            if length>150_000_000:raise ValueError('Object exceeds audit limit: '+name)
            h=hashlib.sha256();chunks=[]
            while True:
                b=obj['Body'].read(1024*1024)
                if not b:break
                h.update(b)
                if name.endswith(('.json','.npz','.parquet')):chunks.append(b)
            if h.hexdigest()!=files[name]:raise ValueError('SHA-256 mismatch: '+name)
            if chunks:read_cache[name]=b''.join(chunks)
        except Exception:
            logger.exception('Committed p_print object verification failed')
            failures.append('Committed object verification failed.')
    checks['committed_object_integrity']=not failures
    def jsonfile(name):return json.loads(read_cache[name])
    try:
        manifest=jsonfile('dataset_manifest.json');lock=jsonfile('observable_lock.json')
        checks['manifest_development_only']=manifest.get('development_only') is True and manifest.get('training_authorised') is False
        checks['channel_order']=tuple(lock.get('channels',[]))==CHANNELS
        checks['patch_size']=lock.get('patch')==33
        checks['truth_firewall_recorded']=lock.get('truth_read') is False
        checks['source_groups_present']=int(manifest.get('source_groups',0))>=1
        pages=lock.get('pages',[])
        checks['page_roster']=isinstance(pages,list) and len(pages)==manifest.get('candidate_pages') and len({p.get('page') for p in pages})==len(pages)
        page_results=[]
        for row in pages:
            page=row['page'];path=f'observable_channel_cache/{page}/observable_channels.npz'
            eligible=f'observable_channel_cache/{page}/eligible_centres.npz'
            result={'page':page,'checks':{},'eligible':row.get('eligible')}
            for name,key in ((path,'observable_archive_sha256'),(eligible,'eligible_sha256')):
                result['checks'][key]=name in read_cache and digest(read_cache[name])==row.get(key)
            if path in read_cache:
                with np.load(io.BytesIO(read_cache[path]),allow_pickle=False) as z:
                    result['checks']['channel_keys']=tuple(z.files)==CHANNELS
                    arrays={k:z[k] for k in z.files}
                    result['checks']['shape_consistency']=len({a.shape for a in arrays.values()})==1
                    result['checks']['finite']=all(np.isfinite(a).all() for a in arrays.values())
                    expected=row.get('observable_semantic_hashes',{})
                    result['checks']['semantic_hashes']=set(expected)==set(arrays) and all(array_digest(a)==expected[k] for k,a in arrays.items())
                    result['shape']=list(arrays['obs'].shape)
            if eligible in read_cache:
                with np.load(io.BytesIO(read_cache[eligible]),allow_pickle=False) as z:
                    y,x=z['y'],z['x']
                    result['checks']['coordinate_count']=len(y)==len(x)==row.get('eligible')
                    if path in read_cache:
                        h,w=result['shape'];result['checks']['coordinates_in_bounds']=bool(np.all((y>=0)&(y<h)&(x>=0)&(x<w)))
            page_results.append(result)
        checks['all_page_checks']=bool(page_results) and all(all(p['checks'].values()) for p in page_results)
        for name in ('eligible_pixel_manifest.parquet','stable_training_sample.parquet'):
            if name not in read_cache:continue
            frame=pd.read_parquet(io.BytesIO(read_cache[name]))
            checks[name+'_schema']={'page','source_group','y','x','label'}<=set(frame.columns)
            checks[name+'_duplicates']=not frame.duplicated(['page','y','x']).any()
            checks[name+'_labels']=bool(frame.label.isin([0,1,2]).all())
            if name.startswith('eligible_'):
                checks['eligible_count']=len(frame)==manifest.get('eligible')
            else:
                checks['stable_count']=len(frame)==manifest.get('stable')
                checks['stable_supervised_only']=bool(frame.label.isin([0,1]).all())
    except Exception:
        logger.exception('p_print audit interpretation failed')
        failures.append('Audit interpretation failed.')
        page_results=[]
    integrity_pass=not failures and bool(checks) and all(v is True for v in checks.values())
    return {'schema':'v89-pprint-integrity-audit-v1','dataset_id':dataset_id,
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'integrity_verdict':'PASS' if integrity_pass else 'FAIL',
            'v82f_numerical_equivalence':'NOT_TESTED',
            'v82f_label_equivalence':'NOT_TESTED',
            'training_authorised':False,'checks':checks,'pages':page_results,
            'failures':failures,'objects_checked':len(files)}

@router.post('/validate-pprint')
def validate_pprint(req:Request):
    s3,bucket=native.connection()
    report=audit_dataset(s3,bucket,req.dataset_id)
    # Audit reports are separately versioned, not written inside immutable dataset releases.
    raw=json.dumps(report,indent=2).encode()
    key='music_annotation_evidence/v89_p_print/audits/'+req.dataset_id+'/'+digest(raw)+'.json'
    s3.put_object(Bucket=bucket,Key=key,Body=raw,ContentType='application/json')
    report['report_s3_key']=key
    return report
