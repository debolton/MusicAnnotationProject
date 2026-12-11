"""Read-only adapter for existing paired-scan S3 releases.

Uses the existing app's storage client via dependency injection, no new credentials.
Returns manifest inspection and a verified source-evidence ZIP, not A5 train-ready labels.
"""
import hashlib,io,json,re,zipfile
from pathlib import PurePosixPath
from fastapi import APIRouter,HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

router=APIRouter(prefix='/api/a5-ingestor',tags=['A5 ingestor evidence'])
PREFIX='music_annotation_evidence/paired_scan_evidence/v1/releases/'
MAX_MANIFEST=4_000_000
MAX_OBJECT=40_000_000
MAX_RELEASES=500

def storage():
    # Existing storage module must be used; this adapter never creates its own boto3 client.
    from app.dataset_ingestion import storage as store
    return store

def connection():
    store=storage()
    # Explicit interface rather than silently guessing bucket/client names.
    if not hasattr(store,'client') or not callable(store.client):
        raise HTTPException(503,'storage.client() is not available; adapt connection() to existing storage API')
    if not hasattr(store,'settings') or not hasattr(store.settings,'bucket'):
        raise HTTPException(503,'storage.settings.bucket is not available; adapt connection() to existing storage API')
    return store.client(),store.settings.bucket

def read(s3,bucket,key,limit):
    try:
        obj=s3.get_object(Bucket=bucket,Key=key)
        if obj.get('ContentLength',0)>limit:raise HTTPException(422,'S3 object too large')
        raw=obj['Body'].read(limit+1)
        if len(raw)>limit:raise HTTPException(422,'S3 object too large')
        return raw
    except HTTPException:raise
    except Exception as e:raise HTTPException(502,f'Cannot read S3 key: {type(e).__name__}: {e}')

def list_json(s3,bucket):
    keys=[];token=None
    while True:
        args={'Bucket':bucket,'Prefix':PREFIX,'MaxKeys':1000}
        if token:args['ContinuationToken']=token
        page=s3.list_objects_v2(**args)
        keys.extend(o['Key'] for o in page.get('Contents',[]) if o['Key'].endswith('.json'))
        if len(keys)>MAX_RELEASES:raise HTTPException(422,'Too many release JSONs: narrow the configured prefix')
        if not page.get('IsTruncated'):break
        token=page.get('NextContinuationToken')
        if not token:raise HTTPException(502,'S3 listing truncated without continuation token')
    return sorted(keys)

def manifest(key):
    if not isinstance(key,str) or not key.startswith(PREFIX) or not key.endswith('.json') or '..' in PurePosixPath(key).parts:
        raise HTTPException(422,'Key outside release prefix')
    s3,bucket=connection();raw=read(s3,bucket,key,MAX_MANIFEST)
    try:doc=json.loads(raw)
    except Exception:raise HTTPException(422,'Invalid JSON')
    if not isinstance(doc,dict):raise HTTPException(422,'Release JSON root must be an object')
    return s3,bucket,doc,hashlib.sha256(raw).hexdigest(),raw

def flatten(value,prefix='',depth=0):
    if depth>8:return []
    if isinstance(value,dict):
        out=[]
        for k,v in value.items():out+=flatten(v,f'{prefix}.{k}' if prefix else str(k),depth+1)
        return out
    if isinstance(value,list):
        out=[]
        for i,v in enumerate(value[:500]):out+=flatten(v,f'{prefix}[{i}]',depth+1)
        return out
    return [(prefix,value)]

def referenced_objects(doc):
    # Conservative: only explicitly labelled S3 keys; no guessing from arbitrary filenames.
    pairs=flatten(doc);out={}
    for field,value in pairs:
        if not isinstance(value,str):continue
        name=field.rsplit('.',1)[-1].lower()
        if not (name in ('key','s3_key','object_key') or name.endswith('_s3_key') or name.endswith('_object_key')):continue
        key=value.removeprefix('s3://')
        if value.startswith('s3://'):
            # s3://bucket/key cannot be trusted without checking the bucket separately.
            continue
        if key.startswith('/') or '..' in PurePosixPath(key).parts or len(key)>1024:continue
        out[field]=key
    return out

@router.get('/releases')
def releases():
    s3,bucket=connection();return {'releases':[{'key':k,'name':k[len(PREFIX):]} for k in list_json(s3,bucket)]}

@router.get('/inspect')
def inspect(key:str):
    _,_,doc,digest,_=manifest(key)
    keys=referenced_objects(doc)
    fields=[{'field':f,'value':str(v)[:200]} for f,v in flatten(doc) if not isinstance(v,(dict,list))][:120]
    return {'key':key,'manifest_sha256':digest,'top_level_fields':list(doc),'fields':fields,'referenced_s3_objects':keys,'exportable':bool(keys),'status':'SOURCE_EVIDENCE_ONLY_NOT_A5_TRAIN_READY'}

class Export(BaseModel):key:str

@router.post('/export')
def export(req:Export):
    s3,bucket,doc,digest,raw=manifest(req.key);refs=referenced_objects(doc)
    if not refs:raise HTTPException(422,'No explicit S3 object keys found in this release JSON; cannot infer image paths')
    if len(refs)>300:raise HTTPException(422,'Too many referenced objects for synchronous ZIP')
    data=[];inventory=[];total=0
    for field,key in sorted(refs.items()):
        payload=read(s3,bucket,key,MAX_OBJECT);total+=len(payload)
        if total>150_000_000:raise HTTPException(422,'Evidence exceeds 150 MB export cap')
        sha=hashlib.sha256(payload).hexdigest()
        # Use S3 key identity in inventory, but safe generated names in ZIP.
        name=f'objects/{len(data):04d}_{PurePosixPath(key).name}'
        data.append((name,payload));inventory.append({'field':field,'s3_key':key,'sha256':sha,'bytes':len(payload),'zip_path':name})
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('source_release.json',raw)
        z.writestr('inventory.json',json.dumps({'source_manifest_key':req.key,'source_manifest_sha256':digest,'status':'SOURCE_EVIDENCE_ONLY_NOT_A5_TRAIN_READY','objects':inventory},indent=2))
        for name,payload in data:z.writestr(name,payload)
        z.writestr('README.txt','Source ingestor evidence only. No training labels, approvals or probability arrays inferred. Verify the A5_N88 builder input contract separately.\n')
    return Response(b.getvalue(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="ingestor_source_evidence.zip"','Cache-Control':'no-store'})
