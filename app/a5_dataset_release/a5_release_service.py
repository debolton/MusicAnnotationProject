"""HF A5_N88 evidence release UI backend. Read-only S3, local ZIP export.

Mount: app.include_router(router); app.mount('/a5-dataset/static', StaticFiles(directory=...))
Configure A5_RELEASE_BUCKET, A5_ROSTER_PREFIX, optional A5_S3_ENDPOINT_URL.
"""
import csv, hashlib, io, json, os, re, zipfile
from pathlib import PurePosixPath
import boto3
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

router=APIRouter(prefix='/api/a5-dataset',tags=['A5_N88 evidence releases'])
PAGE=re.compile(r'^[A-Za-z0-9_-]{1,100}$')
HEX=re.compile(r'^[a-f0-9]{64}$')
KINDS=('aligned_observed','registered_clean','approved_mask','yolo_confidence')
ROLES={'DEVELOPMENT_TRAIN','DEVELOPMENT_OOF','DEVELOPMENT_AUDIT','INDEPENDENT_HOLDOUT','EXCLUDED'}
MAX_BYTES=30_000_000

def config():
    bucket=os.getenv('A5_RELEASE_BUCKET','MusicAnnotationProject-storage').strip()
    prefix=os.getenv('A5_ROSTER_PREFIX','music_annotation_evidence/paired_scan_evidence/v1/releases').strip('/')+'/'
    if not bucket:raise HTTPException(503,'A5_RELEASE_BUCKET is not configured')
    return bucket,prefix

def client():return boto3.client('s3',endpoint_url=os.getenv('A5_S3_ENDPOINT_URL') or None)

def get_bytes(s3,bucket,key):
    try:
        o=s3.get_object(Bucket=bucket,Key=key)
        length=o.get('ContentLength',0)
        if length>MAX_BYTES:raise HTTPException(422,f'Object exceeds {MAX_BYTES} bytes: {key}')
        data=o['Body'].read(MAX_BYTES+1)
        if len(data)>MAX_BYTES:raise HTTPException(422,'Object too large')
        return data
    except HTTPException:raise
    except Exception as e:raise HTTPException(502,f'Cannot read S3 object {key}: {type(e).__name__}')

def valid(doc):
    if doc.get('schema')!='a5-n88-s3-evidence-roster-v1':raise HTTPException(422,'Unexpected roster schema')
    pages=doc.get('pages')
    if not isinstance(pages,list) or not pages or len(pages)>500:raise HTTPException(422,'Roster requires 1..500 pages')
    seen=set(); groups={}
    for p in pages:
        name=p.get('page')
        if not isinstance(name,str) or not PAGE.fullmatch(name) or name in seen:raise HTTPException(422,'Invalid or duplicate page ID')
        seen.add(name)
        role=p.get('role');group=p.get('source_group')
        if role not in ROLES or not isinstance(group,str) or not group.strip():raise HTTPException(422,f'{name}: missing role/source group')
        groups.setdefault(group,set()).add('DEVELOPMENT' if role.startswith('DEVELOPMENT') else role)
        if p.get('approved') is not True or not p.get('approval_id') or p.get('registration_verified') is not True or not p.get('registration_id') or p.get('mask_generator')!='YOLO':raise HTTPException(422,f'{name}: approval, registration or YOLO provenance missing')
        for kind in KINDS:
            obj=p.get(kind)
            if not isinstance(obj,dict):raise HTTPException(422,f'{name}: missing {kind}')
            key=obj.get('key');h=obj.get('sha256')
            if not isinstance(key,str) or key.startswith('/') or '..' in PurePosixPath(key).parts or not isinstance(h,str) or not HEX.fullmatch(h):raise HTTPException(422,f'{name}: invalid {kind} object key/hash')
    if any(len(v)>1 for v in groups.values()):raise HTTPException(422,'Source group crosses development/holdout role boundaries')
    return pages

def roster(s3,bucket,prefix,key):
    if not key.startswith(prefix) or not key.endswith('.json') or '..' in PurePosixPath(key).parts:raise HTTPException(422,'Roster outside configured prefix')
    raw=get_bytes(s3,bucket,key)
    try:doc=json.loads(raw)
    except Exception:raise HTTPException(422,'Roster is not valid JSON')
    return doc,valid(doc),hashlib.sha256(raw).hexdigest()

class Build(BaseModel):
    roster_key:str=Field(min_length=1,max_length=512)
    selected_pages:list[str]=Field(min_length=1,max_length=500)

def decode_png(data,name):
    arr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
    if arr is None or arr.ndim!=2 or arr.dtype!=np.uint8:raise HTTPException(422,f'{name}: expected grayscale 8-bit image')
    return arr

@router.get('/rosters')
def rosters():
    bucket,prefix=config();s3=client();out=[]
    paginator=s3.get_paginator('list_objects_v2')
    for page in paginator.paginate(Bucket=bucket,Prefix=prefix,PaginationConfig={'MaxItems':200}):
        for obj in page.get('Contents',[]):
            if obj['Key'].endswith('.json'):out.append({'key':obj['Key'],'size':obj['Size']})
    return {'rosters':out}

@router.get('/roster')
def preview(roster_key:str):
    bucket,prefix=config();doc,pages,h=roster(client(),bucket,prefix,roster_key)
    return {'release_id':doc.get('release_id'),'roster_sha256':h,'pages':[{'page':p['page'],'source_group':p['source_group'],'role':p['role'],'approved':True,'registration_verified':True} for p in pages]}

@router.post('/build')
def build(req:Build):
    bucket,prefix=config();s3=client();doc,pages,rosterhash=roster(s3,bucket,prefix,req.roster_key)
    requested=set(req.selected_pages)
    if len(requested)!=len(req.selected_pages):raise HTTPException(422,'Duplicate selection')
    selected=[p for p in pages if p['page'] in requested]
    if len(selected)!=len(requested):raise HTTPException(422,'Selection contains pages outside roster')
    if any(p['role'] not in ('DEVELOPMENT_TRAIN','DEVELOPMENT_OOF') for p in selected):raise HTTPException(422,'Only development train/OOF pages may be exported')
    if len({p['source_group'] for p in selected})<2:raise HTTPException(422,'At least two development source groups required')
    # All verification precedes writing the archive. No S3 mutations.
    records=[];files=[];rows=[]
    for p in selected:
        images={};hashes={}
        for kind in KINDS:
            obj=p[kind];data=get_bytes(s3,bucket,obj['key']);actual=hashlib.sha256(data).hexdigest()
            if actual!=obj['sha256']:raise HTTPException(409,f"{p['page']}/{kind}: SHA256 mismatch")
            images[kind]=decode_png(data,f"{p['page']}/{kind}");hashes[kind]=actual
        if len({im.shape for im in images.values()})!=1:raise HTTPException(409,f"{p['page']}: dimension mismatch")
        mask=images['approved_mask']
        if not np.isin(mask,[0,255]).all():raise HTTPException(409,f"{p['page']}: mask must be binary")
        for kind,img in images.items():
            ok,png=cv2.imencode('.png',img)
            if not ok:raise HTTPException(500,'Image encoding failed')
            folder={'aligned_observed':'aligned','registered_clean':'source/clean','approved_mask':'masks/corrected','yolo_confidence':'confidence'}[kind]
            files.append((f"staging/{folder}/{p['page']}.png",png.tobytes()))
        rows.append({'page':p['page'],'source_group':p['source_group'],'role':p['role'],'registration_verified':'true','approval_id':p['approval_id'],'registration_id':p['registration_id'],'mask_generator':'YOLO'})
        records.append({'page':p['page'],'source_group':p['source_group'],'role':p['role'],'shape':list(mask.shape),'s3_sha256':hashes,'approved_mask_pixels':int((mask>0).sum())})
    output=io.BytesIO()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for path,data in files:z.writestr(path,data)
        table=io.StringIO();w=csv.DictWriter(table,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        z.writestr('staging/development_score_manifest.csv',table.getvalue())
        z.writestr('staging/audit/page_inventory.json',json.dumps(records,indent=2))
        z.writestr('staging/staging_manifest.json',json.dumps({'schema':'a5-n88-verified-staging-v1','source_roster_sha256':rosterhash,'release_id':doc.get('release_id'),'status':'VERIFIED_EVIDENCE_ONLY_NOT_TRAINING_READY','pages':len(rows),'no_s3_writes':True,'requires':'A1/Notebook87 verified routing, truth labels and p_annotation/p_print before A5_N88 trainer'},indent=2))
        z.writestr('README.txt','Verified paired evidence only. NOT an A5_N88 train-ready release. A1/N87 truth and probability construction must be verified separately. No training or promotion performed.\n')
    safe=re.sub('[^A-Za-z0-9_-]','_',str(doc.get('release_id','release')))[:80]
    return Response(output.getvalue(),media_type='application/zip',headers={'Content-Disposition':f'attachment; filename="a5_evidence_{safe}.zip"','Cache-Control':'no-store'})
