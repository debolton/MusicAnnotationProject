"""Additive FastAPI editor router. Does not replace the existing ingestion router.
Set PAIRED_EDITOR_BUCKET and PAIRED_EDITOR_PREFIX. Existing batches are registered
by their exact S3 object keys through the existing application's server-side code.
"""
import hashlib, io, json, os, re, uuid
from datetime import datetime, timezone
from typing import Literal
import boto3
from botocore.exceptions import ClientError
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from PIL import Image

router = APIRouter(prefix='/api/paired-scan-editor', tags=['paired-scan-editor'])
BUCKET = os.getenv('PAIRED_EDITOR_BUCKET', '')
PREFIX = os.getenv('PAIRED_EDITOR_PREFIX', 'paired-scan-editor').strip('/')
S3 = boto3.client('s3')

def key(batch, page, part):
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}',batch) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,128}',page):
        raise HTTPException(400,'Invalid batch or page identifier')
    return f'{PREFIX}/{batch}/{page}/{part}'

def get(k):
    if not BUCKET: raise HTTPException(503,'PAIRED_EDITOR_BUCKET not configured')
    try: return S3.get_object(Bucket=BUCKET,Key=k)['Body'].read()
    except ClientError as e:
        if e.response.get('Error',{}).get('Code') in ('NoSuchKey','404'): raise HTTPException(404,'Object not found')
        raise HTTPException(503,'S3 read failed')

def put(k,data,ctype):
    if not BUCKET: raise HTTPException(503,'PAIRED_EDITOR_BUCKET not configured')
    try: S3.put_object(Bucket=BUCKET,Key=k,Body=data,ContentType=ctype,ChecksumSHA256=__import__('base64').b64encode(hashlib.sha256(data).digest()).decode())
    except ClientError: raise HTTPException(503,'S3 write failed')

def png_shape(data):
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im: return im.size
    except Exception: raise HTTPException(422,'Invalid image')

@router.get('/{batch}/{page}/state')
def state(batch:str,page:str):
    # Registered sources must be installed server-side by the existing ingestion workflow.
    cfg=json.loads(get(key(batch,page,'source.json')))
    return {'registration':cfg.get('registration','pending'),'has_reviewed_mask':cfg.get('has_reviewed_mask',False),'revision':cfg.get('revision',0),'approved':cfg.get('approved',False)}

@router.get('/{batch}/{page}/image/{kind}')
def image(batch:str,page:str,kind:Literal['clean','returned','candidate','reviewed']):
    cfg=json.loads(get(key(batch,page,'source.json')))
    obj=cfg.get('images',{}).get(kind)
    if not obj and kind=='reviewed': obj=cfg.get('images',{}).get('candidate')
    if not isinstance(obj,str) or not obj.startswith(PREFIX+'/'): raise HTTPException(404,'Image key not registered')
    return Response(get(obj),media_type='image/png',headers={'Cache-Control':'no-store'})

@router.put('/{batch}/{page}/draft')
async def draft(batch:str,page:str,mask:UploadFile=File(...),expected_revision:int=Form(...)):
    cfgkey=key(batch,page,'source.json'); cfg=json.loads(get(cfgkey))
    if cfg.get('registration')!='accepted': raise HTTPException(409,'Registration not accepted')
    if cfg.get('approved'): raise HTTPException(409,'Approved mask is immutable')
    if expected_revision!=cfg.get('revision',0): raise HTTPException(409,'Stale revision; reload before saving')
    data=await mask.read()
    if len(data)>35_000_000: raise HTTPException(413,'Mask exceeds 35 MB')
    dims=png_shape(data); observed=get(cfg['images']['returned'])
    if dims!=png_shape(observed): raise HTTPException(422,'Mask dimensions differ from returned image')
    with Image.open(io.BytesIO(data)) as im:
        if im.mode not in ('L','1'): raise HTTPException(422,'Mask must be single-channel binary PNG')
        values=set(im.getdata())
        if not values.issubset({0,255}): raise HTTPException(422,'Mask must contain only 0 and 255')
    rev=cfg.get('revision',0)+1
    path=key(batch,page,f'revisions/{rev:06d}_{uuid.uuid4().hex}.png')
    put(path,data,'image/png')
    cfg['revision']=rev;cfg['images']['reviewed']=path;cfg['has_reviewed_mask']=True
    # The existing application should serialize manifest writes with its own lock/CAS.
    put(cfgkey,json.dumps(cfg,sort_keys=True).encode(),'application/json')
    put(key(batch,page,f'audit/revision_{rev:06d}.json'),json.dumps({'revision':rev,'sha256':hashlib.sha256(data).hexdigest(),'utc':datetime.now(timezone.utc).isoformat()}).encode(),'application/json')
    return {'revision':rev,'sha256':hashlib.sha256(data).hexdigest()}

@router.post('/{batch}/{page}/approve')
def approve(batch:str,page:str,expected_revision:int=Form(...),notes:str=Form(...)):
    cfgkey=key(batch,page,'source.json');cfg=json.loads(get(cfgkey))
    if cfg.get('registration')!='accepted' or not cfg.get('has_reviewed_mask'): raise HTTPException(409,'Registration and saved mask required')
    if cfg.get('revision')!=expected_revision: raise HTTPException(409,'Stale revision')
    if len(notes.strip())<5: raise HTTPException(422,'Review notes required')
    if cfg.get('approved'): raise HTTPException(409,'Already approved')
    cfg['approved']=True;cfg['approval_notes']=notes;cfg['approved_utc']=datetime.now(timezone.utc).isoformat()
    put(cfgkey,json.dumps(cfg,sort_keys=True).encode(),'application/json')
    return {'approved':True,'revision':expected_revision}
