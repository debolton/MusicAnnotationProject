from __future__ import annotations
import hashlib, io, json, re, threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import cv2

print(
    "CV2 IMPORT:",
    getattr(cv2, "__file__", None),
    getattr(cv2, "__version__", None),
    list(getattr(cv2, "__path__", [])),
    hasattr(cv2, "imdecode"),
    flush=True
)

import numpy as np
from botocore.exceptions import ClientError
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from typing import Annotated
from . import storage as store

router = APIRouter(prefix='/api/paired-scan-ingestion', tags=['paired-scan-ingestion'])

GUARD=threading.RLock()
MAX_FILE=35*1024*1024
MAX_PAGES=100
MAX_PIXELS=28_000_000
ALLOWED={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}
REG={'max_feature_dimension':1800,'sift_features':6000,'ratio_test':0.75,'ransac_threshold':3.0,'minimum_matches':20,'minimum_inliers':18,'minimum_inlier_percentage':55.0}
PREFIX='paired_scan_evidence/v1'

def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def ident(value: str) -> str:
    if not re.fullmatch(r'[a-f0-9]{32}', value):
        raise HTTPException(400, 'Invalid batch identifier')
    return value


def filename_stem(name: str) -> str:
    """Exact filename-stem matching; never infer page identity from ordering."""
    name = Path(name.replace('\\', '/')).name
    if Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(400, f'Unsupported image type: {name}')
    stem = Path(name).stem.strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,100}', stem) or stem in ('.', '..'):
        raise HTTPException(400, f'Unsafe filename stem: {stem}')
    return stem


def safe_key(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,100}', value) or value in ('.', '..'):
        raise HTTPException(400, 'Invalid page identity')
    return value


def grayscale(data: bytes) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None or a.ndim != 2 or a.size > MAX_PIXELS or min(a.shape) < 100:
        raise HTTPException(422, 'Unreadable, oversized or undersized image')
    return a


def png(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise HTTPException(500, 'Unable to encode image')
    return data.tobytes()


def aligned_pair(clean: np.ndarray, returned: np.ndarray):
    cs = min(1.0, REG['max_feature_dimension'] / max(clean.shape))
    rs = min(1.0, REG['max_feature_dimension'] / max(returned.shape))
    small_clean = cv2.resize(clean, None, fx=cs, fy=cs, interpolation=cv2.INTER_AREA)
    small_returned = cv2.resize(returned, None, fx=rs, fy=rs, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    sift = cv2.SIFT_create(nfeatures=REG['sift_features'], contrastThreshold=.015, edgeThreshold=15)
    rk, rd = sift.detectAndCompute(clahe.apply(small_returned), None)
    ck, cd = sift.detectAndCompute(clahe.apply(small_clean), None)
    if rd is None or cd is None:
        raise ValueError('Insufficient SIFT descriptors')
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=120))
    good = [m for pair in matcher.knnMatch(rd, cd, k=2)
            if len(pair) == 2 for m, n in [pair] if m.distance < REG['ratio_test'] * n.distance]
    if len(good) < REG['minimum_matches']:
        raise ValueError(f'Only {len(good)} feature matches')
    src = np.float32([rk[m.queryIdx].pt for m in good]) / rs
    dst = np.float32([ck[m.trainIdx].pt for m in good]) / cs
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, REG['ransac_threshold'],
                                    maxIters=15000, confidence=.999)
    if H is None or inliers is None or not np.isfinite(H).all():
        raise ValueError('Homography estimation failed')
    n = int(inliers.sum())
    percentage = 100.0 * n / len(good)
    aligned = cv2.warpPerspective(returned, H, (clean.shape[1], clean.shape[0]),
                                  flags=cv2.INTER_CUBIC, borderValue=255)
    # A separate human check is mandatory even when these heuristics pass.
    passed = n >= REG['minimum_inliers'] and percentage >= REG['minimum_inlier_percentage']
    return aligned, H, {'matches': len(good), 'inliers': n,
                         'inlier_percentage': round(percentage, 2),
                         'automatic_gate': 'PASS' if passed else 'REVIEW',
                         'registration_settings': REG}


def candidate_mask(clean: np.ndarray, aligned: np.ndarray):
    # Candidate only: never treated as authoritative without human review.
    diff = cv2.absdiff(clean, aligned)
    return np.where((diff > 35) & (aligned < 210), 255, 0).astype(np.uint8)


def review_preview(clean: np.ndarray, aligned: np.ndarray, mask: np.ndarray):
    rgb = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    rgb[mask > 0] = (60, 80, 225)
    return cv2.addWeighted(cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR), .55, rgb, .45, 0)


class Review(BaseModel):
    approved: bool
    notes: str = Field(min_length=5, max_length=2000)


class Prepare(BaseModel):
    expected_pages: list[str]


class Publish(BaseModel):
    lock_id: str



def object_path(batch_id, relative):
    return f'{PREFIX}/batches/{ident(batch_id)}/{relative}'

def read_obj(path):
    try:
        return store.get_bytes(path)
    except ClientError as exc:
        if exc.response.get('Error',{}).get('Code') in ('NoSuchKey','404','NotFound'):
            raise HTTPException(404,'Object not found') from exc
        raise HTTPException(503,'Object storage read failed') from exc

def write_obj(path, data, *, if_none=False, etag=None):
    args={'Bucket':store.settings.bucket,'Key':store.key(path),'Body':data,
          'Metadata':{'sha256':digest(data)}}
    if if_none: args['IfNoneMatch']='*'
    if etag is not None: args['IfMatch']=etag
    try:
        return store.client().put_object(**args)
    except ClientError as exc:
        if exc.response.get('ResponseMetadata',{}).get('HTTPStatusCode')==412:
            raise HTTPException(409,'Concurrent update or existing immutable object') from exc
        raise HTTPException(503,'Object storage write failed') from exc

def write_verified(path,data,**kwargs):
    write_obj(path,data,**kwargs)
    if digest(read_obj(path))!=digest(data):
        raise HTTPException(503,'S3 verification failed')

def load_manifest(batch_id):
    path=object_path(batch_id,'manifest.json')
    try:
        response=store.client().get_object(Bucket=store.settings.bucket,Key=store.key(path))
        return json.loads(response['Body'].read()),response['ETag']
    except ClientError as exc:
        if exc.response.get('Error',{}).get('Code') in ('NoSuchKey','404','NotFound'):
            raise HTTPException(404,'Batch not found') from exc
        raise HTTPException(503,'Manifest read failed') from exc

def save_manifest(batch_id,record,etag):
    write_verified(object_path(batch_id,'manifest.json'),canonical(record),etag=etag)

def page_record(m,page):
    result=m['pages'].get(safe_key(page))
    if result is None: raise HTTPException(404,'Page not found')
    return result

def page_path(batch_id,page,filename):
    return object_path(batch_id,f'pages/{safe_key(page)}/{filename}')

@router.post('/batches')
async def create_batch(name:Annotated[str,Form()],source_group:Annotated[str,Form()],
                       clean:Annotated[list[UploadFile],File()],returned:Annotated[list[UploadFile],File()],
                       edition:Annotated[str,Form()]=''):
    if not (1<=len(name.strip())<=120 and 1<=len(source_group.strip())<=120):
        raise HTTPException(422,'Batch name and source group required')
    if not clean or not returned or len(clean)>MAX_PAGES or len(returned)>MAX_PAGES:
        raise HTTPException(422,'Each set must contain 1 to 100 scans')
    sets={}
    for role,uploads in (('clean',clean),('returned',returned)):
        records={}
        for upload in uploads:
            stem=filename_stem(upload.filename or '')
            if stem in records: raise HTTPException(422,f'Duplicate {role} page stem: {stem}')
            data=await upload.read(MAX_FILE+1)
            if len(data)>MAX_FILE: raise HTTPException(413,'File exceeds 35 MB')
            grayscale(data)
            records[stem]=(upload.filename,data)
        sets[role]=records
    if set(sets['clean'])!=set(sets['returned']):
        raise HTTPException(422,{'message':'Filename stems must match exactly',
          'unmatched_clean':sorted(set(sets['returned'])-set(sets['clean'])),
          'unmatched_returned':sorted(set(sets['clean'])-set(sets['returned']))})
    batch_id=uuid4().hex
    pages={}
    for stem in sorted(sets['clean']):
        record={'status':'UPLOADED','review':None,'registration':None,'files':{},'pair_id':None}
        for role in ('clean','returned'):
            filename,data=sets[role][stem]
            path=page_path(batch_id,stem,f'{role}_original.bin')
            write_verified(path,data,if_none=True)
            record['files'][role]={'name':filename,'sha256':digest(data),'bytes':len(data),
                                   'path':f'pages/{stem}/{role}_original.bin'}
        pages[stem]=record
    m={'batch_id':batch_id,'name':name.strip(),'source_group':source_group.strip(),
       'edition':edition.strip()[:200],'created_utc':utc(),'state':'DRAFT','pages':pages,'lock_id':None,
       'storage_schema':'paired-scans-s3-v1','training_eligibility':'NOT_REVIEWED'}
    # Manifest last: orphaned objects from interrupted uploads are not visible as batches.
    write_verified(object_path(batch_id,'manifest.json'),canonical(m),if_none=True)
    return {'batch_id':batch_id,'pages':len(pages),'state':'DRAFT'}

@router.get('/batches')
def list_batches():
    results=[]
    try: paths=store.list_keys(f'{PREFIX}/batches')
    except Exception as exc: raise HTTPException(503,'Unable to list S3 batches') from exc
    for path in paths:
        if not re.fullmatch(re.escape(PREFIX)+r'/batches/[a-f0-9]{32}/manifest\.json',path):continue
        try:
            m=json.loads(read_obj(path))
            results.append({k:m[k] for k in ('batch_id','name','source_group','state','created_utc')} |
                           {'pages':len(m['pages'])})
        except (ValueError,KeyError):continue
    return {'batches':sorted(results,key=lambda x:x['created_utc'],reverse=True)}

@router.get('/batches/{batch_id}')
def get_batch(batch_id:str):
    m,_=load_manifest(batch_id)
    return {k:m[k] for k in ('batch_id','name','source_group','edition','state','lock_id')} | {
      'pages':[{'page':p,**{k:r[k] for k in ('status','registration','review','pair_id')}}
               for p,r in sorted(m['pages'].items())]}

@router.post('/batches/{batch_id}/align')
def align_batch(batch_id:str):
    with GUARD:
        m,etag=load_manifest(batch_id)
        if m['state']!='DRAFT':raise HTTPException(409,'Only draft batches may be aligned')
        for stem,r in m['pages'].items():
            if r['status']!='UPLOADED':continue
            try:
                clean=grayscale(read_obj(page_path(batch_id,stem,'clean_original.bin')))
                returned=grayscale(read_obj(page_path(batch_id,stem,'returned_original.bin')))
                aligned,H,diagnostics=aligned_pair(clean,returned)
                candidate=candidate_mask(clean,aligned)
                objects={'clean.png':png(clean),'returned_aligned.png':png(aligned),
                         'candidate_mask.png':png(candidate),
                         'overlay.png':png(review_preview(clean,aligned,candidate)),
                         'homography.json':canonical(H.tolist())}
                for filename,data in objects.items():
                    write_verified(page_path(batch_id,stem,filename),data)
                r['registration']=diagnostics
                r['status']='NEEDS_REVIEW' if diagnostics['automatic_gate']=='PASS' else 'REGISTRATION_REVIEW'
            except (ValueError,HTTPException,cv2.error) as exc:
                # Storage failure is not a registration failure; leave the batch retryable.
                if isinstance(exc,HTTPException) and exc.status_code>=500:raise
                r['status']='REGISTRATION_FAILED'
                r['registration']={'automatic_gate':'FAIL','error':str(exc)}
            save_manifest(batch_id,m,etag)
            m,etag=load_manifest(batch_id)
    return get_batch(batch_id)

@router.get('/batches/{batch_id}/pages/{page}/image/{kind}')
def image(batch_id:str,page:str,kind:str):
    m,_=load_manifest(batch_id);page_record(m,page)
    mapping={'clean':'clean.png','returned':'returned_aligned.png','candidate':'candidate_mask.png',
             'overlay':'overlay.png','reviewed':'authoritative_mask.png'}
    if kind not in mapping:raise HTTPException(404,'Unknown image kind')
    return Response(read_obj(page_path(batch_id,page,mapping[kind])),media_type='image/png',
                    headers={'Cache-Control':'no-store'})

@router.put('/batches/{batch_id}/pages/{page}/mask')
async def upload_mask(batch_id:str,page:str,mask:UploadFile=File(...)):
    with GUARD:
        m,etag=load_manifest(batch_id);r=page_record(m,page)
        if m['state']!='DRAFT':raise HTTPException(409,'Batch already prepared')
        if r['status'] not in ('NEEDS_REVIEW','REGISTRATION_REVIEW','REVIEWED'):
            raise HTTPException(409,'Align page first')
        data=await mask.read(MAX_FILE+1)
        if len(data)>MAX_FILE:raise HTTPException(413,'Mask exceeds size limit')
        raw=grayscale(data);clean=grayscale(read_obj(page_path(batch_id,page,'clean.png')))
        if raw.shape!=clean.shape:raise HTTPException(422,'Mask dimensions do not match')
        binary=np.where(raw>127,255,0).astype(np.uint8)
        encoded=png(binary)
        write_verified(page_path(batch_id,page,'authoritative_mask.png'),encoded)
        r['review']=None
        r['status']='NEEDS_REVIEW' if r['registration']['automatic_gate']=='PASS' else 'REGISTRATION_REVIEW'
        save_manifest(batch_id,m,etag)
        return {'page':page,'mask_sha256':digest(encoded),'status':r['status']}

@router.post('/batches/{batch_id}/pages/{page}/review')
def review_page(batch_id:str,page:str,decision:Review):
    with GUARD:
        m,etag=load_manifest(batch_id);r=page_record(m,page)
        if m['state']!='DRAFT':raise HTTPException(409,'Batch already prepared')
        if r['status'] not in ('NEEDS_REVIEW','REGISTRATION_REVIEW','REVIEWED'):
            raise HTTPException(409,'Align page first')
        if decision.approved and r['registration']['automatic_gate']!='PASS':
            raise HTTPException(409,'Registration gate failed')
        mask_hash=None
        if decision.approved:
            mask_hash=digest(read_obj(page_path(batch_id,page,'authoritative_mask.png')))
        r['review']={'approved':decision.approved,'notes':decision.notes,'reviewed_utc':utc(),
                     'mask_sha256':mask_hash}
        r['status']='REVIEWED' if decision.approved else 'NEEDS_REVIEW'
        save_manifest(batch_id,m,etag)
        return {'page':page,'status':r['status']}

def lock_payload(batch_id,m):
    entries=[]
    for page,r in sorted(m['pages'].items()):
        if r['status']!='REVIEWED' or not r['review'] or not r['review']['approved']:
            raise HTTPException(409,f'Page {page} not approved')
        files={}
        for filename in ('clean_original.bin','returned_original.bin','clean.png',
                         'returned_aligned.png','authoritative_mask.png','homography.json'):
            files[filename]=digest(read_obj(page_path(batch_id,page,filename)))
        if files['authoritative_mask.png']!=r['review']['mask_sha256']:
            raise HTTPException(409,f'Mask changed after review: {page}')
        entries.append({'page':page,'files':files,'registration':r['registration'],'review':r['review']})
    return {'schema':'paired-scans-v1','batch_id':batch_id,'source_group':m['source_group'],
            'edition':m['edition'],'pages':entries,'registration_settings':REG}

@router.post('/batches/{batch_id}/prepare')
def prepare_batch(batch_id:str,request:Prepare):
    with GUARD:
        m,etag=load_manifest(batch_id)
        if m['state'] not in ('DRAFT','PREPARED'):raise HTTPException(409,'Invalid state')
        if len(request.expected_pages)!=len(set(request.expected_pages)) or set(request.expected_pages)!=set(m['pages']):
            raise HTTPException(409,'Page roster mismatch')
        payload=lock_payload(batch_id,m)
        lock_id=digest(canonical(payload))
        lock_path=object_path(batch_id,f'locks/{lock_id}.json')
        lock_bytes=canonical({'lock_id':lock_id,'payload':payload})
        try:
            if read_obj(lock_path)!=lock_bytes:raise HTTPException(409,'Prepared lock conflict')
        except HTTPException as exc:
            if exc.status_code!=404:raise
            write_verified(lock_path,lock_bytes,if_none=True)
        m['lock_id']=lock_id;m['state']='PREPARED'
        save_manifest(batch_id,m,etag)
        return {'state':'PREPARED','lock_id':lock_id,'pages':len(payload['pages'])}

@router.post('/batches/{batch_id}/publish')
def publish_batch(batch_id:str,request:Publish):
    with GUARD:
        m,etag=load_manifest(batch_id)
        if m['state']!='PREPARED' or request.lock_id!=m['lock_id']:
            raise HTTPException(409,'Exact prepared lock required')
        lock=json.loads(read_obj(object_path(batch_id,f'locks/{request.lock_id}.json')))
        payload=lock['payload']
        if digest(canonical(payload))!=request.lock_id or payload!=lock_payload(batch_id,m):
            raise HTTPException(409,'Prepared evidence changed')
        release=f'{PREFIX}/releases/{request.lock_id}'
        # Retry-safe: verified identical objects are accepted, conflicting objects rejected.
        for entry in payload['pages']:
            page=entry['page'];files=entry['files']
            for filename,expected in files.items():
                source=read_obj(page_path(batch_id,page,filename))
                if digest(source)!=expected:raise HTTPException(409,'Source evidence changed')
                dest=f'{release}/pages/{page}/{filename}'
                try:
                    current=read_obj(dest)
                    if digest(current)!=expected:raise HTTPException(409,'Release object conflict')
                except HTTPException as exc:
                    if exc.status_code!=404:raise
                    write_verified(dest,source,if_none=True)
            pair_id=digest(canonical({'page':page,'files':files}))
            meta={'pair_id':pair_id,'page':page,'source_group':m['source_group'],
                  'edition':m['edition'],'registration':entry['registration'],
                  'review':entry['review'],'training_eligibility':'PENDING_DATASET_BUILDER_AUDIT',
                  'role':'paired_scan_evidence','files':files}
            metadata=canonical(meta);dest=f'{release}/pages/{page}/metadata.json'
            try:
                if read_obj(dest)!=metadata:raise HTTPException(409,'Release metadata conflict')
            except HTTPException as exc:
                if exc.status_code!=404:raise
                write_verified(dest,metadata,if_none=True)
            m['pages'][page]['pair_id']=pair_id
        marker=canonical({'lock_id':request.lock_id,'pages':len(payload['pages']),
                          'dataset_release':False,'model_training':False,'schema':'paired-scans-v1'})
        commit=f'{release}/COMMIT.json'
        try:
            if read_obj(commit)!=marker:raise HTTPException(409,'Commit marker conflict')
        except HTTPException as exc:
            if exc.status_code!=404:raise
            write_verified(commit,marker,if_none=True)
        m['state']='PUBLISHED';save_manifest(batch_id,m,etag)
        return {'state':'PUBLISHED','lock_id':request.lock_id,'object_prefix':release,
                'pages':len(payload['pages']),'dataset_release':False}
