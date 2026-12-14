"""Independent V8.2 Notebook 28 numerical replay against S3 paired scans.
No training/promotion. Audits a single page per invocation to bound memory.
"""
import hashlib, io, json
from datetime import datetime, timezone
import cv2
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from . import a5_native_pipeline as native
from . import a5_pprint_validation as integrity

router=APIRouter(prefix='/api/a5-native',tags=['V8.2F equivalence'])
PREFIX=integrity.PREFIX
CHANNELS=integrity.CHANNELS
class Request(BaseModel):
    dataset_id:str
    source_lock_id:str
    page:str

def get(s3,bucket,key,expected=None,limit=180_000_000):
    obj=s3.get_object(Bucket=bucket,Key=key)
    if obj.get('ContentLength',0)>limit:raise ValueError('Object too large: '+key)
    raw=obj['Body'].read(limit+1)
    if len(raw)>limit:raise ValueError('Object too large: '+key)
    if expected and hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('SHA mismatch: '+key)
    return raw

def decode(raw):
    a=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
    if a is None:raise ValueError('Unreadable image')
    return a

def canonical(obs,seed):
    """Notebook 28 plus canonical V7.8 geometry, independent of HF builder."""
    mask=cv2.dilate((seed>0).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    vis=(~mask)&(obs>=200)
    num=cv2.GaussianBlur(obs.astype(np.float32)*vis,(0,0),45.0)
    den=cv2.GaussianBlur(vis.astype(np.float32),(0,0),45.0)
    fallback=cv2.GaussianBlur(obs,(0,0),45.0)
    paper=np.clip(np.where(den>.02,num/np.maximum(den,1e-4),fallback),0,255).astype(np.uint8)
    norm=cv2.divide(obs,np.maximum(paper,1),scale=255)
    dark=((obs<190)&~mask).astype(np.uint8)
    horizontal=cv2.morphologyEx(dark*255,cv2.MORPH_OPEN,np.ones((1,35),np.uint8))>0
    vertical=cv2.morphologyEx(dark*255,cv2.MORPH_OPEN,np.ones((15,1),np.uint8))>0
    n,labels,stats,_=cv2.connectedComponentsWithStats(dark,8)
    compact=np.zeros(n,np.uint8)
    for i in range(1,n):
        w,h,area=stats[i,cv2.CC_STAT_WIDTH],stats[i,cv2.CC_STAT_HEIGHT],stats[i,cv2.CC_STAT_AREA]
        if 3<=area<=650 and w<=40 and h<=40:compact[i]=1
    k=np.ones((9,9),np.uint8)
    horizontal=cv2.dilate(horizontal.astype(np.uint8),k)>0
    vertical=cv2.dilate(vertical.astype(np.uint8),k)>0
    compact=cv2.dilate(compact[labels],k)>0
    preserve=mask&(horizontal|vertical|compact)&(obs<200)
    remove=mask&~preserve&(obs>=80)&(norm>=80)
    ambiguous=mask&~preserve&~remove
    arrays={'obs':obs,'norm':norm,'mask':mask.astype(np.uint8),
            'depth':cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5).astype(np.float32),
            'horizontal':horizontal.astype(np.uint8),'vertical':vertical.astype(np.uint8),
            'compact':compact.astype(np.uint8),'preserve':preserve.astype(np.uint8),
            'remove':remove.astype(np.uint8),'ambiguous':ambiguous.astype(np.uint8),
            'edge':(cv2.Canny(obs,70,170)>0).astype(np.uint8)}
    eligible=mask&(obs<200)&~preserve
    return arrays,eligible

def truth_at(clean,y,x):
    ink=cv2.adaptiveThreshold(clean,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,15)>0
    k=np.ones((3,3),np.uint8)
    near=cv2.dilate(ink.astype(np.uint8),k)>0
    eroded=cv2.erode(ink.astype(np.uint8),k)>0
    boundary=near^eroded
    return np.where(boundary[y,x],2,np.where(near[y,x],1,0)).astype(np.int8)

def patch(a,y,x):
    a=a.astype(np.float32)
    if a.shape[0]<=16 or a.shape[1]<=16:raise ValueError('Page too small for reflect padding')
    a=np.pad(a,16,mode='reflect')
    return a[y:y+33,x:x+33]

def compare(s3,bucket,request):
    dataset_id,lock,page=request.dataset_id,request.source_lock_id,request.page
    if not native.HEX.fullmatch(dataset_id):raise ValueError('Invalid dataset ID')
    commit=integrity.audit_dataset(s3,bucket,dataset_id)
    if commit['integrity_verdict']!='PASS':raise ValueError('Integrity audit must PASS first')
    dbase=PREFIX+dataset_id+'/'
    lockdoc=json.loads(get(s3,bucket,dbase+'observable_lock.json'))
    record=next((r for r in lockdoc['pages'] if r['page']==page),None)
    if record is None:raise ValueError('Page absent from dataset lock')
    src=native.metadata(s3,bucket,lock,page)
    native.approved(src,page)
    files=native.verified_files(s3,bucket,lock,page,src)
    # Distinguish encoded PNG identity from decoded pixel identity.
    # A re-encoded PNG may differ byte-for-byte without changing pixels.
    file_checks={}
    for name,source_name,record_name in (
        ('observed','returned_aligned.png','observed_sha256'),
        ('reviewed_mask','authoritative_mask.png','reviewed_mask_sha256')):
        actual=hashlib.sha256(files[source_name]).hexdigest()
        expected=record.get(record_name)
        file_checks[name]={'original_file_sha256':actual,
                           'locked_builder_file_sha256':expected,
                           'file_hash_equal':bool(expected and actual==expected)}
    obs=decode(files['returned_aligned.png'])
    seed=decode(files['authoritative_mask.png'])
    if obs.shape!=seed.shape:raise ValueError('Observed/seed mismatch')
    archive=f'observable_channel_cache/{page}/observable_channels.npz'
    raw=get(s3,bucket,dbase+archive)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        saved={k:z[k] for k in CHANNELS}
    pixel_checks={}
    # 'obs' is the decoded aligned image, while 'mask' is the prepared
    # dilation-2 mask. Never compare an undilated seed to a prepared mask.
    prepared=cv2.dilate((seed>0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    for name,original,stored in (
        ('observed',obs,saved['obs']),
        ('prepared_mask',prepared,saved['mask'])):
        equal_shape=original.shape==stored.shape
        equal_dtype=original.dtype==stored.dtype
        count=int(np.count_nonzero(original!=stored)) if equal_shape else None
        pixel_checks[name]={'shape_equal':bool(equal_shape),
                            'dtype_equal':bool(equal_dtype),
                            'pixel_equal':bool(equal_shape and equal_dtype and count==0),
                            'mismatched_pixels':count,
                            'original_semantic_sha256':integrity.array_digest(original),
                            'stored_semantic_sha256':integrity.array_digest(stored)}
    pixel_identity=all(v['pixel_equal'] for v in pixel_checks.values())
    if not pixel_identity:
        # Do not compare channels from different source pixels. Return an
        # explicit diagnostic, rather than treating it as a model failure.
        return {'schema':'v82-independent-page-equivalence-v2',
                'dataset_id':dataset_id,'source_lock_id':lock,'page':page,
                'file_identity':file_checks,'pixel_identity':pixel_checks,
                'file_hash_mismatch_only':False,
                'first_failed_stage':'source_pixel_identity',
                'numerical_equivalence':'BLOCKED_SOURCE_PIXELS_DIFFER',
                'labels':'NOT_TESTED','patches':'NOT_TESTED','stages':[],
                'training_authorised':False,
                'created_utc':datetime.now(timezone.utc).isoformat()}
    ref,eligible=canonical(obs,seed)
    stages=[];first=None
    for name in CHANNELS:
        a,b=ref[name],saved[name]
        same=a.shape==b.shape and a.dtype==b.dtype and np.array_equal(a,b)
        if a.shape==b.shape:
            mismatch=int(np.count_nonzero(a!=b))
            maximum=float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64))))
        else:mismatch=None;maximum=None
        stages.append({'stage':'channel_'+name,'exact':bool(same),'mismatched_pixels':mismatch,'max_abs_difference':maximum})
        if not same and first is None:first='channel_'+name
    coords=f'observable_channel_cache/{page}/eligible_centres.npz'
    with np.load(io.BytesIO(get(s3,bucket,dbase+coords)),allow_pickle=False) as z:
        sy,sx=z['y'],z['x']
    ry,rx=np.where(eligible)
    coords_ok=np.array_equal(sy,ry) and np.array_equal(sx,rx)
    stages.append({'stage':'eligible_coordinates','exact':bool(coords_ok),'reference_count':len(ry),'stored_count':len(sy)})
    if not coords_ok and first is None:first='eligible_coordinates'
    # Compare truth only after observable stage is recomputed, never as a feature.
    labels_status='BLOCKED_BY_OBSERVABLE_MISMATCH' if first else 'NOT_TESTED'
    patch_status='BLOCKED_BY_OBSERVABLE_MISMATCH' if first else 'NOT_TESTED'
    if first is None:
        clean=decode(files['clean.png'])
        if clean.shape!=obs.shape:raise ValueError('Clean reference shape mismatch')
        frame=pd.read_parquet(io.BytesIO(get(s3,bucket,dbase+'eligible_pixel_manifest.parquet')))
        frame=frame[frame.page==page].sort_values(['y','x'])
        labels=truth_at(clean,ry,rx)
        label_ok=(np.array_equal(frame.y.to_numpy(),ry) and np.array_equal(frame.x.to_numpy(),rx)
                  and np.array_equal(frame.label.to_numpy(),labels))
        labels_status='PASS' if label_ok else 'FAIL'
        stages.append({'stage':'labels','exact':bool(label_ok),'rows':len(labels),
                       'label_mismatches':int(np.count_nonzero(frame.label.to_numpy()!=labels)) if len(frame)==len(labels) else None})
        if not label_ok:first='labels'
        # Compare deterministic centre patches, independent of cached patch loader.
        picks=np.unique(np.linspace(0,len(ry)-1,min(12,len(ry)),dtype=int)) if len(ry) else []
        patch_ok=True
        for i in picks:
            y,x=int(ry[i]),int(rx[i])
            for k in CHANNELS:
                a=patch(ref[k],y,x);b=patch(saved[k],y,x)
                if k in ('obs','norm'):a/=np.float32(255);b/=np.float32(255)
                if not np.array_equal(a,b):patch_ok=False;break
            if not patch_ok:break
        patch_status='PASS' if patch_ok else 'FAIL'
        stages.append({'stage':'patches','exact':patch_ok,'centres_tested':len(picks)})
        if not patch_ok and first is None:first='patches'
    return {'schema':'v82-independent-page-equivalence-v2','dataset_id':dataset_id,
            'source_lock_id':lock,'page':page,'first_failed_stage':first,
            'file_identity':file_checks,'pixel_identity':pixel_checks,
            'file_hash_mismatch_only':bool(pixel_identity and not all(v['file_hash_equal'] for v in file_checks.values())),
            'numerical_equivalence':'PASS' if first is None and labels_status=='PASS' and patch_status=='PASS' else 'FAIL',
            'labels':labels_status,'patches':patch_status,'stages':stages,
            'training_authorised':False,'created_utc':datetime.now(timezone.utc).isoformat()}

@router.post('/validate-pprint-v82')
def validate(req:Request):
    try:
        s3,bucket=native.connection();report=compare(s3,bucket,req)
        raw=json.dumps(report,indent=2).encode()
        key='music_annotation_evidence/v89_p_print/audits/'+req.dataset_id+'/v82_'+hashlib.sha256(raw).hexdigest()+'.json'
        s3.put_object(Bucket=bucket,Key=key,Body=raw,ContentType='application/json')
        report['report_s3_key']=key
        return report
    except HTTPException:raise
    except Exception as exc:raise HTTPException(422,f'V8.2 replay blocked: {type(exc).__name__}: {exc}') from exc
