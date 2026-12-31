"""CPU-only read-only C.2 typography diagnostic. No S3 writes."""
import io,json,hashlib,zipfile,csv
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from . import pprint_cohorts as cohort
from .pprint_assessment_image_index import make_verified_image_index
from app.a5_dataset_release import a5_native_pipeline as native
RUN_ID='0794c7d751b496641a111905d221510e48ec370d658e41b95cdfdf63ce284651'

def verified(s3,bucket,key,sha):
    if not isinstance(sha,str) or len(sha)!=64: raise ValueError('Missing SHA256 for '+key)
    data=cohort.get(s3,bucket,key,sha)
    return data

def clean_reference(s3,bucket,record,page):
    # Resolve exact published page from the already SHA-matched observed image.
    prefix='music_annotation_evidence/paired_scan_evidence/v1/releases/'
    key=record['observed']['key']
    if not key.startswith(prefix) or not key.endswith('/pages/'+page+'/returned_aligned.png'):
        raise ValueError('Unrecognised verified source identity')
    lock=key[len(prefix):].split('/')[0]
    native.committed(s3,bucket,lock)
    meta=native.metadata(s3,bucket,lock,page)
    files=native.verified_files(s3,bucket,lock,page,meta)
    candidates=[k for k in files if k in ('clean.png','original_clean.png','clean_aligned.png','original_clean_aligned.png','reference_clean.png')]
    if len(candidates)!=1: raise ValueError('Exactly one named clean reference required; available: '+','.join(sorted(files)))
    name=candidates[0]
    if hashlib.sha256(files[name]).hexdigest()!=meta['files'][name]: raise ValueError('Clean reference hash mismatch')
    image=cv2.imdecode(np.frombuffer(files[name],np.uint8),cv2.IMREAD_GRAYSCALE)
    if image is None: raise ValueError('Clean image decode failure')
    return image,lock,name,meta['files'][name]

def morphology(image,y,x,r=15):
    h,w=image.shape
    if y<r or x<r or y+r>=h or x+r>=w:return None
    patch=image[y-r:y+r+1,x-r:x+r+1]
    ink=(patch<180).astype(np.uint8)
    density=float(ink.mean())
    if density<0.025 or density>0.85:return None
    distance=cv2.distanceTransform(ink,cv2.DIST_L2,3)
    skel=cv2.morphologyEx(ink,cv2.MORPH_ERODE,np.ones((3,3),np.uint8))
    widths=2*distance[(ink>0)&(skel==0)]
    contours,_=cv2.findContours(ink,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    perim=sum(cv2.arcLength(c,True) for c in contours)
    return {'ink_fraction':density,'stroke_width_proxy':float(np.median(widths)) if widths.size else None,
            'edge_per_ink':float(perim/max(1,int(ink.sum())))}

def run(s3,bucket,run_id=RUN_ID,max_pages=40,rows_per_page=150):
    if not cohort.HEX.fullmatch(run_id):raise ValueError('Invalid run ID')
    if not 1<=max_pages<=100 or not 10<=rows_per_page<=500:raise ValueError('Invalid limits')
    base=cohort.RUNS+run_id+'/'
    commit=json.loads(cohort.get(s3,bucket,base+'COMMIT.json'))
    if commit.get('schema')!='pprint-development-run-v1':raise ValueError('Uncommitted training run')
    files=commit['files']; name='tables/oof_predictions.parquet'
    frame=pd.read_parquet(io.BytesIO(verified(s3,bucket,base+name,files[name])))
    required={'dataset_id','page','source_group','y','x','label','raw_print'}
    if not required.issubset(frame):raise ValueError('OOF columns missing')
    frame=frame[frame.label.isin([0,1,2])].copy()
    groups=frame.groupby(['dataset_id','page','source_group'],sort=True)
    doyen=[(k,g) for k,g in groups if str(k[2]).casefold()=='doyen']
    others=[(k,g) for k,g in groups if str(k[2]).casefold()!='doyen']
    # Deterministic comparator page selection, never cherry-pick individual pixels by prediction.
    selected=(doyen[:max_pages//2]+others[:max_pages-len(doyen[:max_pages//2])])
    if not doyen or not others:raise ValueError('Need Doyen and non-Doyen pages')
    index=make_verified_image_index(lambda:s3,bucket)
    rows=[];failures=[];pages=[]
    for (dataset,page,group),g in selected:
        dataset,page=str(dataset),str(page)
        try:
            ref=index(dataset,page)
            clean,lock,filename,clean_sha=clean_reference(s3,bucket,ref,page)
            observed_bytes=verified(s3,bucket,ref['observed']['key'],ref['observed']['sha256'])
            observed=cv2.imdecode(np.frombuffer(observed_bytes,np.uint8),cv2.IMREAD_GRAYSCALE)
            if observed is None or observed.shape!=clean.shape:raise ValueError('Image dimensions differ')
            # Clean-only morphology is not confounded by handwriting.
            # Annotation proximity proxy: observed-dark where clean-light; registration errors may mimic this.
            difference=((observed<180)&(clean>=210)).astype(np.uint8)
            near=cv2.dilate(difference,np.ones((11,11),np.uint8))>0
            stable=g[g.label.isin([0,1])]
            if stable.empty:continue
            sampled=stable.sample(n=min(rows_per_page,len(stable)),random_state=431,replace=False)
            count=0
            for r in sampled.itertuples(index=False):
                y,x=int(r.y),int(r.x)
                if not(0<=y<clean.shape[0] and 0<=x<clean.shape[1]):raise ValueError('OOF coordinate out of bounds')
                if int(r.label)!=1:continue # print-only morphology, avoid background dilution
                features=morphology(clean,y,x)
                if features is None:continue
                rows.append(dict(dataset_id=dataset,page=page,source_group=str(group),label=1,
                                 y=y,x=x,raw_print=float(r.raw_print),raw_print_error=float(r.raw_print)<0.5,
                                 near_observed_difference=bool(near[y,x]),**features))
                count+=1
            pages.append(dict(dataset_id=dataset,page=page,source_group=str(group),sampled_print_patches=count,
                              source_lock=lock,clean_filename=filename,clean_sha256=clean_sha))
        except Exception as exc:
            failures.append(dict(dataset_id=dataset,page=page,source_group=str(group),error=str(exc)))
    if not rows:raise ValueError('No verified clean-reference print patches; failures: '+json.dumps(failures[:4]))
    df=pd.DataFrame(rows)
    agg=df.groupby(['source_group','page','near_observed_difference'],dropna=False).agg(
        n=('raw_print','size'),raw_print_mean=('raw_print','mean'),raw_error_rate=('raw_print_error','mean'),
        stroke_width_proxy_median=('stroke_width_proxy','median'),edge_per_ink_median=('edge_per_ink','median'),
        ink_fraction_median=('ink_fraction','median')).reset_index()
    summary={'schema':'mart-doyen-typography-audit-v1','run_id':run_id,'diagnostic_only':True,
             'promotion_authorised':False,'sample_rows':len(df),'verified_pages':pages,'failures':failures,
             'limitations':['Morphology is measured on SHA-verified clean images, not on handwriting.',
             'Near observed difference is a proxy for annotation proximity and can include registration error.',
             'Sampling is per page; results are descriptive, not causal or pixel-IID inference.',
             'A failed or ambiguous source is excluded and explicitly reported.']}
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps(summary,indent=2))
        z.writestr('print_patches.csv',df.to_csv(index=False))
        z.writestr('page_strata.csv',agg.to_csv(index=False))
    return out.getvalue()
