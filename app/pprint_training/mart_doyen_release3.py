"""MART Release 3: read-only CPU Doyen audit. No training, promotion, or S3 writes."""
import io, json, zipfile, hashlib, csv
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from .mart_doyen_11channel import read_oof, get_cache, RUN_ID, verified, csv_bytes
from . import pprint_cohorts as cohorts

SOURCE_PREFIX='music_annotation_evidence/paired_scan_evidence/v1/releases/'

RECON_PREFIX = 'music_annotation_evidence/v89_p_print/reconciliation/v1/'

def source_evidence(s3,bucket,dataset_id,page):
    """Resolve dataset and exact page through the V8.9 reconciliation record."""
    import re
    from ..a5_dataset_release import a5_native_pipeline as native
    if not re.fullmatch(r'[0-9a-f]{64}',str(dataset_id)):
        raise ValueError('Invalid dataset identity')
    if '/' in str(page) or '..' in str(page):
        raise ValueError('Invalid page identity')
    record_key=RECON_PREFIX+dataset_id+'.json'
    record=json.loads(s3.get_object(Bucket=bucket,Key=record_key)['Body'].read())
    if record.get('schema')!='a5-pprint-reconciliation-v1' or record.get('dataset_id')!=dataset_id or record.get('verified') is not True:
        raise ValueError('RECONCILIATION_IDENTITY_UNVERIFIED')
    selected=record.get('selected_pages')
    if not isinstance(selected,list) or selected.count(page)!=1:
        raise ValueError('RECONCILIATION_PAGE_NOT_SELECTED')
    lock=record.get('source_lock')
    if not isinstance(lock,str) or not re.fullmatch(r'[0-9a-f]{64}',lock):
        raise ValueError('RECONCILIATION_SOURCE_LOCK_INVALID')
    native.committed(s3,bucket,lock)
    meta=native.metadata(s3,bucket,lock,page)
    if meta.get('review',{}).get('approved') is not True:
        raise ValueError('SOURCE_MASK_NOT_REVIEW_APPROVED')
    files=meta['files']
    if meta['review'].get('mask_sha256')!=files.get('authoritative_mask.png'):
        raise ValueError('SOURCE_MASK_REVIEW_HASH_MISMATCH')
    base=native.release_prefix(lock)+'pages/'+page+'/'
    def load(name):
        sha=files.get(name)
        if not isinstance(sha,str) or not re.fullmatch(r'[0-9a-f]{64}',sha):
            raise ValueError('SOURCE_HASH_MISSING:'+name)
        raw=verified(s3,bucket,base+name,sha)
        img=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_UNCHANGED)
        if img is None or img.ndim!=2 or img.dtype!=np.uint8:
            raise ValueError('SOURCE_IMAGE_INVALID:'+name)
        return img,{'key':base+name,'sha256':sha}
    clean,cp=load('clean.png')
    mask,mp=load('authoritative_mask.png')
    observed,op=load('returned_aligned.png')
    if clean.shape!=mask.shape or observed.shape!=clean.shape or not np.isin(mask,[0,255]).all():
        raise ValueError('SOURCE_MASK_SHAPE_OR_BINARY_INVALID')
    return clean,mask,observed,{'observed':op,'source_lock':lock,'reconciliation_key':record_key,'clean':cp,'reviewed_mask':mp,'metadata_key':base+'metadata.json','mask_role':'approved_authoritative_mask'}

def symbol_candidates(clean):
    """Conservative geometry classes, not verified semantic musical symbols."""
    ink=cv2.adaptiveThreshold(clean,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,15)
    n,labels,stats,centroids=cv2.connectedComponentsWithStats(ink,8)
    out=[]
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i]); ratio=w/max(1,h)
        if area<6 or w<2 or h<2:continue
        if w>=35 and h<=5:kind='horizontal_line_candidate'
        elif h>=22 and w<=6:kind='vertical_line_candidate'
        elif 5<=w<=28 and 4<=h<=23 and .45<=ratio<=2.6:kind='compact_symbol_candidate'
        else:continue
        out.append((x,y,w,h,kind))
    return out

def polarity_audit(clean,observed,mask):
    """Report both polarities, but never infer annotation truth from authority alone."""
    active=mask==255
    delta=cv2.absdiff(observed,clean)
    changed=delta>=40  # diagnostic threshold; registration can produce false differences
    def rate(a):
        return float(changed[a].mean()) if np.any(a) else None
    return {'schema':'mart-mask-polarity-diagnostic-v1','mask_255_fraction':float(active.mean()),
            'mask_0_fraction':float((~active).mean()),'difference_threshold':40,
            'difference_rate_mask_255':rate(active),'difference_rate_mask_0':rate(~active),
            'contract':'255=authorised intervention; 0=outside authority',
            'polarity_verdict':'CONTRACT_255_ACTIVE_NOT_INDEPENDENT_ANNOTATION_TRUTH',
            'note':'Observed-clean differences may include registration artefacts.'}

def stratum(mask,clean,observed,y,x,radius=16):
    """Conservative annotation proxy: positive observed-clean excess within authority.
    Unknown regions are UNRESOLVED, not falsely labelled annotation-free.
    """
    if mask is None or observed is None:return 'UNRESOLVED'
    y0=max(0,y-radius);y1=min(mask.shape[0],y+radius+1)
    x0=max(0,x-radius);x1=min(mask.shape[1],x+radius+1)
    # A difference is suggestive, not proof of handwriting.
    diff=cv2.absdiff(observed[y0:y1,x0:x1],clean[y0:y1,x0:x1])>=40
    candidate=(mask[y0:y1,x0:x1]==255)&diff
    if candidate[y-y0,x-x0]:
        return 'DIFFERENCE_OVERLAP_PROXY'
    if candidate.any():return 'DIFFERENCE_NEAR_PROXY'
    return 'NO_DETECTED_DIFFERENCE_UNVERIFIED'

def audit(s3,bucket,run_id=RUN_ID,max_pages=40):
    oof,provenance=read_oof(s3,bucket,run_id)
    oof=oof[oof.label.isin([0,1])].copy()
    oof['error']=np.where(oof.label.eq(1),oof.raw_print.lt(.5),oof.raw_print.ge(.5))
    oof['is_doyen']=oof.source_group.astype(str).str.contains('doyen',case=False,regex=False)
    if not oof.is_doyen.any():raise ValueError('Doyen absent from OOF')
    groups=list(oof.groupby(['dataset_id','page'],sort=True))
    doyen=[p for p in groups if p[1].is_doyen.any()]
    others=[p for p in groups if not p[1].is_doyen.any()]
    chosen=(doyen+others)[:max_pages]
    page_rows=[];samples=[];matches=[];failures=[];source_prov=[];polarity_rows=[]
    # All eligible OOF rows are counted, not a balanced sample.
    for (dataset,page),rows in chosen:
        dataset=str(dataset);page=str(page)
        for label in (0,1):
            part=rows[rows.label.eq(label)]
            if len(part):page_rows.append(dict(dataset_id=dataset,page=page,source_group=str(rows.source_group.iloc[0]),label=int(label),n=int(len(part)),errors=int(part.error.sum()),error_rate=float(part.error.mean()),definition='raw_print >= 0.5 predicts PRINT; label 2 excluded'))
        try:
            clean,mask,observed,sp=source_evidence(s3,bucket,dataset,page)
            channels,cp=get_cache(s3,bucket,dataset,page)
            if clean.shape!=mask.shape or clean.shape!=next(iter(channels.values())).shape:raise ValueError('Verified image/channel dimensions differ')
            source_prov.append(dict(dataset_id=dataset,page=page,**sp,channel=cp))
            polarity_rows.append(dict(dataset_id=dataset,page=page,**polarity_audit(clean,observed,mask)))
            candidates=symbol_candidates(clean)
            # Match OOF coordinates to the smallest plausible geometric component.
            # No claim that a component is an actual notehead/stem/staff line.
            selected=rows[rows.label.eq(1)].sort_values(['y','x']).iloc[::max(1,len(rows)//250)]
            for row in selected.itertuples():
                y,x=int(row.y),int(row.x)
                if not (0<=y<clean.shape[0] and 0<=x<clean.shape[1]):continue
                possible=[c for c in candidates if c[0]<=x<c[0]+c[2] and c[1]<=y<c[1]+c[3]]
                kind=possible[0][4] if len(possible)==1 else 'UNRESOLVED'
                proximity=stratum(mask,clean,observed,y,x)
                record=dict(dataset_id=dataset,page=page,source_group=str(row.source_group),x=x,y=y,symbol_proxy=kind,annotation_proximity=proximity,ambiguous_active=int(channels['ambiguous'][y,x]>0),raw_print=float(row.raw_print),error=int(row.error),clean_intensity=int(clean[y,x]))
                samples.append(record)
                if kind!='UNRESOLVED':matches.append(record)
        except Exception as exc:
            failures.append(dict(dataset_id=dataset,page=page,error=str(exc)))
    # Group by symbol-proxy AND proximity. Never compare unmatched categories.
    comparison=[]
    if matches:
        df=pd.DataFrame(matches);df['is_doyen']=df.source_group.str.contains('doyen',case=False,regex=False)
        for (kind,proximity),g in df.groupby(['symbol_proxy','annotation_proximity']):
            a=g[g.is_doyen];b=g[~g.is_doyen]
            if len(a)<5 or len(b)<5:continue
            comparison.append(dict(symbol_proxy=kind,annotation_proximity=proximity,doyen_n=len(a),other_n=len(b),doyen_ambiguous_rate=float(a.ambiguous_active.mean()),other_ambiguous_rate=float(b.ambiguous_active.mean()),doyen_error_rate=float(a.error.mean()),other_error_rate=float(b.error.mean()),status='DESCRIPTIVE_GEOMETRY_PROXY_NOT_SEMANTICALLY_VERIFIED'))
    status='INCONCLUSIVE' if failures or not comparison else 'DESCRIPTIVE_COMPARISON_AVAILABLE'
    outputs={'summary.json':json.dumps({'schema':'mart-doyen-release3-v1','run_id':run_id,'pages_requested':len(chosen),'pages_verified':len(source_prov),'pages_failed':len(failures),'matched_strata':len(comparison),'verdict':status,'note':'Error rates use all committed eligible OOF rows on each included page; component classes are geometry proxies, not confirmed musical symbols.'},indent=2).encode(),
      'provenance.json':json.dumps({'oof':provenance,'verified_sources':source_prov},indent=2).encode(),
      'page_level_results.csv':csv_bytes(page_rows),'annotation_proximity.csv':csv_bytes(samples),'mask_polarity_audit.csv':csv_bytes(polarity_rows),
      'matched_symbol_comparison.csv':csv_bytes(comparison),'source_failures.csv':csv_bytes(failures),
      'audit_decision.json':json.dumps({'verdict':status,'semantic_symbol_recognition':'NOT_VERIFIED','checkpoint_replay':'NOT_RUN','training_authorised':False},indent=2).encode()}
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in outputs.items():z.writestr(name,data)
    return out.getvalue()
