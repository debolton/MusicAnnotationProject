"""MART Release 3: read-only CPU Doyen audit. No training, promotion, or S3 writes."""
import io, json, zipfile, hashlib, csv
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from .mart_doyen_11channel import read_oof, get_cache, RUN_ID, verified, csv_bytes
from . import pprint_cohorts as cohorts

SOURCE_PREFIX='music_annotation_evidence/paired_scan_evidence/v1/releases/'

def source_evidence(s3,bucket,dataset_id,page):
    """Resolve source only through committed dataset metadata; no fuzzy S3 page matching."""
    commit=cohorts.committed(s3,bucket,dataset_id)
    files=commit['files']
    manifest_keys=[k for k in files if k.endswith('dataset_manifest.json') or k.endswith('manifest.json')]
    if len(manifest_keys)!=1: raise ValueError('Dataset manifest identity unavailable')
    manifest=json.loads(verified(s3,bucket,cohorts.DATASETS+dataset_id+'/'+manifest_keys[0],files[manifest_keys[0]]))
    entries=manifest.get('pages',[])
    if isinstance(entries,dict): entries=list(entries.values())
    matches=[e for e in entries if str(e.get('page'))==str(page)]
    if len(matches)!=1: raise ValueError('Dataset page to source mapping unavailable')
    e=matches[0]
    lock=e.get('source_lock') or e.get('lock_id') or manifest.get('source_lock')
    if not lock: raise ValueError('Source lock missing from committed dataset manifest')
    prefix=SOURCE_PREFIX+str(lock)+'/'
    published=json.loads(s3.get_object(Bucket=bucket,Key=prefix+'COMMIT.json')['Body'].read())
    if published.get('lock_id')!=lock: raise ValueError('Source lock identity mismatch')
    key=prefix+'pages/'+str(page)+'/metadata.json'
    meta=json.loads(s3.get_object(Bucket=bucket,Key=key)['Body'].read())
    mapping=meta.get('files') or {}
    def choose(names):
        found=[]
        for name in names:
            val=mapping.get(name)
            if isinstance(val,dict) and val.get('sha256') and val.get('key'):found.append((val['key'],val['sha256']))
            elif isinstance(val,str) and len(val)==64:found.append((prefix+'pages/'+str(page)+'/'+name,val))
        if len(found)!=1:raise ValueError('Exactly one verified '+str(names)+' required, found '+str(len(found)))
        raw=verified(s3,bucket,*found[0]);image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
        if image is None:raise ValueError('Undecodable source image')
        return image,dict(key=found[0][0],sha256=found[0][1])
    clean,cp=choose(('clean.png','clean_aligned.png','original_clean.png'))
    mask,mp=choose(('reviewed_mask.png','mask_approved.png','reviewed_seed.png','mask.png'))
    return clean,mask,{'source_lock':lock,'clean':cp,'reviewed_mask':mp,'metadata_key':key}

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

def stratum(mask,y,x,radius=16):
    if mask is None:return 'UNRESOLVED'
    if mask[y,x]>0:return 'OVERLAP'
    y0=max(0,y-radius);y1=min(mask.shape[0],y+radius+1)
    x0=max(0,x-radius);x1=min(mask.shape[1],x+radius+1)
    return 'NEAR' if np.any(mask[y0:y1,x0:x1]>0) else 'ISOLATED'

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
    page_rows=[];samples=[];matches=[];failures=[];source_prov=[]
    # All eligible OOF rows are counted, not a balanced sample.
    for (dataset,page),rows in chosen:
        dataset=str(dataset);page=str(page)
        for label in (0,1):
            part=rows[rows.label.eq(label)]
            if len(part):page_rows.append(dict(dataset_id=dataset,page=page,source_group=str(rows.source_group.iloc[0]),label=int(label),n=int(len(part)),errors=int(part.error.sum()),error_rate=float(part.error.mean()),definition='raw_print >= 0.5 predicts PRINT; label 2 excluded'))
        try:
            clean,mask,sp=source_evidence(s3,bucket,dataset,page)
            channels,cp=get_cache(s3,bucket,dataset,page)
            if clean.shape!=mask.shape or clean.shape!=next(iter(channels.values())).shape:raise ValueError('Verified image/channel dimensions differ')
            source_prov.append(dict(dataset_id=dataset,page=page,**sp,channel=cp))
            candidates=symbol_candidates(clean)
            # Match OOF coordinates to the smallest plausible geometric component.
            # No claim that a component is an actual notehead/stem/staff line.
            selected=rows[rows.label.eq(1)].sort_values(['y','x']).iloc[::max(1,len(rows)//250)]
            for row in selected.itertuples():
                y,x=int(row.y),int(row.x)
                if not (0<=y<clean.shape[0] and 0<=x<clean.shape[1]):continue
                possible=[c for c in candidates if c[0]<=x<c[0]+c[2] and c[1]<=y<c[1]+c[3]]
                kind=possible[0][4] if len(possible)==1 else 'UNRESOLVED'
                proximity=stratum(mask,y,x)
                record=dict(dataset_id=dataset,page=page,source_group=str(row.source_group),x=x,y=y,symbol_proxy=kind,annotation_proximity=proximity,ambiguous_active=int(channels["ambiguous"][y,x]>0),raw_print=float(row.raw_print),error=int(row.error),clean_intensity=int(clean[y,x]))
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
      'page_level_results.csv':csv_bytes(page_rows),'annotation_proximity.csv':csv_bytes(samples),
      'matched_symbol_comparison.csv':csv_bytes(comparison),'source_failures.csv':csv_bytes(failures),
      'audit_decision.json':json.dumps({'verdict':status,'semantic_symbol_recognition':'NOT_VERIFIED','checkpoint_replay':'NOT_RUN','training_authorised':False},indent=2).encode()}
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in outputs.items():z.writestr(name,data)
    return out.getvalue()
