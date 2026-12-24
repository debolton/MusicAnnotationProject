"""MART Release 3 CPU-only diagnostics. Source lineage is verified, never guessed."""
import io, json, zipfile
import numpy as np
import pandas as pd
import cv2
from .mart_doyen_11channel import read_oof, get_cache, RUN_ID, verified, csv_bytes
from . import pprint_cohorts as cohorts


def source_evidence(s3, bucket, dataset_id, page):
    """Resolve only explicitly committed page lineage. The v89 dataset manifest has no page map.

    The optional committed source_identity.json is the authoritative mapping when
    present. Do not search by filename or silently use the CNN mask as reviewed truth.
    """
    dataset = cohorts.committed(s3, bucket, dataset_id)
    files = dataset['files']
    rel = 'source_identity.json'
    if rel not in files:
        raise ValueError('SOURCE_LINEAGE_NOT_COMMITTED: v89 dataset_manifest.json has no page-to-source mapping; source_identity.json absent from dataset COMMIT')
    mapping = json.loads(verified(s3, bucket, cohorts.DATASETS + dataset_id + '/' + rel, files[rel]))
    entries = mapping.get('pages')
    if not isinstance(entries, list):
        raise ValueError('SOURCE_LINEAGE_SCHEMA_UNSUPPORTED: expected explicit pages list in committed source_identity.json')
    matches = [e for e in entries if isinstance(e, dict) and e.get('page') == page]
    if len(matches) != 1:
        raise ValueError('SOURCE_LINEAGE_UNRESOLVED: expected exactly one committed source identity for page')
    entry = matches[0]
    assets = []
    for field in ('clean', 'reviewed_mask'):
        record = entry.get(field)
        if not isinstance(record, dict) or not record.get('key') or not record.get('sha256'):
            raise ValueError('SOURCE_LINEAGE_INCOMPLETE: missing verified ' + field)
        key = record['key']
        if not key.startswith('music_annotation_evidence/paired_scan_evidence/v1/releases/'):
            raise ValueError('SOURCE_LINEAGE_INVALID_PREFIX: ' + field)
        raw = verified(s3, bucket, key, record['sha256'])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError('SOURCE_IMAGE_UNDECODABLE: ' + field)
        assets.append(img)
    return assets[0], assets[1], {'dataset_id': dataset_id, 'page': page, 'source_identity_key': cohorts.DATASETS + dataset_id + '/' + rel, 'source_identity_sha256': files[rel], 'assets': {k: entry[k] for k in ('clean','reviewed_mask')}}


def symbol_candidates(clean):
    ink = cv2.adaptiveThreshold(clean,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,15)
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink,8)
    out=[]
    for i in range(1,n):
        x,y,w,h,area=map(int,stats[i]); ratio=w/max(1,h)
        if area<6 or w<2 or h<2: continue
        if w>=35 and h<=5: kind='horizontal_line_candidate'
        elif h>=22 and w<=6: kind='vertical_line_candidate'
        elif 5<=w<=28 and 4<=h<=23 and .45<=ratio<=2.6: kind='compact_symbol_candidate'
        else: continue
        out.append((x,y,w,h,kind))
    return out


def stratum(mask,y,x,radius=16):
    if mask[y,x]>0:return 'OVERLAP'
    return 'NEAR' if np.any(mask[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]>0) else 'ISOLATED'


def audit(s3,bucket,run_id=RUN_ID,max_pages=40):
    oof, provenance=read_oof(s3,bucket,run_id)
    oof=oof[oof.label.isin([0,1])].copy()
    oof['error']=np.where(oof.label.eq(1),oof.raw_print.lt(.5),oof.raw_print.ge(.5))
    oof['is_doyen']=oof.source_group.astype(str).str.contains('doyen',case=False,regex=False)
    if not oof.is_doyen.any():raise ValueError('Doyen absent from OOF')
    groups=list(oof.groupby(['dataset_id','page'],sort=True))
    doyen=[p for p in groups if p[1].is_doyen.any()]
    others=[p for p in groups if not p[1].is_doyen.any()]
    chosen=(doyen+others)[:max_pages]
    page_rows=[];samples=[];matches=[];failures=[];source_prov=[]
    # UNCHANGED C.2 population calculation from Release 3.
    for (dataset,page),rows in chosen:
        dataset=str(dataset);page=str(page)
        for label in (0,1):
            part=rows[rows.label.eq(label)]
            if len(part):page_rows.append(dict(dataset_id=dataset,page=page,source_group=str(rows.source_group.iloc[0]),label=int(label),n=int(len(part)),errors=int(part.error.sum()),error_rate=float(part.error.mean()),definition='raw_print >= 0.5 predicts PRINT; label 2 excluded'))
        try:
            clean,mask,sp=source_evidence(s3,bucket,dataset,page)
            channels,cp=get_cache(s3,bucket,dataset,page)
            if clean.shape!=mask.shape or clean.shape!=channels['obs'].shape:raise ValueError('Verified image/channel dimensions differ')
            source_prov.append(dict(dataset_id=dataset,page=page,**sp,channel=cp))
            candidates=symbol_candidates(clean)
            selected=rows[rows.label.eq(1)].sort_values(['y','x']).iloc[::max(1,len(rows)//250)]
            for row in selected.itertuples():
                y,x=int(row.y),int(row.x)
                if not (0<=y<clean.shape[0] and 0<=x<clean.shape[1]):continue
                possible=[c for c in candidates if c[0]<=x<c[0]+c[2] and c[1]<=y<c[1]+c[3]]
                kind=possible[0][4] if len(possible)==1 else 'UNRESOLVED'
                record=dict(dataset_id=dataset,page=page,source_group=str(row.source_group),x=x,y=y,symbol_proxy=kind,annotation_proximity=stratum(mask,y,x),ambiguous_active=int(channels['ambiguous'][y,x]>0),raw_print=float(row.raw_print),error=int(row.error),clean_intensity=int(clean[y,x]))
                samples.append(record)
                if kind!='UNRESOLVED':matches.append(record)
        except Exception as exc:
            failures.append(dict(dataset_id=dataset,page=page,error=str(exc)))
    comparison=[]
    if matches:
        df=pd.DataFrame(matches);df['is_doyen']=df.source_group.str.contains('doyen',case=False,regex=False)
        for (kind,proximity),g in df.groupby(['symbol_proxy','annotation_proximity']):
            a=g[g.is_doyen];b=g[~g.is_doyen]
            if len(a)<5 or len(b)<5:continue
            comparison.append(dict(symbol_proxy=kind,annotation_proximity=proximity,doyen_n=len(a),other_n=len(b),doyen_ambiguous_rate=float(a.ambiguous_active.mean()),other_ambiguous_rate=float(b.ambiguous_active.mean()),doyen_error_rate=float(a.error.mean()),other_error_rate=float(b.error.mean()),status='DESCRIPTIVE_GEOMETRY_PROXY_NOT_SEMANTICALLY_VERIFIED'))
    status='INCONCLUSIVE' if failures or not comparison else 'DESCRIPTIVE_COMPARISON_AVAILABLE'
    outputs={'summary.json':json.dumps({'schema':'mart-doyen-release3-resolver-v2','run_id':run_id,'pages_requested':len(chosen),'pages_verified':len(source_prov),'pages_failed':len(failures),'matched_strata':len(comparison),'verdict':status,'note':'C.2 page rates unchanged. Source lineage requires an explicitly committed per-page identity.'},indent=2).encode(),
        'provenance.json':json.dumps({'oof':provenance,'verified_sources':source_prov},indent=2).encode(),
        'page_level_results.csv':csv_bytes(page_rows),'annotation_proximity.csv':csv_bytes(samples),'matched_symbol_comparison.csv':csv_bytes(comparison),'source_failures.csv':csv_bytes(failures),
        'audit_decision.json':json.dumps({'verdict':status,'semantic_symbol_recognition':'NOT_VERIFIED','checkpoint_replay':'NOT_RUN','training_authorised':False},indent=2).encode()}
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in outputs.items():z.writestr(name,data)
    return out.getvalue()
