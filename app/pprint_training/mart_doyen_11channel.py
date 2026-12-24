"""Read-only C.2 11-channel evidence audit. No S3 writes or model training."""
import io, json, csv, hashlib, zipfile, math, re
from collections import defaultdict
import numpy as np
import pandas as pd
import cv2
from . import pprint_cohorts as cohorts

RUN_ID = "0794c7d751b496641a111905d221510e48ec370d658e41b95cdfdf63ce284651"
CHANNELS = ("obs", "norm", "mask", "depth", "horizontal", "vertical", "compact", "preserve", "remove", "ambiguous", "edge")
HALF = 16

def verified(s3,bucket,key,sha):
    if not re.fullmatch(r"[0-9a-f]{64}",str(sha or "")):
        raise ValueError("Missing authoritative SHA256 for "+key)
    data=s3.get_object(Bucket=bucket,Key=key)["Body"].read()
    if hashlib.sha256(data).hexdigest()!=sha:
        raise ValueError("SHA256 mismatch: "+key)
    return data

def csv_bytes(rows):
    f=io.StringIO()
    if rows:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return f.getvalue().encode()

def channel_array(npz):
    """Accept only explicit named channels or a declared 11-plane tensor."""
    names=list(npz.files)
    if all(c in names for c in CHANNELS):
        arrays=[np.asarray(npz[c]) for c in CHANNELS]
    elif 'channels' in names and 'channel_names' in names:
        order=[str(x) for x in npz['channel_names'].tolist()]
        if order!=list(CHANNELS): raise ValueError('Saved channel order differs from frozen contract: '+str(order))
        a=np.asarray(npz['channels'])
        if a.ndim!=3: raise ValueError('Channel tensor must be 3D')
        if a.shape[0]==11: arrays=list(a)
        elif a.shape[-1]==11: arrays=[a[:,:,i] for i in range(11)]
        else: raise ValueError('11 planes not found')
    else:
        raise ValueError('Saved NPZ lacks explicit channel identity; keys='+str(names))
    if len({a.shape for a in arrays})!=1 or arrays[0].ndim!=2:
        raise ValueError('Channel shapes differ or are not 2D')
    return dict(zip(CHANNELS,arrays))

def get_cache(s3,bucket,dataset_id,page):
    """Use the authoritative dataset COMMIT inventory, never unverified S3 listing."""
    commit=cohorts.committed(s3,bucket,dataset_id)
    files=commit.get('files') or {}
    matches=[]
    for rel,sha in files.items():
        if rel.endswith('/observable_channels.npz') and (('/'+str(page)+'/') in '/'+rel or str(page) in rel):
            matches.append((rel,sha))
    if len(matches)!=1: raise ValueError('Exactly one committed observable_channels.npz required for %s/%s, found %d'%(dataset_id,page,len(matches)))
    rel,sha=matches[0]
    key=cohorts.DATASETS+dataset_id+'/'+rel
    with np.load(io.BytesIO(verified(s3,bucket,key,sha)),allow_pickle=False) as z:
        channels=channel_array(z)
    return channels,{'key':key,'sha256':sha,'dataset_id':dataset_id,'page':page}

def read_oof(s3,bucket,run_id):
    prefix=cohorts.RUNS+run_id+'/'
    commit=json.loads(s3.get_object(Bucket=bucket,Key=prefix+'COMMIT.json')['Body'].read())
    if commit.get('schema')!='pprint-development-run-v1': raise ValueError('Unexpected training run schema')
    files=commit.get('files') or {}
    rel='tables/oof_predictions.parquet'
    if rel not in files: raise ValueError('Committed OOF table absent')
    data=verified(s3,bucket,prefix+rel,files[rel]); frame=pd.read_parquet(io.BytesIO(data))
    needed={'dataset_id','page','source_group','y','x','label','raw_print'}
    if not needed.issubset(frame.columns): raise ValueError('OOF columns missing: '+str(needed-set(frame.columns)))
    return frame,{'run_id':run_id,'oof_key':prefix+rel,'oof_sha256':files[rel],'commit_key':prefix+'COMMIT.json'}

def stratum(mask,y,x):
    if mask is None: return 'UNRESOLVED'
    if mask[y,x]>0: return 'OVERLAP'
    y0=max(0,y-16);y1=min(mask.shape[0],y+17);x0=max(0,x-16);x1=min(mask.shape[1],x+17)
    return 'NEAR' if np.any(mask[y0:y1,x0:x1]>0) else 'ISOLATED_PROXY'

def analyse(s3,bucket,run_id=RUN_ID,max_pages=30,per_group=100):
    frame,prov=read_oof(s3,bucket,run_id)
    frame=frame[frame.label.isin([0,1])].copy()
    frame['is_doyen']=frame.source_group.astype(str).str.contains('doyen',case=False,regex=False)
    if not frame.is_doyen.any(): raise ValueError('No Doyen samples in verified OOF')
    frame['error'] = np.where(frame.label==1,frame.raw_print.astype(float)<0.5,frame.raw_print.astype(float)>=0.5)
    frame['group']=np.where(frame.is_doyen,'Doyen','Other')+'_'+np.where(frame.error,'error','correct')
    rng=np.random.default_rng(112358)
    selected=[]
    for group,part in frame.groupby('group'):
        # Page-aware quotas prevent a single page from consuming the sample budget.
        pages=list(part.groupby(['dataset_id','page'],sort=True)); quota=max(1,math.ceil(per_group/max(1,len(pages))))
        for _,p in pages:
            ix=rng.choice(len(p),size=min(quota,len(p)),replace=False)
            selected.append(p.iloc[ix])
    sample=pd.concat(selected,ignore_index=True) if selected else frame.head(0)
    # Bound the number of pages deterministically, never silently substitute other evidence.
    page_keys=list(dict.fromkeys(zip(sample.dataset_id.astype(str),sample.page.astype(str))))[:max_pages]
    sample=sample[[ (str(d),str(p)) in page_keys for d,p in zip(sample.dataset_id,sample.page) ]]
    integrity=[];distribution=[];association=[];proximity=[];page_rows=[];examples=[];provenance=[]
    for (dataset,page),part in sample.groupby(['dataset_id','page'],sort=True):
        channels,meta=get_cache(s3,bucket,str(dataset),str(page)); provenance.append(meta)
        shape=channels['obs'].shape
        # A reviewed mask is not guaranteed to be one of the 11 CNN channels. The mask plane is a proxy only.
        mask=channels['mask'] if np.issubdtype(channels['mask'].dtype,np.number) else None
        for name,a in channels.items():
            finite=np.isfinite(a)
            integrity.append(dict(dataset_id=dataset,page=page,channel=name,shape=str(a.shape),dtype=str(a.dtype),finite=bool(finite.all()),min=float(a[finite].min()) if finite.any() else None,max=float(a[finite].max()) if finite.any() else None,constant=bool(np.all(a==a.flat[0]))))
            if not finite.all(): raise ValueError('Nonfinite channel '+name+' at '+str(dataset)+'/'+str(page))
        for row in part.itertuples(index=False):
            y,x=int(row.y),int(row.x)
            if not (HALF<=y<shape[0]-HALF and HALF<=x<shape[1]-HALF):
                raise ValueError('33x33 patch out of bounds: '+str((dataset,page,y,x)))
            proximity.append(dict(dataset_id=dataset,page=page,source_group=row.source_group,group=row.group,y=y,x=x,label=int(row.label),raw_print=float(row.raw_print),error=bool(row.error),proximity=stratum(mask,y,x)))
            for name,a in channels.items():
                patch=a[y-HALF:y+HALF+1,x-HALF:x+HALF+1].astype(np.float64)
                distribution.append(dict(dataset_id=dataset,page=page,source_group=row.source_group,group=row.group,channel=name,y=y,x=x,centre=float(a[y,x]),patch_mean=float(patch.mean()),patch_std=float(patch.std()),patch_nonzero=float(np.count_nonzero(patch)/patch.size),raw_print=float(row.raw_print),error=bool(row.error)))
        page_rows.append(dict(dataset_id=dataset,page=page,source_group=str(part.source_group.iloc[0]),n=len(part),errors=int(part.error.sum()),error_rate=float(part.error.mean())))
    dist=pd.DataFrame(distribution)
    if not dist.empty:
        for (group,channel),p in dist.groupby(['group','channel']):
            association.append(dict(group=group,channel=channel,n=len(p),mean_centre=float(p.centre.mean()),mean_patch=float(p.patch_mean.mean()),mean_patch_std=float(p.patch_std.mean()),mean_activation=float(p.patch_nonzero.mean()),error_rate=float(p.error.mean())))
    statuses={'channel_integrity':'PASS' if integrity else 'NO_DATA','source_shift':'DESCRIPTIVE_ONLY','annotation_proximity':'PROXY_ONLY','clean_reference':'NOT_VERIFIED_BY_THIS_MODULE','independent_channel_reconstruction':'NOT_RUN','checkpoint_prediction_replay':'NOT_RUN','matched_symbol_comparison':'NOT_RUN'}
    summary={'schema':'mart-doyen-11-channel-audit-v1','run_id':run_id,'sampled_rows':len(proximity),'pages':len(page_rows),'channels':list(CHANNELS),'statuses':statuses,'interpretation':'Descriptive diagnostic only; not a promotion verdict. CNN mask channel is not independently verified as a reviewed annotation mask.'}
    outputs={'summary.json':json.dumps(summary,indent=2).encode(),'provenance.json':json.dumps({'oof':prov,'channel_archives':provenance},indent=2).encode(),'audit_decision.json':json.dumps({'verdict':'INCONCLUSIVE','reason':'Input integrity checked; independent replay, clean reference and symbol matching not completed','statuses':statuses},indent=2).encode(),'channel_integrity.csv':csv_bytes(integrity),'channel_distributions.csv':csv_bytes(distribution),'channel_error_associations.csv':csv_bytes(association),'annotation_proximity.csv':csv_bytes(proximity),'page_level_results.csv':csv_bytes(page_rows),'matched_symbol_comparison.csv':csv_bytes([]),'prediction_replay.csv':csv_bytes([{'status':'NOT_RUN','reason':'Checkpoint identity and authoritative replay adapter not verified'}])}
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in outputs.items():z.writestr(name,data)
    return out.getvalue()
