"""Read-only C.2 repair gate, CPU only. No model or evidence mutations."""
import io, json, hashlib, csv, zipfile, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from . import pprint_cohorts as cohorts
from . import pprint_trainer as trainer
from ..a5_dataset_release import v89_p_print_dataset_builder as builder

RUN='0794c7d751b496641a111905d221510e48ec370d658e41b95cdfdf63ce284651'
CHANNELS=tuple(builder.CHANNELS)
N87='music_annotation_evidence/a5_n87/releases/'
PAIRED='music_annotation_evidence/paired_scan_evidence/v1/releases/'
RECON='music_annotation_evidence/v89_p_print/reconciliation/v1/'
RUNS='music_annotation_evidence/v89_p_print/training_runs/'
DATASETS='music_annotation_evidence/v89_p_print/datasets/'

def read(s3,bucket,key): return s3.get_object(Bucket=bucket,Key=key)['Body'].read()
def js(s3,bucket,key): return json.loads(read(s3,bucket,key))
def sha(data): return hashlib.sha256(data).hexdigest()
def verified(s3,bucket,key,expected):
    if not isinstance(expected,str) or len(expected)!=64: raise ValueError('Missing SHA256: '+key)
    data=read(s3,bucket,key)
    if sha(data)!=expected: raise ValueError('SHA256 mismatch: '+key)
    return data
def png(data):
    a=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_GRAYSCALE)
    if a is None:raise ValueError('Image decode failure')
    return a
def csvdata(rows):
    b=io.StringIO()
    if rows:
        w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
    return b.getvalue()
def releases(s3,bucket):
    paginator=s3.get_paginator('list_objects_v2')
    for response in paginator.paginate(Bucket=bucket,Prefix=N87,Delimiter='/'):
        for entry in response.get('CommonPrefixes',[]):yield entry['Prefix']
def n87_seed(s3,bucket,source_lock,page):
    found=[]
    for prefix in releases(s3,bucket):
        try:
            ident=js(s3,bucket,prefix+'source_identity.json')
            if ident.get('source_lock')!=source_lock:continue
            commit=js(s3,bucket,prefix+'COMMIT.json')
            manifest=js(s3,bucket,prefix+'manifest.json')
            if manifest.get('schema')!='a5-n87-a1-evidence-v3':continue
            record=[r for r in manifest.get('pages',[]) if r.get('page')==page]
            if len(record)!=1:continue
            rel=page+'/reviewed_seed.png'
            expected=commit.get('files',{}).get(rel)
            if expected!=record[0].get('reviewed_mask_sha256'):
                raise ValueError('N87 manifest/COMMIT seed disagreement: '+prefix+rel)
            data=verified(s3,bucket,prefix+rel,expected)
            found.append((data,{'key':prefix+rel,'sha256':expected,'release':prefix}))
        except Exception as exc:
            if isinstance(exc,ValueError):raise
            raise RuntimeError('N87 evidence invalid at '+prefix+': '+str(exc)) from exc
    if len(found)!=1:raise ValueError('Expected exactly one matching committed N87 seed for '+source_lock+'/'+page+', found '+str(len(found)))
    return found[0]
def source(s3,bucket,dataset,page):
    r=js(s3,bucket,RECON+dataset+'.json')
    if r.get('dataset_id')!=dataset or r.get('verified') is not True or page not in r.get('selected_pages',[]):raise ValueError('Reconciliation not verified')
    lock=r['source_lock'];base=PAIRED+lock+'/'
    if js(s3,bucket,base+'COMMIT.json').get('lock_id')!=lock:raise ValueError('Paired release lock mismatch')
    meta=js(s3,bucket,base+'pages/'+page+'/metadata.json');files=meta['files']
    def get(name):
        item=files[name];expected=item['sha256'] if isinstance(item,dict) else item
        return png(verified(s3,bucket,base+'pages/'+page+'/'+name,expected))
    obs=get('returned_aligned.png');clean=get('clean.png');approved=get('authoritative_mask.png')
    seedbytes,seedmeta=n87_seed(s3,bucket,lock,page);seed=png(seedbytes)
    if any(a.shape!=obs.shape for a in (clean,approved,seed)):raise ValueError('Image dimensions differ')
    return obs,clean,approved,seed,seedmeta
def archive(s3,bucket,dataset,page,lock):
    commit=js(s3,bucket,DATASETS+dataset+'/COMMIT.json');rel='observable_channel_cache/'+page+'/observable_channels.npz'
    data=verified(s3,bucket,DATASETS+dataset+'/'+rel,commit['files'][rel])
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        if set(z.files)!=set(CHANNELS):raise ValueError('11 channel schema mismatch')
        arrays={k:z[k].copy() for k in CHANNELS}
    entry=next((r for r in lock['pages'] if r['page']==page),None)
    if entry is None or entry['observable_archive_sha256']!=sha(data):raise ValueError('Observable lock archive mismatch')
    for k,a in arrays.items():
        if builder.array_sha(a)!=entry['observable_semantic_hashes'][k]:raise ValueError('Semantic channel hash mismatch '+k)
    return arrays

def reconstruct(obs,seed,operator):
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)
        if not cv2.imwrite(str(path/'observed.png'),obs) or not cv2.imwrite(str(path/'reviewed_seed.png'),seed):raise RuntimeError('Temporary image write failed')
        return builder.observable(path,operator)
def spaced(df,n=100,gap=33):
    chosen=[];rows=[]
    for r in df.sort_values(['y','x']).itertuples(index=False):
        if all((int(r.x)-x)**2+(int(r.y)-y)**2>=gap**2 for x,y in chosen):
            chosen.append((int(r.x),int(r.y)));rows.append(r)
            if len(rows)>=n:break
    return rows
def replay(s3,bucket,runcommit,fold,group,arrays,rows):
    import torch
    prefix=RUNS+RUN+'/'
    rel=f'fold_evidence/fold{fold}_COMMIT.json'
    fc=js(s3,bucket,prefix+rel)
    if sha(read(s3,bucket,prefix+rel))!=runcommit['files'][rel]:raise ValueError('Fold COMMIT hash mismatch')
    if fc.get('fold')!=fold or group not in fc.get('heldout_source_groups',[]):raise ValueError('Wrong heldout fold for '+group)
    key=f'models/fold{fold}.pt'
    if fc['files'][key]!=runcommit['files'][key]:raise ValueError('Fold/global checkpoint hash mismatch')
    state=torch.load(io.BytesIO(verified(s3,bucket,prefix+key,fc['files'][key])),map_location='cpu',weights_only=True)
    model=trainer.TopologyCNN();model.load_state_dict(state,strict=True);model.eval()
    padded=trainer.padded(arrays)
    result=[]
    with torch.inference_mode():
        for start in range(0,len(rows),64):
            chunk=rows[start:start+64]
            x=trainer.patches(padded,[int(r.y) for r in chunk],[int(r.x) for r in chunk])
            values=torch.softmax(model(x),dim=1)[:,1].numpy()
            result.extend(values.tolist())
    return result,fc['files'][key]
def audit(s3,bucket):
    from frozen.v8_9 import v8_9_2_operator as operator
    opath=Path(operator.__file__)
    runcommit=js(s3,bucket,RUNS+RUN+'/COMMIT.json')
    if runcommit.get('schema')!='pprint-development-run-v1':raise ValueError('Wrong C.2 run')
    oof=pd.read_parquet(io.BytesIO(verified(s3,bucket,RUNS+RUN+'/tables/oof_predictions.parquet',runcommit['files']['tables/oof_predictions.parquet'])))
    lock_cache={};pages=[];equiv=[];comparisons=[];predictions=[];failures=[];provenance=[]
    for (dataset,page),part in oof[(oof.label==1)&oof.source_group.isin(['Doyen','Barbie'])].groupby(['dataset_id','page'],sort=True):
        dataset=str(dataset);page=str(page);group=str(part.source_group.iloc[0]);err=part.raw_print.astype(float)<.5
        pages.append(dict(dataset_id=dataset,page=page,source_group=group,definite_print=len(part),errors=int(err.sum()),error_rate=float(err.mean())))
        try:
            if dataset not in lock_cache:
                dl=js(s3,bucket,DATASETS+dataset+'/observable_lock.json')
                if dl['operator_source_sha256']!=sha(opath.read_bytes()) or dl['patch']!=33 or dl['channels']!=list(CHANNELS):raise ValueError('Frozen operator or schema identity mismatch')
                lock_cache[dataset]=dl
            lock=lock_cache[dataset]
            obs,clean,approved,seed,seedmeta=source(s3,bucket,dataset,page)
            committed=archive(s3,bucket,dataset,page,lock)
            rebuilt,eligible=reconstruct(obs,seed,operator)
            if set(rebuilt)!=set(CHANNELS):raise ValueError('Reconstruction channel contract mismatch')
            for k in CHANNELS:
                a,b=rebuilt[k],committed[k]
                if a.shape!=b.shape:raise ValueError('Channel shape mismatch '+k)
                equiv.append(dict(dataset_id=dataset,page=page,channel=k,exact=bool(np.array_equal(a,b)),mismatch_pixels=int(np.count_nonzero(a!=b))))
            truth=builder.truth_labels(clean,eligible)
            for outcome,q in [('correct',part[~err]),('error',part[err])]:
                selected=spaced(q,100)
                if not selected:continue
                for r in selected:
                    y,x=int(r.y),int(r.x)
                    if not (0<=y<obs.shape[0] and 0<=x<obs.shape[1]):raise ValueError('OOF coordinate out of bounds')
                    row=dict(dataset_id=dataset,page=page,source_group=group,outcome=outcome,fold=int(r.fold),y=y,x=x,committed=float(r.raw_print),label_match=bool(truth[y,x]==1),approved_mask=int(approved[y,x]>0),observed_clean_delta=abs(int(obs[y,x])-int(clean[y,x])))
                    for k in ('preserve','horizontal','vertical','compact','remove','ambiguous'):row[k]=float(committed[k][y,x])
                    comparisons.append(row)
                for fold,subset in pd.DataFrame([r._asdict() for r in selected]).groupby('fold'):
                    vals,checkpoint=replay(s3,bucket,runcommit,int(fold),group,committed,list(subset.itertuples(index=False)))
                    for r,val in zip(subset.itertuples(index=False),vals):
                        predictions.append(dict(dataset_id=dataset,page=page,fold=int(fold),y=int(r.y),x=int(r.x),committed=float(r.raw_print),replayed=float(val),abs_error=abs(float(val)-float(r.raw_print)),checkpoint_sha256=checkpoint))
            provenance.append(dict(dataset_id=dataset,page=page,seed=seedmeta))
        except Exception as e:failures.append(dict(dataset_id=dataset,page=page,exception=type(e).__name__,detail=str(e)))
    mismatch=sum(not r['exact'] for r in equiv)
    replaybad=sum(r['abs_error']>1e-5 for r in predictions)
    complete=(not failures and len(provenance)==len(pages) and bool(equiv) and bool(predictions))
    decision=('REPAIR_INPUT_RECONSTRUCTION_CANDIDATE' if mismatch and complete else 'REPAIR_INFERENCE_REPLAY_CANDIDATE' if replaybad and complete else 'REPAIR_MODEL_GENERALISATION_INVESTIGATION' if complete else 'REPAIR_NOT_YET_JUSTIFIED')
    summary=dict(schema='mart-doyen-repair-gate-v2',run_id=RUN,pages=len(pages),verified_pages=len(provenance),channel_mismatches=mismatch,replayed=len(predictions),replay_mismatches=replaybad,complete=complete,decision=decision,training_authorised=False,promotion_authorised=False,human_label_adjudication='NOT_PERFORMED',causal_regression='NOT_PERFORMED')
    result=io.BytesIO()
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
        for name,rows in [('page_level_results.csv',pages),('channel_equivalence.csv',equiv),('controlled_print_comparison.csv',comparisons),('prediction_replay.csv',predictions),('failures.csv',failures)]:z.writestr(name,csvdata(rows))
        z.writestr('summary.json',json.dumps(summary,indent=2));z.writestr('provenance.json',json.dumps(provenance,indent=2));z.writestr('repair_decision.json',json.dumps({'decision':decision,'human_review_required':True},indent=2))
        z.writestr('repair_specification.md','# Repair Gate\n\n'+decision+'\n\nReview mismatches and label integrity before any change. No automatic repair, retraining or promotion.\n')
    return result.getvalue()
