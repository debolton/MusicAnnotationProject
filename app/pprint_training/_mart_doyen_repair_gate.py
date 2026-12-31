"""Read-only CPU repair gate. Requires the *actual* frozen observable builder; never approximates it."""
import os, io, json, csv, hashlib, importlib, zipfile
from collections import defaultdict
import numpy as np
import cv2
from .mart_doyen_11channel import read_oof, get_cache, CHANNELS, RUN_ID, verified, csv_bytes

RECON='music_annotation_evidence/v89_p_print/reconciliation/v1/'
PAIRED='music_annotation_evidence/paired_scan_evidence/v1/releases/'

def json_s3(s3,bucket,key):
    return json.loads(s3.get_object(Bucket=bucket,Key=key)['Body'].read())

def image_verified(s3,bucket,key,sha):
    a=cv2.imdecode(np.frombuffer(verified(s3,bucket,key,sha),np.uint8),cv2.IMREAD_GRAYSCALE)
    if a is None: raise ValueError('Image decoding failed: '+key)
    return a

def sources(s3,bucket,dataset,page):
    r=json_s3(s3,bucket,RECON+dataset+'.json')
    if r.get('dataset_id')!=dataset or r.get('verified') is not True or page not in r.get('selected_pages',[]):
        raise ValueError('Verified reconciliation identity or page missing')
    lock=r['source_lock'];prefix=PAIRED+lock+'/';commit=json_s3(s3,bucket,prefix+'COMMIT.json')
    if commit.get('lock_id')!=lock: raise ValueError('Published lock mismatch')
    meta=json_s3(s3,bucket,prefix+'pages/'+page+'/metadata.json')
    files=meta.get('files',{})
    def load(name):
        entry=files.get(name)
        if isinstance(entry,dict): key=entry.get('key') or prefix+'pages/'+page+'/'+name;sha=entry.get('sha256')
        elif isinstance(entry,str): key=prefix+'pages/'+page+'/'+name;sha=entry
        else: raise ValueError('No verified '+name+' in published page metadata')
        return image_verified(s3,bucket,key,sha),{'key':key,'sha256':sha}
    clean,cp=load('clean.png');obs,op=load('returned_aligned.png');mask,mp=load('authoritative_mask.png')
    seed,sp=load('reviewed_seed.png')
    if clean.shape!=obs.shape or mask.shape!=obs.shape or seed.shape!=obs.shape: raise ValueError('Source dimensions mismatch')
    return obs,clean,mask,seed,{'seed':sp,'source_lock':lock,'clean':cp,'observed':op,'mask':mp}

def frozen_builder():
    """Exact committed builder invocation. Requires original reviewed seed bytes."""
    from pathlib import Path
    import tempfile
    from frozen.v8_9 import v8_9_2_operator as operator
    from ..a5_dataset_release import v89_p_print_dataset_builder as builder
    def build(obs, seed):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            if not cv2.imwrite(str(folder/'observed.png'),obs):
                raise RuntimeError('OBSERVED_WRITE_FAILED')
            if not cv2.imwrite(str(folder/'reviewed_seed.png'),seed):
                raise RuntimeError('SEED_WRITE_FAILED')
            return builder.observable(folder,operator)
    return build,'historical v8_9_2_operator + committed V8.9 builder'


def fold_checkpoint(s3,bucket,run_id,fold):
    """Require checkpoint in fold COMMIT; never use a different fold."""
    from .mart_doyen_11channel import RUN_PREFIX
    prefix=RUN_PREFIX+run_id+'/'
    commit=json_s3(s3,bucket,prefix+f'fold_evidence/fold{int(fold)}_COMMIT.json')
    key=f'models/fold{int(fold)}.pt'
    entries=commit.get('files',{})
    if isinstance(entries,list):
        mapping={x.get('key') or x.get('path'):x.get('sha256') for x in entries if isinstance(x,dict)}
    elif isinstance(entries,dict): mapping=entries
    else: raise ValueError('FOLD_COMMIT_SCHEMA_UNSUPPORTED')
    item=mapping.get(key)
    sha=item.get('sha256') if isinstance(item,dict) else item
    if not isinstance(sha,str) or len(sha)!=64:
        raise ValueError('FOLD_CHECKPOINT_NOT_COMMITTED:'+key)
    return verified(s3,bucket,prefix+key,sha),sha


def replay_fold(s3,bucket,run_id,fold,arrays,rows):
    """Replay held-out observations with the frozen trainer's CPU patch contract."""
    import torch
    from . import pprint_trainer
    data,sha=fold_checkpoint(s3,bucket,run_id,fold)
    model=pprint_trainer.TopologyCNN()
    state=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model.eval()
    coords=rows[['y','x']].to_numpy(dtype=np.int64)
    patches=pprint_trainer.patches(arrays,coords[:,0],coords[:,1])
    with torch.inference_mode():
        scores=torch.sigmoid(model(torch.as_tensor(patches,dtype=torch.float32))).reshape(-1).numpy()
    return scores,sha

def spaced(rows,n=100,spacing=33):
    chosen=[]
    for r in rows:
        x,y=int(r.x),int(r.y)
        if all(abs(x-a)>=spacing or abs(y-b)>=spacing for a,b in chosen):
            chosen.append((x,y))
            yield r
            if len(chosen)>=n: break

def audit(s3,bucket,run_id=RUN_ID):
    frame,run=read_oof(s3,bucket,run_id)
    frame=frame[(frame.label==1)&frame.source_group.astype(str).str.contains('Doyen|Barbie',case=False,regex=True)].copy()
    frame['error']=frame.raw_print.astype(float)<0.5
    if frame.empty: raise ValueError('No eligible PRINT evidence')
    pages=[];samples=[];equiv=[];failures=[];sources_prov=[];replay_status='NOT_RUN'
    try: builder,builder_name=frozen_builder()
    except Exception as e: builder=None;builder_name=None;failures.append({'test':'EXACT_V82F_RECONSTRUCTION','reason':str(e)})
    for (dataset,page),part in frame.groupby(['dataset_id','page'],sort=True):
        source=str(part.source_group.iloc[0]);correct=int((~part.error).sum());errors=int(part.error.sum())
        pages.append({'dataset_id':dataset,'page':page,'source':source,'print_count':len(part),'errors_at_raw_0_5':errors,'error_rate':errors/len(part)})
        try:
            ch,cp=get_cache(s3,bucket,str(dataset),str(page))
            obs,clean,approved,sp=sources(s3,bucket,str(dataset),str(page))
            sources_prov.append({'dataset_id':dataset,'page':page,'channels':cp,'source':sp})
            if any(ch[k].shape!=obs.shape for k in CHANNELS): raise ValueError('Channel/image shape mismatch')
            if builder:
                rebuilt=builder(obs,approved)
                if set(rebuilt)!=set(CHANNELS): raise ValueError('Frozen builder returned wrong channel contract')
                for name in CHANNELS:
                    a=np.asarray(rebuilt[name]);b=np.asarray(ch[name]);exact=bool(np.array_equal(a,b))
                    equiv.append({'dataset_id':dataset,'page':page,'channel':name,'exact':exact,'mismatch_pixels':int(np.count_nonzero(a!=b))})
            for outcome,subset in [('correct',part[~part.error]),('error',part[part.error])]:
                for r in spaced(subset.sort_values(['y','x']).itertuples(index=False),100):
                    x,y=int(r.x),int(r.y)
                    if not(16<=x<obs.shape[1]-16 and 16<=y<obs.shape[0]-16):continue
                    sample={'dataset_id':dataset,'page':page,'source':source,'outcome':outcome,'x':x,'y':y,'raw_print':float(r.raw_print),'approved_mask':int(approved[y,x]>0),'clean_center':int(clean[y,x]),'observed_center':int(obs[y,x]),'difference_center':abs(int(clean[y,x])-int(obs[y,x]))}
                    for name in CHANNELS:sample[name+'_center']=float(ch[name][y,x])
                    samples.append(sample)
        except Exception as exc:
            failures.append({'dataset_id':dataset,'page':page,'test':'SOURCE_OR_CHANNEL','reason':type(exc).__name__+': '+str(exc)})
    bad=[r for r in equiv if not r['exact']]
    if bad: decision='REPAIR_INPUT_RECONSTRUCTION_CANDIDATE'
    else: decision='REPAIR_NOT_YET_JUSTIFIED'
    # No model checkpoint replay, label adjudication or causal repair inference is invented.
    gates={'exact_v82f_reconstruction':'PASS' if equiv and not bad and builder and not failures else 'INCOMPLETE_OR_FAILED',
           'verified_source_coverage':'PASS' if len(sources_prov)==len(pages) else 'INCOMPLETE',
           'checkpoint_replay':'NOT_RUN','human_label_adjudication':'NOT_RUN','causal_regression':'NOT_RUN'}
    if bad: gates['exact_v82f_reconstruction']='FAIL'
    summary={'schema':'mart-doyen-v82f-repair-gate-v1','run':run,'pages':len(pages),'verified_pages':len(sources_prov),'sample_rows':len(samples),'model':'V8.2f','operator_module':builder_name,'gates':gates,'repair_decision':decision,'training_authorised':False,'promotion_authorised':False}
    specification='# Repair decision\n\n'+decision+'\n\nExact V8.2f channel mismatch warrants investigation only after source and operator identities are verified. No model repair or promotion authorised.\n\nUnresolved: checkpoint replay, human label adjudication, controlled causal test.\n'
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for name,rows in [('page_level_results.csv',pages),('controlled_print_comparison.csv',samples),('channel_equivalence.csv',equiv),('failures.csv',failures)]:z.writestr(name,csv_bytes(rows))
        z.writestr('summary.json',json.dumps(summary,indent=2));z.writestr('provenance.json',json.dumps(sources_prov,indent=2));z.writestr('repair_decision.json',json.dumps({'decision':decision,'gates':gates},indent=2));z.writestr('repair_specification.md',specification)
    return buf.getvalue()
