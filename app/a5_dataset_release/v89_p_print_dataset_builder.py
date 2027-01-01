"""V8.9 p_print challenger dataset builder (development evidence only).

Input directory: one subdirectory per page with observed.png, reviewed_seed.png,
clean.png, arrays.npz, and metadata.json {"source_group": "...", "role": "development"}.
Uses exact frozen V7.8 geometry implementation supplied by --operator-source.
No model fitting, no promotion, no dependency on N88 arrays or local N87 runs.

The clean page is read ONLY after observable candidate/channel hashes are committed.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import sys

CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
INTENDED_USES={'model_training','pprint_final_cnn','pprint_calibration',
               'pprint_threshold','pprint_comparison'}
SEED=42
PATCH=33
MAX_PER_PAGE_CLASS=25000

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
from app.common import sha256_file as sha
def array_sha(a):
    a=np.ascontiguousarray(a);h=hashlib.sha256()
    h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()
def image(path):
    a=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    require(a is not None,f'Unreadable {path}')
    return a

def frozen_module(path):
    spec=importlib.util.spec_from_file_location('v89_pprint_frozen_geometry',str(path))
    require(spec is not None and spec.loader is not None,'Invalid frozen operator source')
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name] = m;spec.loader.exec_module(m)
    for f in ('prepare_mask','telea_reconstruct','geometry_t80'):
        require(callable(getattr(m,f,None)),f'Frozen operator lacks {f}')
    return m

def observable(page_dir, operator):
    obs=image(page_dir/'observed.png');seed=image(page_dir/'reviewed_seed.png')
    require(obs.shape==seed.shape,'Observed/mask mismatch')
    prepared=operator.prepare_mask(seed)
    telea=operator.telea_reconstruct(obs,prepared)
    baseline,routes=operator.geometry_t80(obs,prepared,telea)
    require(np.array_equal(baseline[prepared==0],obs[prepared==0]),'Outside-mask drift')
    needed=('preserve','remove','ambiguous','horizontal','vertical','compact')
    require(all(k in routes for k in needed),'Frozen routing map missing')
    mask=prepared>0
    preserve=np.asarray(routes['preserve'])>0
    ambiguous=np.asarray(routes['ambiguous'])>0
    remove=np.asarray(routes['remove'])>0
    require(not np.any((preserve&remove)|(preserve&ambiguous)|(remove&ambiguous)),'Overlapping routes')
    require(np.array_equal(mask,preserve|remove|ambiguous),'Routes do not partition mask')
    # Use frozen operator paper/normalisation where supplied, otherwise fail closed:
    # a fresh approximation is not equivalent to the original V8.2F input schema.
    require('paper' in routes and 'normalised' in routes,
            'Frozen operator must expose paper and normalised arrays for exact channel replay')
    norm=np.asarray(routes['normalised'])
    depth=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5)
    arrays={'obs':obs,'norm':norm,'mask':mask.astype(np.uint8),
            'depth':depth.astype(np.float32),
            'horizontal':(np.asarray(routes['horizontal'])>0).astype(np.uint8),
            'vertical':(np.asarray(routes['vertical'])>0).astype(np.uint8),
            'compact':(np.asarray(routes['compact'])>0).astype(np.uint8),
            'preserve':preserve.astype(np.uint8),'remove':remove.astype(np.uint8),
            'ambiguous':ambiguous.astype(np.uint8),
            'edge':(cv2.Canny(obs,70,170)>0).astype(np.uint8)}
    for k,a in arrays.items():
        require(a.shape==obs.shape and np.isfinite(a).all(),f'Invalid {k}')
    # V8.2 original candidate rule, not N88 ambiguous-only population.
    eligible=mask&(obs<200)&~preserve
    return arrays,eligible

def truth_labels(clean,eligible):
    # Exact V8.2 development truth convention, not a new model prediction.
    ink=cv2.adaptiveThreshold(clean,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV,41,15)>0
    kernel=np.ones((3,3),np.uint8)
    near=cv2.dilate(ink.astype(np.uint8),kernel)>0
    eroded=cv2.erode(ink.astype(np.uint8),kernel)>0
    boundary=np.logical_xor(near,eroded)
    labels=np.full(clean.shape,-1,np.int8)
    labels[eligible&near&~boundary]=1
    labels[eligible&~near&~boundary]=0
    labels[eligible&boundary]=2
    return labels

def build(source,out,operator_path):
    source=Path(source);out=Path(out);operator_path=Path(operator_path)
    require(source.is_dir(),'Input page directory missing')
    require(not out.exists(),'Output must be a new directory')
    pages=sorted(p for p in source.iterdir() if p.is_dir())
    require(bool(pages),'No page inputs')
    operator=frozen_module(operator_path)
    out.mkdir(parents=True)
    cache=out/'observable_channel_cache';cache.mkdir()
    audit=[];candidate=[];page_inputs=[]
    # Stage A: observable-only; no clean page is opened.
    for p in pages:
        meta=json.loads((p/'metadata.json').read_text())
        page=meta.get('page',p.name)
        require(isinstance(page,str) and page not in ('','.','..')
                and '/' not in page and '\\' not in page,
                'Unsafe page ID')
        group=str(meta.get('source_group','')).strip()
        require(group and meta.get('role')=='development',f'{page}: not an approved development role')
        intended_use=meta.get('intended_use')
        require(isinstance(intended_use,str) and intended_use in INTENDED_USES,
                f'{page}: missing or invalid intended use')
        arrays,eligible=observable(p,operator)
        dest=cache/p.name;dest.mkdir()
        archive=dest/'observable_channels.npz'
        np.savez_compressed(archive,**arrays)
        with np.load(archive,allow_pickle=False) as z:
            require(set(z.files)==set(CHANNELS),'Archive schema mismatch')
            for k in CHANNELS:
                require(z[k].dtype==arrays[k].dtype and np.array_equal(z[k],arrays[k]),f'{page}: archive mismatch {k}')
        ys,xs=np.where(eligible)
        # Compact, clean-free eligibility is hashed before the truth stage.
        np.savez_compressed(dest/'eligible_centres.npz',y=ys.astype(np.int32),x=xs.astype(np.int32))
        audit.append({'page':page,'source_group':group,'intended_use':intended_use,'eligible':len(ys),
                      'observable_archive_sha256':sha(archive),
                      'eligible_sha256':sha(dest/'eligible_centres.npz'),
                      'observable_semantic_hashes':{k:array_sha(v) for k,v in arrays.items()}})
        page_inputs.append({'page':page,'folder':p.name,'source_group':group,
                            'intended_use':intended_use,'clean_path':str(p/'clean.png'),
                            'observed_sha256':sha(p/'observed.png'),
                            'reviewed_mask_sha256':sha(p/'reviewed_seed.png')})
    group_uses={}
    for row in page_inputs:
        previous=group_uses.setdefault(row['source_group'],row['intended_use'])
        require(previous==row['intended_use'],
                f"{row['source_group']}: source group has conflicting intended uses")
    lock={'schema':'v89-pprint-observable-lock-v1','channels':list(CHANNELS),
          'patch':PATCH,'operator_source_sha256':sha(operator_path),
          'pages':audit,'truth_read':False,'model_training':False}
    (out/'observable_lock.json').write_text(json.dumps(lock,indent=2))
    # Stage B: clean truth may now be opened, strictly for labels.
    for row in page_inputs:
        page=row['page'];folder=cache/row['folder']
        with np.load(folder/'observable_channels.npz',allow_pickle=False) as z:
            shape=z['obs'].shape
        with np.load(folder/'eligible_centres.npz',allow_pickle=False) as z:
            ys=z['y'];xs=z['x']
        require(Path(row['clean_path']).exists(),f'{page}: clean reference missing')
        clean=image(row['clean_path'])
        require(clean.shape==shape,f'{page}: clean registration shape mismatch')
        # Build eligibility from locked coordinates, not a newly generated candidate rule.
        eligible=np.zeros(shape,bool);eligible[ys,xs]=True
        labels=truth_labels(clean,eligible)
        candidate.extend({'page':page,'source_group':row['source_group'],'y':int(y),
                          'x':int(x),'label':int(labels[y,x])} for y,x in zip(ys,xs))
    frame=pd.DataFrame(candidate,columns=['page','source_group','y','x','label'])
    if frame.empty:
        # A valid terminal outcome, not an empty training dataset.
        require(all(int(row['eligible']) == 0 for row in audit),
                'Zero-pixel evidence inconsistent with per-page eligibility')
        result = {'schema':'v89-pprint-dataset-v1',
                  'status':'NO_ELIGIBLE_PRINT_PIXELS',
                  'eligible':0, 'candidate_pages':len(audit),
                  'training_authorised':False, 'model_training':False,
                  'operator_source_sha256':lock['operator_source_sha256'],
                  'observable_lock_sha256':sha(out/'observable_lock.json'),
                  'per_page_eligible':{row['page']:int(row['eligible']) for row in audit}}
        (out/'dataset_manifest.json').write_text(json.dumps(result,indent=2))
        return result
    require(not frame.empty,'No eligible pixels')
    require(not frame.duplicated(['page','y','x']).any(),'Duplicate centres')
    frame=frame.sort_values(['source_group','page','y','x'],kind='mergesort').reset_index(drop=True)
    frame['candidate_id']=np.arange(len(frame),dtype=np.int64)
    frame.to_parquet(out/'eligible_pixel_manifest.parquet',index=False)
    rng=np.random.default_rng(SEED);parts=[]
    for _,q in frame[frame.label.isin([0,1])].groupby(['page','label'],sort=True):
        idx=q.index.to_numpy()
        parts.append(rng.choice(idx,MAX_PER_PAGE_CLASS,replace=False) if len(idx)>MAX_PER_PAGE_CLASS else idx)
    sample=frame.loc[np.concatenate(parts)].sort_values(['source_group','page','y','x'],kind='mergesort') if parts else frame.iloc[:0].copy()
    sample=sample.reset_index(drop=True);sample['sample_id']=np.arange(len(sample),dtype=np.int64)
    sample.to_parquet(out/'stable_training_sample.parquet',index=False)
    # Do not manufacture folds for a one-source build-only cohort.
    ready=bool(sample.label.nunique()==2 and sample.source_group.nunique()>=3)
    result={'schema':'v89-pprint-dataset-build-v1','development_only':True,
            'training_authorised':False,'training_ready':False,
            'folds_complete':False,'candidate_pages':len(page_inputs),
            'source_groups':int(frame.source_group.nunique()),
            'source_group_intended_uses':group_uses,
            'eligible':len(frame),'stable':len(sample),
            'supervised_classes_present':sorted(sample.label.unique().tolist()),
            'enough_groups_for_future_fold_design':ready,
            'label_mapping':{'ANNOTATION':0,'PRINT':1,'UNCERTAIN':2},
            'channel_schema':{'channels':list(CHANNELS),'patch':33,
                              'normalisation':{'obs':'divide_255','norm':'divide_255','other':'native_float32'},
                              'padding':'reflect'},
            'observable_lock_sha256':sha(out/'observable_lock.json'),
            'eligible_manifest_sha256':sha(out/'eligible_pixel_manifest.parquet'),
            'stable_sample_sha256':sha(out/'stable_training_sample.parquet'),
            'status':'BUILD_COMPLETE_TRAINING_BLOCKED'}
    (out/'dataset_manifest.json').write_text(json.dumps(result,indent=2))
    return result

def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pages',type=Path,required=True)
    ap.add_argument('--operator-source',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    print(json.dumps(build(args.pages,args.output,args.operator_source),indent=2))
if __name__=='__main__':cli()
