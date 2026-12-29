"""Notebook 88 A5 dataset builder. Development only; requires Notebook 87 post-lock truth.

Lossless per-page NPZ channel caches replace uncompressed per-channel NPY files.
Both old and new caches can be read by patches().
"""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

CHANNELS = ('observed','local_normalised','reviewed_mask','mask_depth','ambiguous',
            'p_annotation','p_print_value','p_print_available','edge',
            'horizontal_support','vertical_support','compact_support')
DTYPES = dict(observed='uint8', a1='uint8', paper='uint8', reviewed_mask='uint8',
              authority='uint8', ambiguous='uint8', local_normalised='uint8',
              mask_depth='float32', p_annotation='float32', p_print_value='float32',
              p_print_available='uint8', edge='uint8', horizontal_support='uint8',
              vertical_support='uint8', compact_support='uint8')
LABELS = {'PRINT':0,'ANNOTATION':1,'UNCERTAIN':2}
PATCH, SEED, MAX_PER_PAGE_CLASS = 33, 42, 25000


def registered_observed_validity(source_shape, target_shape, homography, *, affine=False):
    """Coverage of a returned scan warped into the published clean-page canvas."""
    for shape in (source_shape, target_shape):
        if (len(shape) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, np.integer))
                                   or v <= 0 for v in shape)):
            raise ValueError('Registration requires positive 2-D image dimensions')
    matrix = np.asarray(homography, dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or np.linalg.matrix_rank(matrix) != 3):
        raise ValueError('Registration requires a finite invertible homography')
    source = np.full(tuple(source_shape), 255, dtype=np.uint8)
    if affine:
        if not np.array_equal(matrix[2], [0., 0., 1.]):
            raise ValueError('Affine registration requires an affine matrix')
        return cv2.warpAffine(source, matrix[:2], (target_shape[1], target_shape[0]),
                              flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0) > 0
    return cv2.warpPerspective(source, matrix, (target_shape[1], target_shape[0]),
                               flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=0) > 0


def notebook87_truth_labels(clean, observed, ambiguous, truth_valid, tolerance_radius):
    """Reproduce Notebook 87's truth classes in an already registered coordinate system."""
    clean = np.asarray(clean)
    observed = np.asarray(observed)
    ambiguous = np.asarray(ambiguous)
    truth_valid = np.asarray(truth_valid)
    if (clean.ndim != 2 or clean.dtype != np.uint8 or observed.dtype != np.uint8
            or observed.shape != clean.shape or ambiguous.shape != clean.shape
            or truth_valid.shape != clean.shape):
        raise ValueError('Truth inputs must be aligned 2-D images and masks')
    if (not np.isin(ambiguous, (0, 1, 255)).all()
            or not np.isin(truth_valid, (0, 1, 255)).all()):
        raise ValueError('Truth masks must be binary')
    if isinstance(tolerance_radius, bool) or not isinstance(tolerance_radius, (int, np.integer)) or tolerance_radius < 1:
        raise ValueError('A positive integer registration tolerance is required')
    candidates = ambiguous.astype(bool)
    valid = truth_valid.astype(bool)
    ink = cv2.adaptiveThreshold(clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 41, 15) > 0
    size = 2 * int(tolerance_radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    near_ink = cv2.dilate(ink.astype(np.uint8), kernel) > 0
    printed = candidates & valid & near_ink
    annotation = candidates & valid & (observed < 200) & ~near_ink
    uncertain = candidates & ~(printed | annotation)
    labels = np.full(clean.shape, -1, dtype=np.int8)
    labels[printed] = LABELS['PRINT']
    labels[annotation] = LABELS['ANNOTATION']
    labels[uncertain] = LABELS['UNCERTAIN']
    return labels


def paired_truth_labels(clean, observed, returned_original, homography, ambiguous, *, affine=False):
    """Derive provisional labels in clean coordinates after an exact registration replay."""
    clean = np.asarray(clean)
    observed = np.asarray(observed)
    returned_original = np.asarray(returned_original)
    if (clean.ndim != 2 or clean.dtype != np.uint8
            or observed.shape != clean.shape or observed.dtype != np.uint8
            or returned_original.ndim != 2 or returned_original.dtype != np.uint8):
        raise ValueError('Expected aligned grayscale images and original returned scan')
    valid = registered_observed_validity(returned_original.shape, clean.shape, homography, affine=affine)
    matrix = np.asarray(homography, dtype=np.float64)
    if affine:
        replay = cv2.warpAffine(returned_original, matrix[:2], (clean.shape[1], clean.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=255)
    else:
        replay = cv2.warpPerspective(returned_original, matrix, (clean.shape[1], clean.shape[0]),
                                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=255)
    if not np.array_equal(replay, observed):
        raise ValueError('Homography does not reproduce the aligned returned scan')
    # One clean-pixel radius is expressed directly on the clean-coordinate canvas.
    return notebook87_truth_labels(clean, observed, ambiguous, valid, 1), valid


def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def array_digest(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256()
    h.update(str(a.dtype).encode('ascii'))
    h.update(str(tuple(a.shape)).encode('ascii'))
    h.update(a.tobytes())
    return h.hexdigest()
def save_channel_cache(target, arrays):
    """Save one lossless compressed archive and verify exact dtype/shape/values."""
    target=Path(target)
    target.mkdir(parents=True,exist_ok=False)
    require(set(arrays)==set(DTYPES), 'Unexpected/missing channel cache fields')
    archive=target/'observable_channels.npz'
    np.savez_compressed(archive,**arrays)
    records={}
    with np.load(archive,allow_pickle=False) as z:
        require(set(z.files)==set(arrays),'Compressed archive key mismatch')
        for name,a in arrays.items():
            actual=z[name]
            require(actual.shape==a.shape and actual.dtype==a.dtype and
                    np.array_equal(actual,a,equal_nan=True),
                    f'Lossless roundtrip failed: {name}')
            records[name]={'semantic_sha256':array_digest(a),'dtype':str(a.dtype),
                           'shape':list(a.shape)}
    records['_archive']={'sha256':sha(archive),'bytes':archive.stat().st_size,
                         'format':'npz-deflate-lossless-v1'}
    return records

def load_channel_cache(cache_root,page):
    folder=Path(cache_root)/page
    archive=folder/'observable_channels.npz'
    if archive.exists():
        with np.load(archive,allow_pickle=False) as z:
            require(set(CHANNELS)<=set(z.files),f'{page}: missing compressed channels')
            return {k:z[k] for k in CHANNELS}
    return {k:np.load(folder/(k+'.npy'),mmap_mode='r') for k in CHANNELS}

def gray(path):
    a=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    require(a is not None, f'Unreadable image: {path}')
    return a
def fit_canvas(a, shape, name):
    if a.shape==shape:return a
    dh,dw=shape[0]-a.shape[0],shape[1]-a.shape[1]
    require(dh in (0,1) and dw in (0,1),f'{name}: invalid shape {a.shape} for {shape}')
    out=np.zeros(shape,a.dtype);out[:a.shape[0],:a.shape[1]]=a
    return out
def background(obs, mask):
    vis=(~mask)&(obs>=200)
    num=cv2.GaussianBlur(obs.astype(np.float32)*vis,(0,0),45.0)
    den=cv2.GaussianBlur(vis.astype(np.float32),(0,0),45.0)
    np.divide(num,np.maximum(den,1e-4),out=num)
    fallback=cv2.GaussianBlur(obs,(0,0),45.0)
    num[den<=.02]=fallback[den<=.02]
    return np.clip(num,0,255).astype(np.uint8)
def support(obs,mask):
    dark=((obs<190)&~mask).astype(np.uint8)*255
    h=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((1,35),np.uint8))>0
    v=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((15,1),np.uint8))>0
    n,labels,stats,_=cv2.connectedComponentsWithStats((dark>0).astype(np.uint8),8)
    compact=np.zeros(n,np.uint8)
    for i in range(1,n):
        w=stats[i,cv2.CC_STAT_WIDTH];height=stats[i,cv2.CC_STAT_HEIGHT];area=stats[i,cv2.CC_STAT_AREA]
        if 3<=area<=650 and w<=40 and height<=40:compact[i]=1
    k=np.ones((9,9),np.uint8)
    return tuple(cv2.dilate(a.astype(np.uint8),k) for a in (h,v,compact[labels]))
def build_channels(page_dir, truth):
    obs=gray(page_dir/'observed.png');shape=obs.shape
    seed=fit_canvas(gray(page_dir/'reviewed_seed.png'),shape,'reviewed_seed')>0
    amb=gray(page_dir/'ambiguous.png')>0
    a1=gray(page_dir/'A1_BASELINE.png')
    require(amb.shape==a1.shape==shape,'A1/ambiguous/observed shape mismatch')
    with np.load(page_dir/'arrays.npz',allow_pickle=False) as z:
        require({'p_annotation','p_print','ambiguous'}<=set(z.files),'Missing N87 arrays')
        pa=np.asarray(z['p_annotation'],np.float32);pp=np.asarray(z['p_print'],np.float32)
        require(pa.shape==pp.shape==z['ambiguous'].shape==shape,'NPZ shape mismatch')
        require(np.array_equal(amb,z['ambiguous']>0),'Ambiguous PNG/NPZ mismatch')
    require(np.isfinite(pa).all() and ((pa>=0)&(pa<=1)).all(),'Invalid p_annotation')
    available=np.isfinite(pp)
    require(((pp[available]>=0)&(pp[available]<=1)).all(),'Invalid finite p_print')
    pp_value=np.zeros(shape,np.float32);pp_value[available]=pp[available]
    authority=cv2.dilate(seed.astype(np.uint8)*255,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))>0
    require(not np.any(amb&~authority),'Ambiguous pixels outside dilation-2 authority')
    ys=truth.y.to_numpy(int);xs=truth.x.to_numpy(int)
    require(((ys>=0)&(ys<shape[0])&(xs>=0)&(xs<shape[1])).all(),'Truth coordinates out of bounds')
    require(amb[ys,xs].all(),'Truth coordinates outside ambiguous region')
    paper=background(obs,seed)
    norm=cv2.divide(obs,np.maximum(paper,1),scale=255)
    h,v,c=support(obs,seed)
    result={'observed':obs,'a1':a1,'paper':paper,'reviewed_mask':seed.astype(np.uint8),
            'authority':authority.astype(np.uint8),'ambiguous':amb.astype(np.uint8),
            'local_normalised':norm,'mask_depth':cv2.distanceTransform(seed.astype(np.uint8),cv2.DIST_L2,5).astype(np.float32),
            'p_annotation':pa,'p_print_value':pp_value,'p_print_available':available.astype(np.uint8),
            'edge':(cv2.Canny(obs,70,170)>0).astype(np.uint8),
            'horizontal_support':h,'vertical_support':v,'compact_support':c}
    for name,dtype in DTYPES.items():
        a=result[name];require(a.shape==shape and a.dtype==np.dtype(dtype) and np.isfinite(a).all(),f'Invalid channel {name}')
    return result

def reflected_indices(centres,length):
    indices=np.asarray(centres,dtype=np.int64)[:,None]+np.arange(-16,17)[None,:]
    if length<=1:return np.zeros_like(indices)
    period=2*length-2;indices%=period
    return np.where(indices<length,indices,period-indices)

def patches(cache_root,page,ys,xs):
    """N88 Cell 6 float32 normalisation; returns N x 12 x 33 x 33."""
    arrays=load_channel_cache(cache_root,page)
    h,w=arrays['observed'].shape
    yi=reflected_indices(ys,h);xi=reflected_indices(xs,w)
    out=np.empty((len(ys),len(CHANNELS),33,33),np.float32)
    for i,k in enumerate(CHANNELS):
        v=np.asarray(arrays[k][yi[:,:,None],xi[:,None,:]],dtype=np.float32)
        if k in ('observed','local_normalised'):v/=np.float32(255)
        elif k=='mask_depth':v=np.clip(v/np.float32(16),0,1)
        out[:,i]=v
    require(np.isfinite(out).all(),'Non-finite tensor')
    return out

def main(root,source,out):
    n87=root/'paired_hitl_development'/'runs'
    required=('prediction_lock.json','notebook87_verdict.json','tables/paired_hitl_ambiguous_truth.parquet')
    if source is None:
        runs=sorted((p for p in n87.iterdir() if p.is_dir() and all((p/r).exists() for r in required)),key=lambda p:p.stat().st_mtime)
        require(bool(runs),'No complete Notebook 87 run');source=runs[-1]
    require(all((source/r).exists() for r in required),'Incomplete N87 source')
    lock=json.loads((source/'prediction_lock.json').read_text());verdict=json.loads((source/'notebook87_verdict.json').read_text())
    require(lock.get('state')=='CLOSED_BEFORE_CLEAN_TRUTH' and lock.get('clean_truth_read') is False,'N87 truth firewall failed')
    require(verdict.get('automatic_promotion') is False,'Unexpected N87 promotion state')
    review=root/'paired_hitl_development'/'locks'/'paired_hitl_review_manifest.csv'
    review_lock=root/'paired_hitl_development'/'locks'/'paired_hitl_review_lock.json'
    require(review.exists() and review_lock.exists(),'Missing N87 review lock/manifest')
    manifest=pd.read_csv(review,dtype=str).fillna('')
    truth=pd.read_parquet(source/'tables'/'paired_hitl_ambiguous_truth.parquet')
    required_cols={'page','y','x','p_annotation','p_print','truth_print','truth_annotation','truth_uncertain'}
    require(required_cols<=set(truth.columns),'N87 truth table missing columns')
    require(not truth.duplicated(['page','y','x']).any(),'Duplicate truth coordinates')
    require(not manifest.page.duplicated().any(),'Duplicate review pages')
    manifest['page']=manifest.page.astype(str);truth['page']=truth.page.astype(str)
    if 'source_group' not in manifest:manifest['source_group']=''
    manifest['source_group']=[str(g).strip() or 'PAGE_ONLY__'+p for p,g in zip(manifest.page,manifest.source_group)]
    require(set(truth.page)<=set(manifest.page),'Truth page missing from review manifest')
    flags=truth[['truth_print','truth_annotation','truth_uncertain']]
    require(flags.notna().all().all() and flags.isin([0,1,True,False]).all().all(),'Invalid truth flags')
    require((flags.astype(int).sum(axis=1)==1).all(),'Truth labels must be one-hot')
    eligible=truth[['page','y','x','truth_print','truth_annotation','truth_uncertain','p_annotation','p_print']].copy()
    eligible['source_group']=eligible.page.map(manifest.set_index('page').source_group)
    eligible['label']=np.select([eligible.truth_print.astype(bool),eligible.truth_annotation.astype(bool)],[0,1],default=2).astype(np.int8)
    eligible=eligible.rename(columns={'p_annotation':'p_annotation_existing','p_print':'p_print_existing'})
    eligible=eligible[['page','source_group','y','x','label','p_annotation_existing','p_print_existing']].sort_values(['source_group','page','y','x'],kind='mergesort').reset_index(drop=True)
    eligible['candidate_id']=np.arange(len(eligible),dtype=np.int64)
    rng=np.random.default_rng(SEED);sample=[]
    supervised=eligible[eligible.label.isin([0,1])]
    for _,indices in supervised.groupby(['page','label'],sort=True).groups.items():
        idx=np.asarray(indices,dtype=np.int64)
        sample.append(rng.choice(idx,MAX_PER_PAGE_CLASS,replace=False) if len(idx)>MAX_PER_PAGE_CLASS else idx)
    require(bool(sample),'No supervised examples')
    stable=eligible.loc[np.concatenate(sample)].sort_values(['source_group','page','y','x'],kind='mergesort').reset_index(drop=True)
    stable['sample_id']=np.arange(len(stable),dtype=np.int64)
    require(set(stable.label)=={0,1},'Both supervised classes required')
    groups=stable.source_group;ng=groups.nunique();require(ng>=3,'At least 3 groups required')
    splitter=LeaveOneGroupOut() if ng<=10 else GroupKFold(n_splits=min(10,ng))
    stable['fold']=-1;group_fold={};splits=[]
    for fold,(tr,te) in enumerate(splitter.split(stable,stable.label,groups),1):
        train_groups=set(groups.iloc[tr]);test_groups=set(groups.iloc[te]);require(not train_groups&test_groups,'Fold leakage')
        require(set(stable.label.iloc[tr])=={0,1},f'Fold {fold} lacks a training class')
        stable.loc[te,'fold']=fold
        for g in test_groups:require(g not in group_fold,'Repeated group');group_fold[g]=fold
        splits.append({'fold':fold,'train_groups':len(train_groups),'test_groups':len(test_groups),'test_pages':stable.iloc[te].page.nunique(),'test_rows':len(te),'test_source_groups':'|'.join(sorted(test_groups)),'overlap_groups':0})
    for g in eligible.source_group.unique():group_fold.setdefault(g,1)
    eligible['fold']=eligible.source_group.map(group_fold).astype(np.int16)
    stable['fold']=stable.fold.astype(np.int16)
    require((stable.fold>0).all(),'Unassigned fold')
    out.mkdir(parents=True,exist_ok=False)
    (out/'inputs').mkdir();(out/'tables').mkdir();(out/'audit').mkdir();cache=out/'observable_channel_cache';cache.mkdir()
    shutil.copy2(review,out/'inputs'/'paired_hitl_review_manifest.csv')
    shutil.copy2(review_lock,out/'inputs'/'paired_hitl_review_lock.json')
    shutil.copy2(source/'prediction_lock.json',out/'inputs'/'notebook87_prediction_lock.json')
    shutil.copy2(source/'notebook87_verdict.json',out/'inputs'/'notebook87_verdict.json')
    audit=[]
    for page,q in eligible.groupby('page',sort=True):
        page_dir=source/'pages'/page
        require(page_dir.is_dir(),f'Missing N87 page {page}')
        arrays=build_channels(page_dir,q)
        target=cache/page
        records=save_channel_cache(target,arrays)
        fingerprint={name:sha(page_dir/name) for name in ('observed.png','reviewed_seed.png','ambiguous.png','A1_BASELINE.png','arrays.npz')}
        record={'status':'COMPLETE','page':page,'shape':list(arrays['observed'].shape),'ordered_tensor_channels':list(CHANNELS),'fingerprint':fingerprint,'channels':records,'cache_version':'N88_CELL4_COMPRESSED_LOSSLESS_V5'}
        (target/'cache_manifest.json').write_text(json.dumps(record,indent=2))
        audit.append({'page':page,'source_group':q.source_group.iloc[0],'eligible':len(q),'print':int((q.label==0).sum()),'annotation':int((q.label==1).sum()),'uncertain':int((q.label==2).sum()),'p_print_available_centres':int(arrays['p_print_available'][q.y.to_numpy(int),q.x.to_numpy(int)].sum()),'cache_manifest_sha256':sha(target/'cache_manifest.json')})
    stable.to_parquet(out/'tables'/'stable_training_sample.parquet',index=False)
    eligible.to_parquet(out/'tables'/'eligible_pixel_manifest.parquet',index=False)
    pd.DataFrame(splits).to_csv(out/'audit'/'source_group_split_audit.csv',index=False)
    pd.DataFrame(audit).to_csv(out/'audit'/'input_and_label_audit.csv',index=False)
    pd.DataFrame([{'source_group':g,'fold':f} for g,f in sorted(group_fold.items())]).to_csv(out/'inputs'/'fold_map.csv',index=False)
    schema={'patch':33,'channels':list(CHANNELS),'dtype':'float32','padding':'reflect','normalisation':{'observed':'divide_255','local_normalised':'divide_255','mask_depth':'clip(distanceTransform(reviewed_seed)/16,0,1)','other':'native_float32'},'labels':LABELS,'supervised_labels':[0,1],'excluded_from_loss':[2],'cache_format':'npz-deflate-lossless-v1'}
    (out/'inputs'/'channel_schema.json').write_text(json.dumps(schema,indent=2))
    identity={'source_n87':str(source),'n87_prediction_lock_sha256':sha(source/'prediction_lock.json'),'n87_truth_sha256':sha(source/'tables'/'paired_hitl_ambiguous_truth.parquet'),'review_manifest_sha256':sha(review),'channel_schema_sha256':sha(out/'inputs'/'channel_schema.json'),'eligible_sha256':sha(out/'tables'/'eligible_pixel_manifest.parquet'),'stable_sha256':sha(out/'tables'/'stable_training_sample.parquet'),'fold_map_sha256':sha(out/'inputs'/'fold_map.csv'),'pages':len(audit),'eligible':len(eligible),'stable':len(stable),'seed':SEED,'development_only':True,'no_model_training':True}
    (out/'dataset_manifest.json').write_text(json.dumps(identity,indent=2))
    print(json.dumps(identity,indent=2))

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--n87-run',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args();root=args.project_root
    out=args.output or root/'a5_n88_dataset_builder'/('dataset_'+__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S'))
    main(root,args.n87_run,out)
if __name__=='__main__':cli()
