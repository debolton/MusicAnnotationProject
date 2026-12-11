"""N87-aligned A5 evidence generators. No training-release promotion.
Requires frozen V8.9 operator, provider bundles and pinned YOLO checkpoint.
"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import cv2
import numpy as np

TILE_SIZE=640
TILE_STRIDE=320
MODEL_IMAGE_SIZE=640
PREDICTION_CONFIDENCE=0.20
CANDIDATES={'A1_BASELINE':None,'C090_P010':(.900,.10),'C0875_P010':(.875,.10),'C085_P010':(.850,.10)}

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def tile_positions(n):
    if n<=TILE_SIZE:return [0]
    p=list(range(0,n-TILE_SIZE+1,TILE_STRIDE))
    if p[-1]!=n-TILE_SIZE:p.append(n-TILE_SIZE)
    return p

def confidence_map(gray,model,device=0):
    """N87 Stage A tiled max-instance-confidence, with white padding."""
    if gray.ndim!=2 or gray.dtype!=np.uint8:raise ValueError('Expected uint8 grayscale observed page')
    colour=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    h,w=gray.shape;ph,pw=max(h,TILE_SIZE),max(w,TILE_SIZE)
    canvas=np.full((ph,pw,3),255,np.uint8);canvas[:h,:w]=colour
    conf=np.zeros((ph,pw),np.float32)
    for y in tile_positions(ph):
        for x in tile_positions(pw):
            result=model.predict(canvas[y:y+TILE_SIZE,x:x+TILE_SIZE],conf=PREDICTION_CONFIDENCE,imgsz=MODEL_IMAGE_SIZE,device=device,verbose=False,retina_masks=True)[0]
            if result.masks is None:continue
            masks=result.masks.data.cpu().numpy();scores=result.boxes.conf.cpu().numpy()
            if len(masks)!=len(scores):raise RuntimeError('YOLO masks/scores mismatch')
            for mask,score in zip(masks,scores):
                mask=cv2.resize(mask,(TILE_SIZE,TILE_SIZE),interpolation=cv2.INTER_NEAREST)>0.5
                region=conf[y:y+TILE_SIZE,x:x+TILE_SIZE]
                use=mask&(score>region);region[use]=score
    out=conf[:h,:w]
    if not np.isfinite(out).all() or np.any((out<0)|(out>1)):raise RuntimeError('Invalid confidence values')
    return out

def load_operator(path,print_bundle,remove_bundle,expected_hash):
    path=Path(path)
    if sha256_file(path)!=expected_hash:raise RuntimeError('Frozen V8.9 operator SHA-256 mismatch')
    for p in (print_bundle,remove_bundle):
        if not Path(p).is_dir():raise RuntimeError(f'Missing frozen provider bundle: {p}')
    spec=importlib.util.spec_from_file_location('a5_n87_v89_frozen',path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    op=mod.load_v89_operator(p_print_bundle_root=Path(print_bundle),remove_bundle_root=Path(remove_bundle))
    if not isinstance(op,mod.V89Operator):raise RuntimeError('Invalid frozen operator')
    return mod,op

def candidate_arrays(observed,seed,conf,page,mod,op):
    if observed.shape!=seed.shape or observed.shape!=conf.shape:raise ValueError('Input shapes differ')
    result=op.run_page(observed,seed,page=page)
    prepared=mod.prepare_mask(seed)>0
    telea=mod.telea_reconstruct(observed,prepared)
    baseline,routes=mod.geometry_t80(observed,prepared,telea)
    if not np.array_equal(baseline,result.baseline_v78):raise RuntimeError('V7.8 baseline mismatch')
    ambiguous=np.asarray(routes['ambiguous'],bool)
    paper=np.asarray(routes['paper'],np.uint8)
    p_print=np.asarray(result.p_print,np.float32)
    if p_print.shape!=observed.shape:raise RuntimeError('p_print shape mismatch')
    a1=np.asarray(result.corrected,np.uint8).copy();a1[ambiguous]=observed[ambiguous]
    if not np.array_equal(a1[~prepared],observed[~prepared]):raise RuntimeError('A1 outside-mask drift')
    arms={'A1_BASELINE':a1};masks={}
    for name,rule in CANDIDATES.items():
        if rule is None:continue
        floor,ceiling=rule
        m=ambiguous&(conf>=floor)&np.isfinite(p_print)&(p_print<ceiling)
        candidate=a1.copy();candidate[m]=paper[m]
        if not np.array_equal(candidate[~m],a1[~m]):raise RuntimeError('Non-candidate regression')
        arms[name]=candidate;masks[name]=m
    return {'arms':arms,'masks':masks,'p_print':p_print,'p_annotation':conf,'ambiguous':ambiguous,'prepared':prepared,'paper':paper}

def generate(roster_json,checkpoint,operator_path,print_bundle,remove_bundle,contract_json,outdir,device=0):
    """Input roster: page, observed, reviewed_mask, reviewed_mask_sha256, source_group, role, review_approved.
    Refuses unverified hashes and unknown development role; does not load clean truth.
    """
    contract=json.loads(Path(contract_json).read_text())
    for key,path in [('yolo_checkpoint_sha256',checkpoint),('v89_operator_sha256',operator_path)]:
        if contract.get(key)!=sha256_file(path):raise RuntimeError(f'Frozen hash mismatch: {key}')
    from ultralytics import YOLO
    model=YOLO(str(checkpoint));mod,op=load_operator(operator_path,print_bundle,remove_bundle,contract['v89_operator_sha256'])
    roster=json.loads(Path(roster_json).read_text())
    if not isinstance(roster,list) or not roster:raise ValueError('Empty roster')
    if len({r['page'] for r in roster})!=len(roster):raise ValueError('Duplicate page')
    out=Path(outdir);out.mkdir(parents=True,exist_ok=False)
    audit=[]
    try:
        for r in roster:
            page=r['page']
            if '/' in page or '\\' in page or page in ('','.', '..'):raise ValueError('Unsafe page name')
            if r.get('role')!='PAIRED_HITL_DEVELOPMENT' or r.get('review_approved') is not True or not r.get('source_group'):
                raise RuntimeError(f'{page}: missing development role/review/source group')
            if sha256_file(r['reviewed_mask'])!=r.get('reviewed_mask_sha256'):raise RuntimeError(f'{page}: reviewed mask hash mismatch')
            observed=cv2.imread(r['observed'],cv2.IMREAD_GRAYSCALE);seed=cv2.imread(r['reviewed_mask'],cv2.IMREAD_GRAYSCALE)
            if observed is None or seed is None or observed.shape!=seed.shape:raise ValueError(f'{page}: image shape/read failure')
            conf=confidence_map(observed,model,device)
            z=candidate_arrays(observed,seed,conf,page,mod,op)
            # N87 saves float16 confidence; preserve float32 computed values separately for audit.
            target=out/page;target.mkdir()
            np.save(target/'p_annotation_float32.npy',conf)
            np.save(target/'p_annotation_n87_float16.npy',conf.astype(np.float16))
            for name,img in z['arms'].items():
                if not cv2.imwrite(str(target/(name+'.png')),img):raise RuntimeError('PNG write failure')
            np.savez_compressed(target/'arrays.npz',ambiguous=z['ambiguous'].astype(np.uint8),p_print=z['p_print'],p_annotation=conf,**{'mask__'+k:v.astype(np.uint8) for k,v in z['masks'].items()})
            audit.append({'page':page,'source_group':r['source_group'],'observed_sha256':sha256_file(r['observed']),'reviewed_mask_sha256':r['reviewed_mask_sha256'],'outputs':{p.name:sha256_file(p) for p in sorted(target.iterdir())}})
        manifest={'schema':'a5-n87-aligned-generator-v2','n87_settings':{'tile':640,'stride':320,'imgsz':640,'conf':.20,'retina_masks':True},'checkpoint_sha256':contract['yolo_checkpoint_sha256'],'v89_operator_sha256':contract['v89_operator_sha256'],'pages':audit,'status':'GENERATOR_EVIDENCE_ONLY_PENDING_N88_DATASET_AUDIT','dataset_release':False,'model_training':False,'clean_truth_read':False}
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
        return manifest
    except Exception as e:
        (out/'FAILED.txt').write_text(type(e).__name__+': '+str(e)+'\n')
        raise
