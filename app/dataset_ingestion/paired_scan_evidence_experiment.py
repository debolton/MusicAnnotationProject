"""Read-only paired-scan new-ink evidence experiment (v0.1).

Usage:
 python -m app.dataset_ingestion.paired_scan_evidence_experiment \
   --clean-dir /data/clean --annotated-dir /data/annotated \
   --out-dir /tmp/paired_scan_evidence_run --expected-pairs 10

Outputs are local, new and experimental. Never writes S3, corrected masks,
review decisions or dataset releases. Requires numpy and opencv-python-headless.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, traceback
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np

VERSION='paired-new-ink-evidence-v0.1'
EXT={'.png','.jpg','.jpeg','.tif','.tiff','.bmp'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def roster(directory):
    found={}
    for f in sorted(directory.iterdir()):
        if f.is_file() and f.suffix.lower() in EXT:
            key=f.stem.casefold()
            if key in found:raise ValueError(f'Duplicate filename stem: {found[key].name} / {f.name}')
            found[key]=f
    return found

def register(clean,annotated):
    # Uses the previously supplied registration module, not a new registration algorithm.
    try:
        from .paired_scan_registration_fix import aligned_pair
    except ImportError:
        from paired_scan_registration_fix import aligned_pair
    aligned,H,diag=aligned_pair(clean,annotated)
    if aligned.shape!=clean.shape:raise RuntimeError('Registration shape mismatch')
    return aligned,H,diag

def material_and_evidence(clean,aligned):
    # Continuous signed local darkness. No returned-ink gate, candidate threshold,
    # opening or minimum component area.
    c=clean.astype(np.float32);a=aligned.astype(np.float32)
    d=(cv2.GaussianBlur(a,(0,0),35)-a)-(cv2.GaussianBlur(c,(0,0),35)-c)
    clean_local=cv2.GaussianBlur(c,(0,0),35)-c
    ink=cv2.adaptiveThreshold(clean,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,41,15)>0
    near=cv2.dilate(ink.astype(np.uint8),np.ones((3,3),np.uint8))>0
    paper=(clean>=235)&(clean_local<12)&~near
    core=ink&(clean<100)
    boundary=near&~core
    other=~(paper|core|boundary)
    # The negative side provides a tentative scan-noise reference; this is NOT
    # a calibrated P(annotation). Assumes approximately symmetric noise.
    noise=np.maximum(cv2.GaussianBlur(np.maximum(-d,0),(0,0),19)*2,1)
    z=d/noise
    score=np.zeros_like(d,np.float32)
    groups={'paper':paper,'core':core,'boundary':boundary,'other':other}
    diagnostics={}
    for name,mask in groups.items():
        ref=np.sort((-z[mask&(z<0)]).astype(np.float32))
        diagnostics[name]={'pixels':int(mask.sum()),'negative_reference':int(len(ref))}
        if len(ref)<100:continue
        values=np.maximum(z[mask],0)
        rank=np.searchsorted(ref,values,side='left')
        tail=(len(ref)-rank+1)/(2*(len(ref)+1))
        ev=np.maximum(0,-np.log10(tail)).astype(np.float32)
        ev[z[mask]<=0]=0
        score[mask]=ev
    assert np.isfinite(score).all()
    return {'signed_darkness':d,'local_noise':noise,'normalised_signal':z,
            'null_surprisal':score,**{f'material_{k}':v.astype(np.uint8) for k,v in groups.items()}},diagnostics

def write_png(path,image):
    if not cv2.imwrite(str(path),image):raise IOError(f'Could not write {path}')

def process_pair(key,cp,ap,out,mode):
    c=cv2.imread(str(cp),cv2.IMREAD_GRAYSCALE)
    a=cv2.imread(str(ap),cv2.IMREAD_GRAYSCALE)
    if c is None or a is None:raise ValueError('Unreadable image')
    if mode=='already-aligned':
        if c.shape!=a.shape:raise ValueError('Already-aligned mode requires identical dimensions')
        aligned=a;H=np.eye(3);diag={'mode':'already-aligned','automatic_gate':'REVIEW'}
    else:aligned,H,diag=register(c,a)
    arrays,classes=material_and_evidence(c,aligned)
    page=out/key;page.mkdir(exist_ok=False)
    write_png(page/'returned_aligned.png',aligned)
    # Visualise only, 0..4 arbitrary display range. All evidence retained in NPZ.
    score=arrays['null_surprisal']
    heat=cv2.applyColorMap(np.clip(score/4*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO)
    write_png(page/'evidence_heatmap.png',heat)
    base=cv2.cvtColor(aligned,cv2.COLOR_GRAY2BGR)
    write_png(page/'evidence_overlay.png',cv2.addWeighted(base,.65,heat,.35,0))
    np.savez_compressed(page/'continuous_evidence.npz',**arrays)
    (page/'homography.json').write_text(json.dumps(H.tolist(),indent=2))
    record={'page_stem':cp.stem,'clean_file':cp.name,'annotated_file':ap.name,
            'clean_sha256':sha(cp),'annotated_sha256':sha(ap),
            'aligned_sha256':sha(page/'returned_aligned.png'),
            'clean_shape':list(c.shape),'annotated_shape':list(a.shape),
            'registration':diag,'material':classes,
            'status':'EXPERIMENTAL_REVIEW_REQUIRED',
            'score_semantics':'negative-log10 empirical one-sided null tail; NOT annotation probability'}
    (page/'diagnostics.json').write_text(json.dumps(record,indent=2))
    return {'page':cp.stem,'status':'OK_REVIEW_REQUIRED','clean_sha256':record['clean_sha256'],
            'annotated_sha256':record['annotated_sha256'],'clean_shape':str(c.shape),
            'annotated_shape':str(a.shape),'score_p99':float(np.percentile(score,99))}

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clean-dir',type=Path,required=True)
    p.add_argument('--annotated-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--expected-pairs',type=int,default=10)
    p.add_argument('--mode',choices=['register','already-aligned'],default='register')
    args=p.parse_args(argv)
    if not args.clean_dir.is_dir() or not args.annotated_dir.is_dir():p.error('Input directories missing')
    if args.expected_pairs<1:p.error('expected-pairs must be positive')
    clean=roster(args.clean_dir);annotated=roster(args.annotated_dir)
    if set(clean)!=set(annotated):
        raise RuntimeError('Filename mismatch: clean-only='+str(sorted(set(clean)-set(annotated)))+' annotated-only='+str(sorted(set(annotated)-set(clean))))
    if len(clean)!=args.expected_pairs:raise RuntimeError(f'Expected {args.expected_pairs} exact pairs, found {len(clean)}')
    if not clean:raise RuntimeError('No matching pairs')
    args.out_dir.mkdir(parents=True,exist_ok=False)
    manifest={'version':VERSION,'created_utc':datetime.now(timezone.utc).isoformat(),
              'mode':args.mode,'expected_pairs':args.expected_pairs,'read_only_inputs':True,
              'writes_s3':False,'modifies_review_evidence':False,
              'status':'INCOMPLETE','limitations':['No verified annotation labels: precision/recall unavailable',
              'Null-tail symmetry unvalidated','Registration review required',
              'Do not use as authoritative mask or correction decision']}
    results=[]
    try:
        for key in sorted(clean):
            try:results.append(process_pair(key,clean[key],annotated[key],args.out_dir,args.mode))
            except Exception as e:
                results.append({'page':clean[key].stem,'status':'FAILED','error':str(e)})
        manifest['status']='COMPLETE_REVIEW_REQUIRED' if all(x['status']=='OK_REVIEW_REQUIRED' for x in results) else 'FAILED'
    finally:
        manifest['results']=results
        (args.out_dir/'manifest.json').write_text(json.dumps(manifest,indent=2))
        with (args.out_dir/'page_summary.csv').open('w',newline='') as f:
            fields=['page','status','clean_sha256','annotated_sha256','clean_shape','annotated_shape','score_p99','error']
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(results)
    if manifest['status']=='FAILED':raise RuntimeError('Experiment failed; see manifest and page_summary.csv')
    print('COMPLETE_REVIEW_REQUIRED:',args.out_dir)
    return 0
if __name__=='__main__':sys.exit(main())
