"""Fail-closed N87 to N88 integration. No truth is synthesised."""
from pathlib import Path
import argparse, hashlib, json
from . import n88_dataset_builder

REQUIRED = ('prediction_lock.json','notebook87_verdict.json','tables/paired_hitl_ambiguous_truth.parquet')

def validate_n87(root, run):
    root, run = Path(root).resolve(), Path(run).resolve()
    allowed = (root/'paired_hitl_development'/'runs').resolve()
    if not run.is_relative_to(allowed):
        raise RuntimeError('N87 run must be under the project N87 runs directory')
    missing=[name for name in REQUIRED if not (run/name).is_file()]
    if missing: raise RuntimeError(f'N87 incomplete: {missing}')
    lock=json.loads((run/'prediction_lock.json').read_text())
    verdict=json.loads((run/'notebook87_verdict.json').read_text())
    if lock.get('state')!='CLOSED_BEFORE_CLEAN_TRUTH' or lock.get('clean_truth_read') is not False:
        raise RuntimeError('N87 prediction/truth separation not established')
    if verdict.get('automatic_promotion') is not False:
        raise RuntimeError('N87 promotion status invalid')
    locks=root/'paired_hitl_development'/'locks'
    for name in ('paired_hitl_review_manifest.csv','paired_hitl_review_lock.json'):
        if not (locks/name).is_file():raise RuntimeError(f'Missing authoritative review lock: {name}')
    return run

def build(root,run,out=None):
    root=Path(root).resolve()
    run=validate_n87(root,run)
    out=Path(out).resolve() if out else None
    if out is not None and out.exists():raise RuntimeError('Refusing to overwrite existing N88 output')
    return n88_dataset_builder.main(root,run,out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--n87-run',type=Path,required=True)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    build(a.project_root,a.n87_run,a.output)
