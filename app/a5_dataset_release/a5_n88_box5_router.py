"""Additive N88 download endpoint; mount alongside existing A5 native router.
Requires completed authoritative Notebook 87 run on the server.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import io, os, json
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from app.common import find_child_directory
from . import n87_n88_integrated

router = APIRouter(prefix='/api/a5-native', tags=['A5 N88 dataset'])
ROOT = Path(os.getenv('A5_N88_PROJECT_ROOT', '/data/MusicAnnotationProject')).resolve()
RUNS = ROOT / 'paired_hitl_development' / 'runs'

class N88Request(BaseModel):
    run_id: str

@router.get('/n88-runs')
def n88_runs():
    if not RUNS.is_dir():
        return {'runs': [], 'reason': 'Authoritative N87 run directory not available on server'}
    names=[]
    for p in sorted(RUNS.iterdir(), reverse=True):
        if p.is_dir() and p.name not in ('.','..') and all((p/r).is_file() for r in n87_n88_integrated.REQUIRED):
            names.append(p.name)
    return {'runs': names}

@router.post('/build-n88')
def build_n88(req: N88Request):
    if not req.run_id or '/' in req.run_id or '\\' in req.run_id or req.run_id in ('.','..'):
        raise HTTPException(422, 'Invalid run ID')
    try:
        run = find_child_directory(RUNS, req.run_id)
    except FileNotFoundError:
        raise HTTPException(404, 'Authoritative N87 run not found')
    try:
        n87_n88_integrated.validate_n87(ROOT, run)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(409, str(exc)) from exc
    with TemporaryDirectory(prefix='n88_ui_') as tmp:
        out=Path(tmp)/'dataset'
        try:
            n87_n88_integrated.build(ROOT, run, out)
            if not (out/'dataset_manifest.json').is_file():
                raise RuntimeError('N88 dataset manifest missing')
            manifest=json.loads((out/'dataset_manifest.json').read_text())
            if not manifest.get('development_only') or not manifest.get('no_model_training'):
                raise RuntimeError('Dataset lacks required non-release assertions')
            buffer=io.BytesIO()
            with ZipFile(buffer,'w',ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
                for file in sorted(out.rglob('*')):
                    if file.is_file():
                        z.write(file,file.relative_to(out).as_posix())
            return Response(buffer.getvalue(),media_type='application/zip',headers={
                'Content-Disposition': 'attachment; filename="a5_n88_evidence.zip"',
                'Cache-Control':'no-store'})
        except (RuntimeError,ValueError,KeyError,FileNotFoundError) as exc:
            raise HTTPException(422, f'N88 build blocked: {exc}') from exc
