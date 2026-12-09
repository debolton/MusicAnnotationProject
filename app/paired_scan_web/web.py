"""Standalone paired-scan evidence experiment web router.
Mount: app.include_router(router). Keep behind your existing operator authentication.
"""
from __future__ import annotations
import asyncio, io, json, tempfile, zipfile, shutil
from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from starlette.background import BackgroundTask
from .engine import main as run_experiment, EXT

router = APIRouter(tags=['paired-scan-evidence-experiment'])
HERE = Path(__file__).resolve().parent
MAX_TOTAL = 500 * 1024 * 1024
MAX_EACH = 40 * 1024 * 1024

def unpack_role(blob: bytes, dest: Path, role: str):
    try: archive=zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile as exc: raise HTTPException(422, f'{role}: invalid ZIP') from exc
    names=set()
    with archive:
        for entry in archive.infolist():
            if entry.is_dir(): continue
            name=Path(entry.filename.replace('\\','/')).name
            if not name or name.startswith('.') or Path(name).suffix.lower() not in EXT:
                raise HTTPException(422, f'{role}: unsupported image in ZIP')
            if name.casefold() in names: raise HTTPException(422, f'{role}: duplicate filename {name}')
            names.add(name.casefold())
            if entry.file_size>MAX_EACH:raise HTTPException(413,f'{role}: image too large')
            if len(names)>100:raise HTTPException(413,f'{role}: too many images')
            with archive.open(entry) as source, (dest/name).open('wb') as output:
                shutil.copyfileobj(source,output)
    if not names:raise HTTPException(422,f'{role}: no images')

@router.get('/paired-evidence-experiment')
def page():
    return FileResponse(HERE/'index.html',media_type='text/html',headers={'Cache-Control':'no-store'})

@router.post('/api/paired-evidence-experiment/run')
async def run(clean: UploadFile=File(...), annotated: UploadFile=File(...)):
    # Bound total input and process in an isolated temporary workspace. No S3 access.
    c=await clean.read(MAX_TOTAL+1)
    if len(c)>MAX_TOTAL:raise HTTPException(413,'Clean ZIP too large')
    a=await annotated.read(MAX_TOTAL+1)
    if len(a)>MAX_TOTAL:raise HTTPException(413,'Annotated ZIP too large')
    root=Path(tempfile.mkdtemp(prefix='paired-evidence-'))
    try:
        cd=root/'clean';ad=root/'annotated';cd.mkdir();ad.mkdir()
        unpack_role(c,cd,'Clean');unpack_role(a,ad,'Annotated')
        # Exact matching is enforced in the engine before any processing.
        out=root/'results'
        await asyncio.to_thread(run_experiment,['--clean-dir',str(cd),'--annotated-dir',str(ad),
                                                '--out-dir',str(out),'--expected-pairs','10'])
        result=root/'results.zip'
        with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.rglob('*')):
                if f.is_file():z.write(f,f.relative_to(out).as_posix())
        return FileResponse(result,media_type='application/zip',filename='paired_evidence_results.zip',
                            background=BackgroundTask(shutil.rmtree,root,ignore_errors=True))
    except HTTPException:
        shutil.rmtree(root,ignore_errors=True);raise
    except Exception as exc:
        # Do not leak local paths or internal tracebacks in the public response.
        shutil.rmtree(root,ignore_errors=True)
        raise HTTPException(422,'Experiment failed. Check server logs for registration or input errors.') from exc
