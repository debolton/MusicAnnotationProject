"""S3-backed V8.9 p_remove dataset builder; same source approval gate as p_print."""
import json
import os
import tempfile
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from . import a5_native_pipeline as native
from . import a5_selfserve_routes as selfserve
from . import v89_p_remove_dataset_builder as builder

router = APIRouter(prefix='/api/a5-native', tags=['V8.9 p_remove dataset'])
PREFIX = selfserve.PREMOVE


class Pages(BaseModel):
    lock_id: str
    pages: list[str]


@router.get('/premove-datasets')
def premove_datasets():
    s3, bucket = native.connection()
    rows = []
    for identity in selfserve.list_commits(s3, bucket, PREFIX):
        m = native.json_at(s3, bucket, PREFIX + identity + '/dataset_manifest.json')
        rows.append({'dataset_id': identity, 'pages': m.get('candidate_pages'),
                     'candidates': m.get('candidates'), 'status': m.get('status')})
    return {'datasets': rows}


@router.post('/build-premove-from-s3')
def build_premove_from_s3(req: Pages):
    s3, bucket, _commit = native.selected(req)
    plan = selfserve._stage_plan(s3, bucket, req.lock_id, req.pages)
    if plan['premove']['status'] == 'complete':
        raise HTTPException(409, 'p_remove already committed for this source and page selection')
    env = {k: os.getenv(k, '') for k in ('A5_N87_V89_OPERATOR', 'A5_N87_PRINT_BUNDLE', 'A5_N87_REMOVE_BUNDLE')}
    if not env['A5_N87_V89_OPERATOR'] or not Path(env['A5_N87_V89_OPERATOR']).is_file():
        raise HTTPException(503, 'Frozen V8.9 operator source unavailable')
    with tempfile.TemporaryDirectory(prefix='v89_premove_') as tmp:
        root = Path(tmp)
        pages_dir = root / 'pages'
        pages_dir.mkdir()
        base_pages = pages_dir.resolve()
        for page in sorted(req.pages):
            page_path = Path(page)
            if (not page or page_path.is_absolute() or len(page_path.parts) != 1
                    or page in ('.', '..')):
                raise HTTPException(422, f'{page}: invalid page path')
            m = native.metadata(s3, bucket, req.lock_id, page)
            native.approved(m, page)
            role = str(m.get('role') or m.get('data_role') or '').lower()
            if any(x in role for x in ('independent', 'holdout', 'test')):
                raise HTTPException(409, f'{page}: independent/test data excluded')
            files = native.verified_files(s3, bucket, req.lock_id, page, m)
            dest = (pages_dir / page).resolve()
            try:
                dest.relative_to(base_pages)
            except ValueError:
                raise HTTPException(422, f'{page}: invalid page path')
            dest.mkdir()
            for src, name in [('returned_aligned.png', 'observed.png'),
                              ('authoritative_mask.png', 'reviewed_seed.png'),
                              ('clean.png', 'clean.png')]:
                (dest / name).write_bytes(files[src])
            (dest / 'metadata.json').write_text(json.dumps({
                'source_group': m['source_group'],
                'role': 'development',
                'source_lock': req.lock_id,
            }))
        output = root / 'output'
        try:
            result = builder.build(pages_dir, output, env['A5_N87_V89_OPERATOR'],
                                   env['A5_N87_PRINT_BUNDLE'], env['A5_N87_REMOVE_BUNDLE'],
                                   device=os.getenv('A5_N87_DEVICE', 'cpu'))
            if result.get('training_authorised') is not False:
                raise RuntimeError('Unexpected training authorisation')
            identity = selfserve.sha((req.lock_id + json.dumps(sorted(req.pages)) +
                                      result['observable_lock_sha256']).encode())
            (output / 'source_identity.json').write_text(json.dumps({
                'source_lock': req.lock_id, 'selected_pages': sorted(req.pages),
                'training_authorised': False}, sort_keys=True))
            selfserve.publish(s3, bucket, PREFIX + identity + '/', output)
            selfserve._invalidate_inventory()
            return {'dataset_id': identity, 'pages': result['candidate_pages'],
                    'candidates': result['candidates'], 'status': result['status'],
                    'training_ready': False}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f'p_remove build failed: {type(exc).__name__}: {exc}') from exc
