"""Additive V8.9 p_print dataset endpoints. No model training or promotion."""
import json, tempfile, uuid, os
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from . import a5_native_pipeline as native
from . import a5_selfserve_routes as selfserve
from . import v89_p_print_dataset_builder as builder

router = APIRouter(prefix='/api/a5-native', tags=['V8.9 p_print dataset'])
PREFIX = 'music_annotation_evidence/v89_p_print/datasets/'
class Pages(BaseModel):
    lock_id: str
    pages: list[str]

@router.get('/pprint-datasets')
def pprint_datasets():
    s3, bucket = native.connection()
    rows = []
    for identity in selfserve.list_commits(s3, bucket, PREFIX):
        m = native.json_at(s3, bucket, PREFIX + identity + '/dataset_manifest.json')
        rows.append({'dataset_id': identity, 'pages': m.get('candidate_pages'),
                     'eligible': m.get('eligible'), 'status': m.get('status')})
    return {'datasets': rows}

@router.post('/build-pprint-from-s3')
def build_pprint_from_s3(req: Pages):
    s3, bucket, commit = native.selected(req)
    operator = os.getenv('A5_N87_V89_OPERATOR', '')
    if not operator or not Path(operator).is_file():
        raise HTTPException(503, 'Frozen V8.9 operator source unavailable')
    with tempfile.TemporaryDirectory(prefix='v89_pprint_') as tmp:
        root = Path(tmp); pages_dir = root / 'pages'; pages_dir.mkdir()
        for page in sorted(req.pages):
            m = native.metadata(s3, bucket, req.lock_id, page)
            native.approved(m, page)
            if m.get('training_eligibility') != 'ELIGIBLE' or m.get('registration', {}).get('automatic_gate') != 'PASS':
                raise HTTPException(409, f'{page}: training/registration gate not PASS')
            role = str(m.get('role') or m.get('data_role') or '').lower()
            if any(x in role for x in ('independent', 'holdout', 'test')):
                raise HTTPException(409, f'{page}: independent/test data excluded')
            files = native.verified_files(s3, bucket, req.lock_id, page, m)
            dest = pages_dir / page; dest.mkdir()
            for src, name in [('returned_aligned.png','observed.png'),
                              ('authoritative_mask.png','reviewed_seed.png'),('clean.png','clean.png')]:
                (dest/name).write_bytes(files[src])
            (dest/'metadata.json').write_text(json.dumps({'source_group':m['source_group'],'role':'development'}))
        output = root/'output'
        try:
            result = builder.build(pages_dir, output, operator)
            if result.get('training_authorised') is not False:
                raise RuntimeError('Unexpected training authorisation')
            identity = selfserve.sha((req.lock_id + json.dumps(req.pages,sort_keys=True) + result['observable_lock_sha256']).encode())
            selfserve.publish(s3, bucket, PREFIX + identity + '/', output)
            return {'dataset_id': identity, 'pages': result['candidate_pages'],
                    'eligible': result['eligible'], 'status': result['status'], 'training_ready': False}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f'p_print build failed: {type(exc).__name__}: {exc}') from exc
