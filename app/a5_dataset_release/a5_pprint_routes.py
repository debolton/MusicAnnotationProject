"""S3-backed V8.9 p_print evidence builder; same source approval gate as N87."""
import json
import os
import tempfile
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
    plan = selfserve._stage_plan(s3, bucket, req.lock_id, req.pages)
    if plan['pprint']['status'] == 'complete':
        raise HTTPException(409, 'p_print already committed for this source and page selection')
    if plan['pprint']['status'] == 'unverified':
        raise HTTPException(409, 'Historical p_print provenance unverified; reconcile before rebuilding')
    operator = os.getenv('A5_N87_V89_OPERATOR', '')
    if not operator or not Path(operator).is_file():
        raise HTTPException(503, 'Frozen V8.9 operator source unavailable')
    with tempfile.TemporaryDirectory(prefix='v89_pprint_') as tmp:
        root = Path(tmp)
        pages_dir = root / 'pages'
        pages_dir.mkdir()
        for page_index, page in enumerate(sorted(req.pages)):
            m = native.metadata(s3, bucket, req.lock_id, page)
            # Exactly the N87 evidence-preparation approval checks.
            # Does not require training_eligibility=ELIGIBLE or automatic_gate=PASS.
            native.approved(m, page)
            intended_use = native.require_intended_use(m, native.INTENDED_USES)
            role = str(m.get('role') or m.get('data_role') or '').lower()
            if any(x in role for x in ('independent', 'holdout', 'test')):
                raise HTTPException(409, f'{page}: independent/test data excluded')
            files = native.verified_files(s3, bucket, req.lock_id, page, m)
            dest = pages_dir / f'page-{page_index:04d}'
            dest.mkdir()
            for src, name in [('returned_aligned.png', 'observed.png'),
                              ('authoritative_mask.png', 'reviewed_seed.png'),
                              ('clean.png', 'clean.png')]:
                (dest / name).write_bytes(files[src])
            (dest / 'metadata.json').write_text(json.dumps({
                'page': page,
                'source_group': m['source_group'],
                'intended_use': intended_use,
                'role': 'development',
                'source_lock': req.lock_id,
                'registration_gate': m.get('registration', {}).get('automatic_gate'),
                'training_eligibility_at_build': m.get('training_eligibility'),
            }))
        output = root / 'output'
        try:
            result = builder.build(pages_dir, output, operator)
            if result.get('training_authorised') is not False:
                raise RuntimeError('Unexpected training authorisation')
            identity = selfserve.sha((req.lock_id + json.dumps(sorted(req.pages)) +
                                      result['observable_lock_sha256']).encode())
            (output / 'source_identity.json').write_text(json.dumps({
                'source_lock': req.lock_id, 'selected_pages': sorted(req.pages),
                'intended_uses': sorted({
                    native.metadata(s3, bucket, req.lock_id, page)['intended_use']
                    for page in req.pages
                }),
                'training_authorised': False}, sort_keys=True))
            selfserve.publish(s3, bucket, PREFIX + identity + '/', output)
            selfserve._invalidate_inventory()
            return {'dataset_id': identity, 'pages': result['candidate_pages'],
                    'eligible': result['eligible'], 'status': result['status'],
                    'training_ready': False}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, f'p_print build failed: {type(exc).__name__}: {exc}') from exc
