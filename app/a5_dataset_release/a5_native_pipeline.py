"""Read-only paired-scans-v1 reader and N87 evidence preparation gate.
Never authorises dataset release or training. No artificial contract/roster env vars.
"""
import hashlib, io, json, os, re, tempfile, zipfile
from pathlib import Path
import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

router = APIRouter(prefix='/api/a5-native', tags=['A5 native release'])
PREFIX = 'music_annotation_evidence/paired_scan_evidence/v1/releases/'
HEX = re.compile(r'^[a-f0-9]{64}$')
PAGE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$')
REQUIRED = ('clean.png', 'returned_aligned.png', 'authoritative_mask.png', 'homography.json')
ASSET_ENV = ('A5_N87_YOLO_CHECKPOINT', 'A5_N87_V89_OPERATOR',
             'A5_N87_PRINT_BUNDLE', 'A5_N87_REMOVE_BUNDLE')
MAX_BYTES = 40000000


def connection():
    from app.dataset_ingestion import storage as store
    return store.client(), store.settings.bucket


def read(s3, bucket, key):
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
        if obj.get('ContentLength', 0) > MAX_BYTES:
            raise HTTPException(422, 'Object too large')
        data = obj['Body'].read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(422, 'Object too large')
        return data
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f'S3 read failed: {type(exc).__name__}: {exc}')


def json_at(s3, bucket, key):
    try:
        value = json.loads(read(s3, bucket, key))
        if not isinstance(value, dict):
            raise ValueError('Expected JSON object')
        return value
    except (ValueError, UnicodeError):
        raise HTTPException(422, f'Invalid JSON: {key}')


def release_prefix(lock):
    if not isinstance(lock, str) or not HEX.fullmatch(lock):
        raise HTTPException(422, 'Invalid lock ID')
    return PREFIX + lock + '/'


def committed(s3, bucket, lock):
    doc = json_at(s3, bucket, release_prefix(lock) + 'COMMIT.json')
    if (doc.get('schema') != 'paired-scans-v1' or doc.get('lock_id') != lock
            or type(doc.get('pages')) is not int or doc['pages'] < 1):
        raise HTTPException(422, 'Invalid paired-scans-v1 COMMIT')
    return doc


def list_pages(s3, bucket, lock):
    base = release_prefix(lock) + 'pages/'
    items, token = set(), None
    while True:
        kw = {'Bucket': bucket, 'Prefix': base, 'MaxKeys': 1000}
        if token:
            kw['ContinuationToken'] = token
        result = s3.list_objects_v2(**kw)
        for obj in result.get('Contents', []):
            key = obj['Key']
            if key.startswith(base) and key.endswith('/metadata.json'):
                page = key[len(base):-len('/metadata.json')]
                if PAGE.fullmatch(page) and page not in ('.', '..'):
                    items.add(page)
        if not result.get('IsTruncated'):
            break
        token = result.get('NextContinuationToken')
        if not token:
            raise HTTPException(502, 'Incomplete S3 listing')
    return sorted(items)


def metadata(s3, bucket, lock, page):
    if not isinstance(page, str) or not PAGE.fullmatch(page) or page in ('.', '..'):
        raise HTTPException(422, 'Invalid page')
    m = json_at(s3, bucket, release_prefix(lock) + 'pages/' + page + '/metadata.json')
    if m.get('page') != page or not isinstance(m.get('files'), dict):
        raise HTTPException(422, f'{page}: invalid metadata')
    return m


def page_gate(m):
    errors = []
    if m.get('review', {}).get('approved') is not True:
        errors.append('not human approved')
    if m.get('review', {}).get('mask_sha256') != m.get('files', {}).get('authoritative_mask.png'):
        errors.append('review mask hash differs from file hash')
    if m.get('training_eligibility') != 'ELIGIBLE':
        errors.append('training eligibility not authorised')
    if m.get('registration', {}).get('automatic_gate') != 'PASS':
        errors.append('registration automatic gate is not PASS')
    return errors


def image(data, name):
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 2 or a.dtype != np.uint8:
        raise HTTPException(422, f'{name}: expected grayscale 8-bit PNG')
    return a


def verified_files(s3, bucket, lock, page, m):
    base = release_prefix(lock) + 'pages/' + page + '/'
    files, arrays = {}, {}
    for filename in REQUIRED:
        expected = m['files'].get(filename)
        if not isinstance(expected, str) or not HEX.fullmatch(expected):
            raise HTTPException(422, f'{page}: missing SHA256 {filename}')
        data = read(s3, bucket, base + filename)
        if hashlib.sha256(data).hexdigest() != expected:
            raise HTTPException(409, f'{page}: tampered {filename}')
        files[filename] = data
        if filename.endswith('.png'):
            arrays[filename] = image(data, filename)
        else:
            try:
                if not isinstance(json.loads(data), (dict, list)):
                    raise ValueError('Invalid homography')
            except (ValueError, UnicodeError):
                raise HTTPException(422, f'{page}: invalid homography JSON')
    if len({a.shape for a in arrays.values()}) != 1:
        raise HTTPException(409, f'{page}: image shape mismatch')
    if not np.isin(arrays['authoritative_mask.png'], [0, 255]).all():
        raise HTTPException(409, f'{page}: nonbinary mask')
    return files


def selection(req):
    s3, bucket = connection()
    commit = committed(s3, bucket, req.lock_id)
    available = list_pages(s3, bucket, req.lock_id)
    if len(available) != commit['pages']:
        raise HTTPException(409, 'Incomplete release')
    if (not req.pages or len(req.pages) != len(set(req.pages))
            or not set(req.pages).issubset(available)):
        raise HTTPException(422, 'Invalid page selection')
    return s3, bucket, commit


@router.get('/releases')
def releases():
    s3, bucket = connection()
    items, token = set(), None
    while True:
        kw = {'Bucket': bucket, 'Prefix': PREFIX, 'MaxKeys': 1000}
        if token:
            kw['ContinuationToken'] = token
        result = s3.list_objects_v2(**kw)
        for obj in result.get('Contents', []):
            key = obj['Key']
            if key.startswith(PREFIX):
                suffix = key[len(PREFIX):]
                if suffix.endswith('/COMMIT.json'):
                    lock = suffix[:-len('/COMMIT.json')]
                    if HEX.fullmatch(lock):
                        items.add(lock)
        if not result.get('IsTruncated'):
            break
        token = result.get('NextContinuationToken')
        if not token:
            raise HTTPException(502, 'Incomplete S3 listing')
    return {'releases': [{'lock_id': lock} for lock in sorted(items)]}


@router.get('/inspect')
def inspect(lock_id: str):
    s3, bucket = connection()
    commit = committed(s3, bucket, lock_id)
    pages = list_pages(s3, bucket, lock_id)
    if len(pages) != commit['pages']:
        raise HTTPException(409, 'COMMIT page count differs from metadata count')
    records = []
    for page in pages:
        m = metadata(s3, bucket, lock_id, page)
        records.append({'page': page, 'edition': m.get('edition'),
                        'source_group': m.get('source_group'),
                        'approved': m.get('review', {}).get('approved'),
                        'registration_gate': m.get('registration', {}).get('automatic_gate'),
                        'eligibility': m.get('training_eligibility'),
                        'warnings': page_gate(m)})
    return {'lock_id': lock_id, 'commit': commit, 'pages': records,
            'status': 'PAIRED_EVIDENCE_NOT_A5_TRAIN_READY'}


class Build(BaseModel):
    lock_id: str
    pages: list[str]


@router.post('/prepare')
def prepare(req: Build):
    s3, bucket, commit = selection(req)
    entries, records = [], []
    for page in sorted(req.pages):
        m = metadata(s3, bucket, req.lock_id, page)
        if m.get('review', {}).get('approved') is not True:
            raise HTTPException(409, f'{page}: unapproved mask')
        if m.get('review', {}).get('mask_sha256') != m['files'].get('authoritative_mask.png'):
            raise HTTPException(409, f'{page}: review hash mismatch')
        if not m.get('source_group'):
            raise HTTPException(422, f'{page}: missing source group')
        files = verified_files(s3, bucket, req.lock_id, page, m)
        entries.extend((f'pages/{page}/{name}', data) for name, data in files.items())
        entries.append((f'pages/{page}/metadata.json', json.dumps(m, indent=2).encode()))
        records.append({'page': page, 'source_group': m['source_group'],
                        'edition': m.get('edition'), 'review_approved': True,
                        'registration_gate': m.get('registration', {}).get('automatic_gate'),
                        'training_eligibility': m.get('training_eligibility'),
                        'sha256': {name: hashlib.sha256(data).hexdigest()
                                   for name, data in files.items()},
                        'status': 'VERIFIED_PAIRED_EVIDENCE'})
    manifest = {'schema': 'a5-n88-native-ingestor-preparation-v1',
                'lock_id': req.lock_id, 'source_commit': commit, 'pages': records,
                'status': 'VERIFIED_PAIRED_EVIDENCE_NOT_A5_TRAIN_READY',
                'a1_route_status': 'NOT_GENERATED',
                'yolo_probability_status': 'NOT_GENERATED',
                'n87_label_status': 'NOT_GENERATED',
                'training_authorised': False, 'source_role': 'paired_scan_evidence',
                'no_s3_writes': True}
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
        for path, data in entries:
            z.writestr(path, data)
        z.writestr('preparation_manifest.json', json.dumps(manifest, indent=2))
        z.writestr('COMMIT.json', json.dumps(commit, indent=2))
        z.writestr('README.txt', 'Verified paired-scan evidence only. N87/N88 audit required before training.\n')
    return Response(b.getvalue(), media_type='application/zip', headers={
        'Content-Disposition': 'attachment; filename="a5_verified_ingestor_evidence.zip"',
        'Cache-Control': 'no-store'})


class N87Build(BaseModel):
    lock_id: str
    pages: list[str]


@router.get('/n87-config')
def n87_config():
    return {'configured': {name: bool(os.getenv(name)) for name in ASSET_ENV},
            'requires': 'S3 COMMIT n87_frozen_assets and explicit page-level development approval',
            'status': 'N87_GENERATOR_ONLY_NOT_TRAINING_READY'}


def verified_frozen_assets(commit, env):
    """Trust the pre-existing immutable release identity, not a self-generated hash."""
    from .a5_n87_replacement import sha256_file
    frozen = commit.get('n87_frozen_assets')
    if not isinstance(frozen, dict):
        raise HTTPException(409, 'COMMIT lacks independently pinned n87_frozen_assets')
    contract = {}
    for field, name in [('yolo_checkpoint_sha256', 'A5_N87_YOLO_CHECKPOINT'),
                        ('v89_operator_sha256', 'A5_N87_V89_OPERATOR')]:
        expected = frozen.get(field)
        if not isinstance(expected, str) or not HEX.fullmatch(expected):
            raise HTTPException(409, f'COMMIT lacks pinned {field}')
        actual = sha256_file(env[name])
        if actual != expected:
            raise HTTPException(409, f'Frozen asset mismatch: {field}')
        contract[field] = expected
    # The provider bundles must also be pinned in the release record.
    # A directory's name or existence is not evidence of its identity.
    for field, name in [('print_bundle_sha256', 'A5_N87_PRINT_BUNDLE'),
                        ('remove_bundle_sha256', 'A5_N87_REMOVE_BUNDLE')]:
        expected = frozen.get(field)
        if not isinstance(expected, str) or not HEX.fullmatch(expected):
            raise HTTPException(409, f'COMMIT lacks pinned {field}')
        root = Path(env[name])
        if not root.is_dir():
            raise HTTPException(503, f'Missing frozen bundle: {name}')
        h = hashlib.sha256()
        files = sorted(p for p in root.rglob('*') if p.is_file())
        if not files:
            raise HTTPException(409, f'Empty frozen bundle: {name}')
        for file in files:
            rel = file.relative_to(root).as_posix().encode()
            h.update(len(rel).to_bytes(8, 'big'))
            h.update(rel)
            h.update(bytes.fromhex(sha256_file(file)))
        if h.hexdigest() != expected:
            raise HTTPException(409, f'Frozen bundle mismatch: {field}')
    return contract


@router.post('/prepare-n87')
def prepare_n87(req: N87Build):
    from .a5_n87_replacement import generate
    env = {name: os.getenv(name, '') for name in ASSET_ENV}
    if any(not value or not Path(value).exists() for value in env.values()):
        raise HTTPException(503, 'Frozen N87 model/operator/bundles not installed')
    s3, bucket, commit = selection(req)
    contract = verified_frozen_assets(commit, env)
    with tempfile.TemporaryDirectory(prefix='a5_n87_') as tmp:
        root = Path(tmp)
        roster = []
        for page in sorted(req.pages):
            m = metadata(s3, bucket, req.lock_id, page)
            # No inference from mask approval or registration PASS to development role.
            if m.get('dataset_role') != 'PAIRED_HITL_DEVELOPMENT':
                raise HTTPException(409, f'{page}: not explicitly assigned to development')
            if m.get('training_eligibility') != 'ELIGIBLE':
                raise HTTPException(409, f'{page}: dataset audit has not authorised eligibility')
            if (m.get('registration_review', {}).get('accepted') is not True
                    or m.get('registration_review', {}).get('lock_id') != req.lock_id):
                raise HTTPException(409, f'{page}: missing release-bound registration review')
            if (m.get('review', {}).get('approved') is not True or
                    m.get('review', {}).get('mask_sha256') != m['files'].get('authoritative_mask.png')):
                raise HTTPException(409, f'{page}: human mask approval invalid')
            if not m.get('source_group'):
                raise HTTPException(409, f'{page}: missing source group')
            files = verified_files(s3, bucket, req.lock_id, page, m)
            # Do not supply clean.png to the generator.
            observed = root / f'{page}_observed.png'
            reviewed = root / f'{page}_reviewed.png'
            observed.write_bytes(files['returned_aligned.png'])
            reviewed.write_bytes(files['authoritative_mask.png'])
            roster.append({'page': page, 'observed': str(observed),
                           'reviewed_mask': str(reviewed),
                           'reviewed_mask_sha256': m['files']['authoritative_mask.png'],
                           'source_group': m['source_group'],
                           'role': 'PAIRED_HITL_DEVELOPMENT', 'review_approved': True})
        roster_path = root / 'verified_development_roster.json'
        roster_path.write_text(json.dumps(roster, indent=2))
        contract_path = root / 'verified_frozen_contract.json'
        contract_path.write_text(json.dumps(contract, indent=2))
        out = root / 'generated'
        try:
            result = generate(roster_path, env['A5_N87_YOLO_CHECKPOINT'],
                              env['A5_N87_V89_OPERATOR'], env['A5_N87_PRINT_BUNDLE'],
                              env['A5_N87_REMOVE_BUNDLE'], contract_path, out,
                              device=os.getenv('A5_N87_DEVICE', 'cpu'))
        except Exception as exc:
            raise HTTPException(422, f'N87 evidence blocked: {type(exc).__name__}: {exc}')
        if result.get('dataset_release') is not False or result.get('model_training') is not False:
            raise HTTPException(500, 'Generator violated non-release contract')
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for file in sorted(out.rglob('*')):
                if file.is_file():
                    z.write(file, 'n87_evidence/' + file.relative_to(out).as_posix())
            z.writestr('source_identity.json', json.dumps({
                'lock_id': req.lock_id, 'source_commit': commit,
                'frozen_assets': commit['n87_frozen_assets'],
                'status': 'N87_GENERATOR_EVIDENCE_ONLY_NOT_TRAINING_READY',
                'training_authorised': False}, indent=2))
        return Response(archive.getvalue(), media_type='application/zip', headers={
            'Content-Disposition': 'attachment; filename="a5_n87_generated_evidence.zip"',
            'Cache-Control': 'no-store'})
