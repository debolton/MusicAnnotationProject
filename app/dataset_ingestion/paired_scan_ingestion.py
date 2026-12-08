"""Paired-scan evidence staging for the Music Annotation Control Centre.

Mount with app.include_router(router). Requires fastapi, python-multipart,
opencv-python-headless and numpy. Data is stored under PAIR_SCAN_ROOT.

Security: mount behind the application's existing authenticated operator access;
this router does not implement authentication. Use a single application worker
or replace the local filesystem lock with a distributed lock.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix='/api/paired-scan-ingestion', tags=['paired-scan-ingestion'])
ROOT = Path(os.environ.get('PAIR_SCAN_ROOT', './data/paired_scans')).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
GUARD = threading.RLock()
MAX_FILE = 35 * 1024 * 1024
MAX_PAGES = 100
MAX_PIXELS = 28_000_000
ALLOWED = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
# Project V7.8-style registration defaults; override only with a reviewed config.
REG = {'max_feature_dimension': 1800, 'sift_features': 6000,
       'ratio_test': 0.75, 'ransac_threshold': 3.0,
       'minimum_matches': 20, 'minimum_inliers': 18,
       'minimum_inlier_percentage': 55.0}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(json.dumps(data, indent=2, sort_keys=True).encode())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.tmp-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def ident(value: str) -> str:
    if not re.fullmatch(r'[a-f0-9]{32}', value):
        raise HTTPException(400, 'Invalid batch identifier')
    return value


def key(name: str) -> str:
    """Exact filename-stem matching; never infer page identity from ordering."""
    name = Path(name.replace('\\', '/')).name
    if Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(400, f'Unsupported image type: {name}')
    stem = Path(name).stem.strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,100}', stem) or stem in ('.', '..'):
        raise HTTPException(400, f'Unsafe filename stem: {stem}')
    return stem


def safe_key(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,100}', value) or value in ('.', '..'):
        raise HTTPException(400, 'Invalid page identity')
    return value


def folder(batch_id: str) -> Path:
    p = ROOT / 'batches' / ident(batch_id)
    if not (p / 'manifest.json').is_file():
        raise HTTPException(404, 'Batch not found')
    return p


def manifest(p: Path) -> dict:
    return json.loads((p / 'manifest.json').read_text())


def page_record(p: Path, page: str) -> dict:
    page = safe_key(page)
    record = manifest(p)['pages'].get(page)
    if record is None:
        raise HTTPException(404, 'Page not found')
    return record


def grayscale(data: bytes) -> np.ndarray:
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None or a.ndim != 2 or a.size > MAX_PIXELS or min(a.shape) < 100:
        raise HTTPException(422, 'Unreadable, oversized or undersized image')
    return a


def png(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise HTTPException(500, 'Unable to encode image')
    return data.tobytes()


def aligned_pair(clean: np.ndarray, returned: np.ndarray):
    cs = min(1.0, REG['max_feature_dimension'] / max(clean.shape))
    rs = min(1.0, REG['max_feature_dimension'] / max(returned.shape))
    small_clean = cv2.resize(clean, None, fx=cs, fy=cs, interpolation=cv2.INTER_AREA)
    small_returned = cv2.resize(returned, None, fx=rs, fy=rs, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    sift = cv2.SIFT_create(nfeatures=REG['sift_features'], contrastThreshold=.015, edgeThreshold=15)
    rk, rd = sift.detectAndCompute(clahe.apply(small_returned), None)
    ck, cd = sift.detectAndCompute(clahe.apply(small_clean), None)
    if rd is None or cd is None:
        raise ValueError('Insufficient SIFT descriptors')
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=120))
    good = [m for pair in matcher.knnMatch(rd, cd, k=2)
            if len(pair) == 2 for m, n in [pair] if m.distance < REG['ratio_test'] * n.distance]
    if len(good) < REG['minimum_matches']:
        raise ValueError(f'Only {len(good)} feature matches')
    src = np.float32([rk[m.queryIdx].pt for m in good]) / rs
    dst = np.float32([ck[m.trainIdx].pt for m in good]) / cs
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, REG['ransac_threshold'],
                                    maxIters=15000, confidence=.999)
    if H is None or inliers is None or not np.isfinite(H).all():
        raise ValueError('Homography estimation failed')
    n = int(inliers.sum())
    percentage = 100.0 * n / len(good)
    aligned = cv2.warpPerspective(returned, H, (clean.shape[1], clean.shape[0]),
                                  flags=cv2.INTER_CUBIC, borderValue=255)
    # A separate human check is mandatory even when these heuristics pass.
    passed = n >= REG['minimum_inliers'] and percentage >= REG['minimum_inlier_percentage']
    return aligned, H, {'matches': len(good), 'inliers': n,
                         'inlier_percentage': round(percentage, 2),
                         'automatic_gate': 'PASS' if passed else 'REVIEW',
                         'registration_settings': REG}


def candidate_mask(clean: np.ndarray, aligned: np.ndarray):
    # Candidate only: never treated as authoritative without human review.
    diff = cv2.absdiff(clean, aligned)
    return np.where((diff > 35) & (aligned < 210), 255, 0).astype(np.uint8)


def review_preview(clean: np.ndarray, aligned: np.ndarray, mask: np.ndarray):
    rgb = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    rgb[mask > 0] = (60, 80, 225)
    return cv2.addWeighted(cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR), .55, rgb, .45, 0)


class Review(BaseModel):
    approved: bool
    notes: str = Field(min_length=5, max_length=2000)


class Prepare(BaseModel):
    expected_pages: list[str]


class Publish(BaseModel):
    lock_id: str


@router.post('/batches')
async def create_batch(
    name: Annotated[str, Form()],
    source_group: Annotated[str, Form()],
    clean: Annotated[list[UploadFile], File()],
    returned: Annotated[list[UploadFile], File()],
    edition: Annotated[str, Form()] = '',
):
    if not (1 <= len(name.strip()) <= 120 and 1 <= len(source_group.strip()) <= 120):
        raise HTTPException(422, 'Batch name and source group are required')
    if not clean or not returned or len(clean) > MAX_PAGES or len(returned) > MAX_PAGES:
        raise HTTPException(422, 'Each scan set must contain 1 to 100 images')
    sets = {}
    for role, uploads in [('clean', clean), ('returned', returned)]:
        records = {}
        for upload in uploads:
            stem = key(upload.filename or '')
            if stem in records:
                raise HTTPException(422, f'Duplicate {role} page stem: {stem}')
            data = await upload.read(MAX_FILE + 1)
            if len(data) > MAX_FILE:
                raise HTTPException(413, f'File exceeds 35 MB: {upload.filename}')
            grayscale(data)
            records[stem] = (upload.filename, data)
        sets[role] = records
    names = set(sets['clean']) | set(sets['returned'])
    if set(sets['clean']) != set(sets['returned']):
        missing_clean = sorted(set(sets['returned']) - set(sets['clean']))
        missing_returned = sorted(set(sets['clean']) - set(sets['returned']))
        raise HTTPException(422, {'unmatched_clean': missing_clean,
                                  'unmatched_returned': missing_returned,
                                  'message': 'Exact filename stems must match; no page-order guessing'})
    batch_id = uuid4().hex
    p = ROOT / 'batches' / batch_id
    p.mkdir(parents=True, exist_ok=False)
    try:
        pages = {}
        for stem in sorted(names):
            pages[stem] = {'status': 'UPLOADED', 'review': None, 'registration': None,
                           'files': {}, 'pair_id': None}
            for role in ('clean', 'returned'):
                filename, data = sets[role][stem]
                # Canonical lossless grayscale PNG; original bytes retained separately.
                path = p / 'pages' / stem / f'{role}_original.bin'
                atomic_bytes(path, data)
                pages[stem]['files'][role] = {'name': filename, 'sha256': digest(data),
                                               'bytes': len(data), 'path': str(path.relative_to(p))}
        record = {'batch_id': batch_id, 'name': name.strip(), 'source_group': source_group.strip(),
                  'edition': edition.strip()[:200], 'created_utc': utc(), 'state': 'DRAFT',
                  'pages': pages, 'lock_id': None}
        atomic_json(p / 'manifest.json', record)
    except Exception:
        shutil.rmtree(p, ignore_errors=True)
        raise
    return {'batch_id': batch_id, 'pages': len(pages), 'state': 'DRAFT'}


@router.get('/batches')
def list_batches():
    batches = []
    for f in sorted((ROOT / 'batches').glob('*/manifest.json')):
        try:
            m = json.loads(f.read_text())
            batches.append({'batch_id': m['batch_id'], 'name': m['name'],
                            'source_group': m['source_group'], 'state': m['state'],
                            'pages': len(m['pages']), 'created_utc': m['created_utc']})
        except (OSError, ValueError, KeyError):
            continue
    return {'batches': sorted(batches, key=lambda b: b['created_utc'], reverse=True)}


@router.get('/batches/{batch_id}')
def get_batch(batch_id: str):
    m = manifest(folder(batch_id))
    return {'batch_id': m['batch_id'], 'name': m['name'], 'source_group': m['source_group'],
            'edition': m['edition'], 'state': m['state'], 'lock_id': m['lock_id'],
            'pages': [{'page': page, 'status': record['status'],
                       'registration': record['registration'], 'review': record['review'],
                       'pair_id': record['pair_id']}
                      for page, record in sorted(m['pages'].items())]}


@router.post('/batches/{batch_id}/align')
def align_batch(batch_id: str):
    with GUARD:
        p = folder(batch_id)
        m = manifest(p)
        if m['state'] != 'DRAFT':
            raise HTTPException(409, 'Only draft batches can be aligned')
        for stem, record in m['pages'].items():
            if record['status'] != 'UPLOADED':
                continue
            page_dir = p / 'pages' / stem
            try:
                clean_bytes = (page_dir / 'clean_original.bin').read_bytes()
                returned_bytes = (page_dir / 'returned_original.bin').read_bytes()
                clean = grayscale(clean_bytes)
                returned = grayscale(returned_bytes)
                aligned, H, diagnostics = aligned_pair(clean, returned)
                candidate = candidate_mask(clean, aligned)
                atomic_bytes(page_dir / 'clean.png', png(clean))
                atomic_bytes(page_dir / 'returned_aligned.png', png(aligned))
                atomic_bytes(page_dir / 'candidate_mask.png', png(candidate))
                atomic_bytes(page_dir / 'overlay.png', png(review_preview(clean, aligned, candidate)))
                atomic_json(page_dir / 'homography.json', H.tolist())
                record['registration'] = diagnostics
                record['status'] = 'NEEDS_REVIEW' if diagnostics['automatic_gate'] == 'PASS' else 'REGISTRATION_REVIEW'
            except (ValueError, HTTPException, cv2.error) as exc:
                record['status'] = 'REGISTRATION_FAILED'
                record['registration'] = {'automatic_gate': 'FAIL', 'error': str(exc)}
            atomic_json(p / 'manifest.json', m)
        return get_batch(batch_id)


@router.get('/batches/{batch_id}/pages/{page}/image/{kind}')
def image(batch_id: str, page: str, kind: str):
    p = folder(batch_id)
    page_record(p, page)
    mapping = {'clean': 'clean.png', 'returned': 'returned_aligned.png',
               'candidate': 'candidate_mask.png', 'overlay': 'overlay.png',
               'reviewed': 'authoritative_mask.png'}
    if kind not in mapping:
        raise HTTPException(404, 'Unknown image type')
    path = p / 'pages' / page / mapping[kind]
    if not path.is_file():
        raise HTTPException(404, 'Image not yet available')
    return FileResponse(path, media_type='image/png', headers={'Cache-Control': 'no-store'})


@router.put('/batches/{batch_id}/pages/{page}/mask')
async def upload_mask(batch_id: str, page: str, mask: UploadFile = File(...)):
    with GUARD:
        p = folder(batch_id)
        m = manifest(p)
        if m['state'] != 'DRAFT':
            raise HTTPException(409, 'Prepared batches cannot be edited')
        record = m['pages'].get(safe_key(page))
        if record is None: raise HTTPException(404, 'Page not found')
        if record['status'] not in ('NEEDS_REVIEW', 'REGISTRATION_REVIEW', 'REVIEWED'):
            raise HTTPException(409, 'Align the page before uploading a mask')
        data = await mask.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            raise HTTPException(413, 'Mask exceeds size limit')
        raw = grayscale(data)
        clean = grayscale((p / 'pages' / page / 'clean.png').read_bytes())
        if raw.shape != clean.shape:
            raise HTTPException(422, 'Mask dimensions must equal aligned page dimensions')
        binary = np.where(raw > 127, 255, 0).astype(np.uint8)
        atomic_bytes(p / 'pages' / page / 'authoritative_mask.png', png(binary))
        record['review'] = None
        record['status'] = 'NEEDS_REVIEW' if record['registration']['automatic_gate'] == 'PASS' else 'REGISTRATION_REVIEW'
        atomic_json(p / 'manifest.json', m)
        return {'page': page, 'mask_sha256': digest(png(binary)), 'status': record['status']}


@router.post('/batches/{batch_id}/pages/{page}/review')
def review_page(batch_id: str, page: str, decision: Review):
    with GUARD:
        p = folder(batch_id)
        m = manifest(p)
        if m['state'] != 'DRAFT':
            raise HTTPException(409, 'Prepared batches cannot be edited')
        record = m['pages'].get(safe_key(page))
        if record is None: raise HTTPException(404, 'Page not found')
        if record['status'] not in ('NEEDS_REVIEW', 'REGISTRATION_REVIEW', 'REVIEWED'):
            raise HTTPException(409, 'Page must be aligned before review')
        if record['registration']['automatic_gate'] != 'PASS' and decision.approved:
            raise HTTPException(409, 'Automatic registration gate failed. Re-scan/re-align before approval.')
        mask_path = p / 'pages' / page / 'authoritative_mask.png'
        if decision.approved and not mask_path.is_file():
            raise HTTPException(409, 'Upload a reviewed authoritative mask first; candidate difference is not truth')
        record['review'] = {'approved': decision.approved, 'notes': decision.notes,
                            'reviewed_utc': utc(), 'mask_sha256': digest(mask_path.read_bytes()) if decision.approved else None}
        record['status'] = 'REVIEWED' if decision.approved else 'NEEDS_REVIEW'
        atomic_json(p / 'manifest.json', m)
        return {'page': page, 'status': record['status']}


def lock_payload(p: Path, m: dict):
    entries = []
    for page, r in sorted(m['pages'].items()):
        if r['status'] != 'REVIEWED' or not r['review'] or not r['review']['approved']:
            raise HTTPException(409, f'Page {page} has not been approved')
        files = {}
        for name in ('clean_original.bin', 'returned_original.bin', 'clean.png',
                     'returned_aligned.png', 'authoritative_mask.png', 'homography.json'):
            data = (p / 'pages' / page / name).read_bytes()
            files[name] = digest(data)
        if files['authoritative_mask.png'] != r['review']['mask_sha256']:
            raise HTTPException(409, f'Mask changed after review: {page}')
        entries.append({'page': page, 'files': files, 'registration': r['registration'],
                        'review': r['review']})
    return {'schema': 'paired-scans-v1', 'batch_id': m['batch_id'],
            'source_group': m['source_group'], 'edition': m['edition'],
            'pages': entries, 'registration_settings': REG}


@router.post('/batches/{batch_id}/prepare')
def prepare_batch(batch_id: str, request: Prepare):
    with GUARD:
        p = folder(batch_id)
        m = manifest(p)
        if m['state'] not in ('DRAFT', 'PREPARED'):
            raise HTTPException(409, 'Batch cannot be prepared in its current state')
        if len(request.expected_pages) != len(set(request.expected_pages)) or set(request.expected_pages) != set(m['pages']):
            raise HTTPException(409, 'Page selection differs from the batch roster')
        try:
            payload = lock_payload(p, m)
        except (OSError, ValueError) as exc:
            raise HTTPException(409, f'Incomplete or damaged evidence: {exc}') from exc
        lock_id = digest(canonical(payload))
        lock_path = p / 'locks' / f'{lock_id}.json'
        if lock_path.exists() and json.loads(lock_path.read_text())['payload'] != payload:
            raise HTTPException(409, 'Existing lock identity conflict')
        if not lock_path.exists():
            atomic_json(lock_path, {'lock_id': lock_id, 'payload': payload, 'created_utc': utc()})
        m['lock_id'] = lock_id
        m['state'] = 'PREPARED'
        atomic_json(p / 'manifest.json', m)
        return {'state': 'PREPARED', 'lock_id': lock_id, 'pages': len(payload['pages'])}


@router.post('/batches/{batch_id}/publish')
def publish_batch(batch_id: str, request: Publish):
    with GUARD:
        p = folder(batch_id)
        m = manifest(p)
        if m['state'] != 'PREPARED' or request.lock_id != m['lock_id']:
            raise HTTPException(409, 'Exact prepared lock required')
        lock_path = p / 'locks' / f'{m["lock_id"]}.json'
        if not lock_path.exists():
            raise HTTPException(409, 'Prepared lock missing')
        locked = json.loads(lock_path.read_text())['payload']
        if digest(canonical(locked)) != request.lock_id or locked != lock_payload(p, m):
            raise HTTPException(409, 'Evidence changed since preparation')
        # Immutable local release. No writes to existing YOLO/HF training libraries.
        target = ROOT / 'evidence' / request.lock_id
        if target.exists():
            raise HTTPException(409, 'Evidence release already exists; inspect before retrying')
        tmp = ROOT / 'evidence' / ('.staging-' + uuid4().hex)
        tmp.mkdir(parents=True, exist_ok=False)
        try:
            for entry in locked['pages']:
                page = entry['page']
                src = p / 'pages' / page
                dest = tmp / page
                dest.mkdir()
                for filename in entry['files']:
                    shutil.copy2(src / filename, dest / filename)
                    if digest((dest / filename).read_bytes()) != entry['files'][filename]:
                        raise RuntimeError(f'Copy integrity failed: {page}/{filename}')
                pair_id = digest(canonical({'page': page, 'files': entry['files']}))
                atomic_json(dest / 'metadata.json', {'pair_id': pair_id, 'page': page,
                            'source_group': m['source_group'], 'edition': m['edition'],
                            'registration': entry['registration'], 'review': entry['review'],
                            'training_eligibility': 'PENDING_DATASET_BUILDER_AUDIT',
                            'role': 'paired_scan_evidence', 'files': entry['files']})
                m['pages'][page]['pair_id'] = pair_id
            atomic_json(tmp / 'COMMIT.json', {'lock_id': request.lock_id,
                        'created_utc': utc(), 'pages': len(locked['pages']),
                        'dataset_release': False, 'model_training': False})
            tmp.rename(target)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        # Publish to the Control Centre's existing S3-compatible object store.
        # A COMMIT marker is uploaded last; downstream readers must require it.
        try:
            from .storage import client, key, settings
            remote_prefix = f'paired_scan_evidence/v1/{request.lock_id}'
            objects = sorted(x for x in target.rglob('*') if x.is_file() and x.name != 'COMMIT.json')
            for obj in objects:
                relative = obj.relative_to(target).as_posix()
                data = obj.read_bytes()
                client().put_object(Bucket=settings.bucket, Key=key(f'{remote_prefix}/{relative}'), Body=data,
                                    Metadata={'sha256': digest(data)})
                check = client().get_object(Bucket=settings.bucket, Key=key(f'{remote_prefix}/{relative}'))['Body'].read()
                if digest(check) != digest(data):
                    raise RuntimeError(f'Remote object verification failed: {relative}')
            marker = (target / 'COMMIT.json').read_bytes()
            client().put_object(Bucket=settings.bucket, Key=key(f'{remote_prefix}/COMMIT.json'), Body=marker,
                                Metadata={'sha256': digest(marker)})
        except Exception as exc:
            # Local evidence remains recoverable, but never report publication success.
            raise HTTPException(503, f'Durable object-store publication failed: {exc}') from exc
        m['state'] = 'PUBLISHED'
        atomic_json(p / 'manifest.json', m)
        return {'state': 'PUBLISHED', 'lock_id': request.lock_id,
                'evidence_path': str(target), 'object_prefix': remote_prefix, 'pages': len(locked['pages']),
                'dataset_release': False}
