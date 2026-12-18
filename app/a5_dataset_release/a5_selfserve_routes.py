"""S3-backed A5 build-only workflow. N88 stores losslessly compressed page caches."""
import hashlib
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import a5_native_pipeline as native

router = APIRouter(prefix='/api/a5-native', tags=['A5 self-serve'])
N87 = 'music_annotation_evidence/a5_n87/releases/'
N88 = 'music_annotation_evidence/a5_n88/datasets/'


class Pages(BaseModel):
    lock_id: str
    pages: list[str]


class Release(BaseModel):
    release_id: str


def sha(data):
    return hashlib.sha256(data).hexdigest()


def publish(s3, bucket, prefix, folder):
    inventory = {}
    for p in sorted(Path(folder).rglob('*')):
        if not p.is_file():
            continue
        name = p.relative_to(folder).as_posix()
        raw = p.read_bytes()
        s3.put_object(Bucket=bucket, Key=prefix + name, Body=raw)
        inventory[name] = sha(raw)
    if not inventory:
        raise HTTPException(422, 'Empty evidence output')
    commit = {
        'schema': 'a5-build-only-v1',
        'files': inventory,
        'training_authorised': False,
        'utc': datetime.now(timezone.utc).isoformat(),
    }
    s3.put_object(Bucket=bucket, Key=prefix + 'COMMIT.json',
                  Body=json.dumps(commit).encode())


def list_commits(s3, bucket, prefix):
    names, token = [], None
    while True:
        kw = {'Bucket': bucket, 'Prefix': prefix, 'MaxKeys': 1000}
        if token:
            kw['ContinuationToken'] = token
        r = s3.list_objects_v2(**kw)
        for obj in r.get('Contents', []):
            key = obj['Key']
            if key.endswith('/COMMIT.json'):
                name = key[len(prefix):-len('/COMMIT.json')]
                if native.HEX.fullmatch(name):
                    names.append(name)
        if not r.get('IsTruncated'):
            break
        token = r.get('NextContinuationToken')
        if not token:
            raise HTTPException(502, 'Incomplete storage listing')
    return sorted(set(names))


def restore(s3, bucket, prefix, folder):
    commit = native.json_at(s3, bucket, prefix + 'COMMIT.json')
    if commit.get('schema') != 'a5-build-only-v1':
        raise HTTPException(409, 'Invalid saved evidence')
    for name, expected in commit['files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name:
            raise HTTPException(409, 'Unsafe evidence path')
        raw = native.read(s3, bucket, prefix + name)
        if sha(raw) != expected:
            raise HTTPException(409, 'Evidence hash mismatch: ' + name)
        dest = Path(folder) / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)


def completed_n88_sources(s3, bucket):
    """A source is complete only when its N88 manifest is covered by COMMIT."""
    completed = set()
    for identity in list_commits(s3, bucket, N88):
        base = N88 + identity + '/'
        commit = native.json_at(s3, bucket, base + 'COMMIT.json')
        files = commit.get('files') or {}
        expected = files.get('dataset_manifest.json')
        if commit.get('schema') != 'a5-build-only-v1' or not expected:
            continue
        raw = native.read(s3, bucket, base + 'dataset_manifest.json')
        if sha(raw) != expected:
            raise HTTPException(409, 'N88 manifest hash mismatch: ' + identity)
        manifest = json.loads(raw)
        source = manifest.get('source_n87_release')
        if (native.HEX.fullmatch(source or '') and
                manifest.get('status') == 'BUILD_COMPLETE_TRAINING_BLOCKED' and
                manifest.get('training_ready') is False):
            completed.add(source)
    return completed


@router.get('/n87-releases')
def n87_releases():
    s3, bucket = native.connection()
    return {'releases': sorted(set(list_commits(s3, bucket, N87)) - completed_n88_sources(s3, bucket))}


@router.get('/n88-datasets')
def n88_datasets():
    s3, bucket = native.connection()
    rows = []
    for identity in list_commits(s3, bucket, N88):
        m = native.json_at(s3, bucket, N88 + identity + '/dataset_manifest.json')
        rows.append({'dataset_id': identity, 'pages': m['pages'],
                     'status': m['status'], 'training_ready': False, 'source_n87_release': m.get('source_n87_release')})
    return {'datasets': rows}


@router.post('/publish-n87')
def publish_n87(req: Pages):
    from .a5_n87_replacement import generate, sha256_file

    env = {name: os.getenv(name, '') for name in native.ASSET_ENV}
    missing = [name for name, p in env.items() if not p or not Path(p).exists()]
    if missing:
        raise HTTPException(503, 'N87 runtime assets missing: ' + ', '.join(missing))
    s3, bucket, commit = native.selected(req)
    # Server-side duplicate guard; the dropdown is not an authority boundary.
    if req.lock_id in native.n87_completed_sources(s3, bucket):
        raise HTTPException(409, 'N87 evidence already committed for this published release')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        roster = []
        for page in sorted(req.pages):
            m = native.metadata(s3, bucket, req.lock_id, page)
            native.approved(m, page)
            files = native.verified_files(s3, bucket, req.lock_id, page, m)
            observed = root / (page + '_observed.png')
            seed = root / (page + '_reviewed.png')
            observed.write_bytes(files['returned_aligned.png'])
            seed.write_bytes(files['authoritative_mask.png'])
            roster.append({
                'page': page, 'observed': str(observed),
                'reviewed_mask': str(seed),
                'reviewed_mask_sha256': m['files']['authoritative_mask.png'],
                'source_group': m['source_group'],
                'role': 'PAIRED_HITL_DEVELOPMENT', 'review_approved': True,
            })
        rp = root / 'roster.json'
        rp.write_text(json.dumps(roster))
        cp = root / 'contract.json'
        cp.write_text(json.dumps({
            'yolo_checkpoint_sha256': sha256_file(env[native.ASSET_ENV[0]]),
            'v89_operator_sha256': sha256_file(env[native.ASSET_ENV[1]]),
        }))
        out = root / 'output'
        try:
            result = generate(
                rp, env[native.ASSET_ENV[0]], env[native.ASSET_ENV[1]],
                env[native.ASSET_ENV[2]], env[native.ASSET_ENV[3]], cp, out,
                device=os.getenv('A5_N87_DEVICE', 'cpu'),
            )
            if result.get('model_training') is not False:
                raise RuntimeError('N87 unexpectedly authorised training')
            for row in roster:
                dest = out / row['page']
                (dest / 'observed.png').write_bytes(Path(row['observed']).read_bytes())
                (dest / 'reviewed_seed.png').write_bytes(Path(row['reviewed_mask']).read_bytes())
                with np.load(dest / 'arrays.npz', allow_pickle=False) as z:
                    amb = z['ambiguous']
                if not cv2.imwrite(str(dest / 'ambiguous.png'), np.asarray(amb, np.uint8) * 255):
                    raise RuntimeError('Could not persist ambiguous map')
            (out / 'source_identity.json').write_text(json.dumps({
                'source_lock': req.lock_id, 'selected_pages': sorted(req.pages), 'post_lock_truth': False,
                'training_authorised': False,
            }))
            identity = sha((req.lock_id + uuid.uuid4().hex).encode())
            publish(s3, bucket, N87 + identity + '/', out)
            return {'release_id': identity, 'pages': len(roster),
                    'status': 'N87_EVIDENCE_SAVED', 'training_ready': False}
        except Exception as exc:
            raise HTTPException(422, f'N87 evidence failed: {type(exc).__name__}: {exc}') from exc


@router.post('/build-n88-from-s3')
def build_n88(req: Release):
    if not native.HEX.fullmatch(req.release_id):
        raise HTTPException(422, 'Invalid release ID')
    from . import n88_dataset_builder as builder
    import pandas as pd

    s3, bucket = native.connection()
    if req.release_id not in list_commits(s3, bucket, N87):
        raise HTTPException(404, 'N87 evidence not committed')
    if req.release_id in completed_n88_sources(s3, bucket):
        raise HTTPException(409, 'N88 dataset already committed for this N87 release')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / 'source'
        restore(s3, bucket, N87 + req.release_id + '/', src)
        out = root / 'output'
        out.mkdir()
        cache = out / 'observable_channel_cache'
        cache.mkdir()
        audit = []
        for page_dir in sorted(src.iterdir()):
            if not page_dir.is_dir() or not (page_dir / 'arrays.npz').is_file():
                continue
            arrays = builder.build_channels(
                page_dir,
                pd.DataFrame({'y': pd.Series(dtype=int), 'x': pd.Series(dtype=int)}),
            )
            # Shared lossless writer: one NPZ per page, no separate NPY channels.
            dest = cache / page_dir.name
            records = builder.save_channel_cache(dest, arrays)
            audit.append({'page': page_dir.name, 'channels': records})
        if not audit:
            raise HTTPException(422, 'No usable N87 pages')
        (out / 'channel_schema.json').write_text(json.dumps({
            'channels': list(builder.CHANNELS), 'patch': 33,
            'cache_format': 'npz-deflate-lossless-v1', 'training_ready': False,
        }))
        (out / 'channel_audit.json').write_text(json.dumps(audit))
        manifest = {
            'status': 'BUILD_COMPLETE_TRAINING_BLOCKED',
            'pages': len(audit), 'channel_count': len(builder.CHANNELS),
            'cache_format': 'npz-deflate-lossless-v1',
            'training_ready': False, 'labels_complete': False,
            'source_n87_release': req.release_id,
            'blockers': [
                'Authoritative post-lock labels unavailable',
                'Source-group split and eligibility audit incomplete',
            ],
        }
        (out / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2))
        identity = sha((req.release_id + sha((out / 'channel_audit.json').read_bytes())).encode())
        publish(s3, bucket, N88 + identity + '/', out)
        return {'dataset_id': identity, **manifest}


def _verified_file(s3, bucket, prefix, commit, filename):
    expected = (commit.get('files') or {}).get(filename)
    if not expected:
        return None
    try:
        raw = native.read(s3, bucket, prefix + filename)
        if sha(raw) != expected:
            return None
        return json.loads(raw)
    except Exception:
        return None


def _stage_plan(s3, bucket, lock_id, pages):
    selected = set(pages)
    n87 = {'status': 'missing', 'id': None}
    n88 = {'status': 'missing', 'id': None}
    pprint = {'status': 'missing', 'id': None}
    n88_sources = completed_n88_sources(s3, bucket)
    for identity in list_commits(s3, bucket, N87):
        prefix = N87 + identity + '/'
        try:
            commit = native.json_at(s3, bucket, prefix + 'COMMIT.json')
            source = _verified_file(s3, bucket, prefix, commit, 'source_identity.json')
            manifest = _verified_file(s3, bucket, prefix, commit, 'manifest.json')
            if not source or source.get('source_lock') != lock_id or not manifest:
                continue
            # Legacy N87 releases did not record the selected-page roster in source_identity.
            roster = source.get('selected_pages')
            if roster is None:
                # Only accept a legacy release if its committed manifest identifies the same pages.
                roster = _manifest_pages(manifest)
                if roster is None:
                    roster = sorted({name.split('/')[0] for name in (commit.get('files') or {}) if name.startswith('Page') and '/' in name}) or None
            if roster is None or set(roster) != selected:
                continue
            n87 = {'status': 'complete', 'id': identity}
            if identity in n88_sources:
                n88 = {'status': 'complete', 'id': identity}
                break
            # Prefer a source with completed N88 if multiple N87 builds exist.
        except Exception:
            continue
    from . import a5_pprint_routes as pprint_routes
    for identity in list_commits(s3, bucket, pprint_routes.PREFIX):
        prefix = pprint_routes.PREFIX + identity + '/'
        try:
            commit = native.json_at(s3, bucket, prefix + 'COMMIT.json')
            source = _verified_file(s3, bucket, prefix, commit, 'source_identity.json')
            if source and source.get('source_lock') == lock_id and set(source.get('selected_pages', [])) == selected:
                pprint = {'status': 'complete', 'id': identity}
                break
        except Exception:
            continue
    return {'n87': n87, 'n88': n88, 'pprint': pprint}


def _manifest_pages(manifest):
    # Fail closed for older schemas whose roster is not explicit.
    for key in ('selected_pages', 'pages'):
        value = manifest.get(key)
        if isinstance(value, list):
            if all(isinstance(x, str) for x in value):
                return value
            if all(isinstance(x, dict) and isinstance(x.get('page'), str) for x in value):
                return [x['page'] for x in value]
    return None


@router.get('/build-plan')
def build_plan(lock_id: str, pages: str):
    if not native.HEX.fullmatch(lock_id):
        raise HTTPException(422, 'Invalid release identity')
    selected = [x for x in pages.split(',') if x]
    if not selected or len(set(selected)) != len(selected):
        raise HTTPException(422, 'Select valid pages')
    s3, bucket = native.connection()
    return _stage_plan(s3, bucket, lock_id, selected)


@router.get('/pending-build-releases')
def pending_build_releases():
    s3, bucket = native.connection()
    releases = []
    for lock_id in list_commits(s3, bucket, native.PREFIX):
        try:
            # Published paired-scan COMMIT and metadata remain authoritative.
            commit = native.json_at(s3, bucket, native.release_prefix(lock_id) + 'COMMIT.json')
            if commit.get('schema') != 'paired-scans-v1':
                continue
            inspected = native.inspect(lock_id)
            pages = [row['page'] for row in inspected.get('pages', []) if row.get('approved')]
            if pages and not all(x['status'] == 'complete' for x in _stage_plan(s3, bucket, lock_id, pages).values()):
                releases.append({'lock_id': lock_id})
        except Exception:
            continue
    return {'releases': releases}
