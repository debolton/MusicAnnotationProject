"""S3-backed A5 build-only workflow. N88 stores losslessly compressed page caches."""
import json
import os
import re
import tempfile
import uuid
import time
import threading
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
N88_LABELS = 'music_annotation_evidence/a5_n88/provisional_labels/'
N88_LABEL_OUTCOMES = 'music_annotation_evidence/a5_n88/label_outcomes/'
PREMOVE = 'music_annotation_evidence/v89_p_remove/datasets/'
RECON = 'music_annotation_evidence/v89_p_print/reconciliation/v1/'


class Pages(BaseModel):
    lock_id: str
    pages: list[str]


class Release(BaseModel):
    release_id: str
    pprint_run_id: str | None = None


from app.common import find_child_directory, sha256_bytes as sha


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


@router.post('/publish-n87')
def publish_n87(req: Pages):
    from .a5_n87_replacement import generate, sha256_file

    env = {name: os.getenv(name, '') for name in native.ASSET_ENV}
    missing = [name for name, p in env.items() if not p or not Path(p).exists()]
    if missing:
        raise HTTPException(503, 'N87 runtime assets missing: ' + ', '.join(missing))
    s3, bucket, commit = native.selected(req)
    source_lock = paired_source_lock(s3, bucket, req.lock_id)
    locked_pages = {row.get('page'): row for row in source_lock['pages']}
    if not set(req.pages).issubset(locked_pages):
        raise HTTPException(409, 'Paired source lock page roster mismatch')
    # Server-side duplicate guard; the dropdown is not an authority boundary.
    if req.lock_id in native.n87_completed_sources(s3, bucket):
        raise HTTPException(409, 'N87 evidence already committed for this published release')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        roster = []
        for page_index, page in enumerate(sorted(req.pages)):
            m = native.metadata(s3, bucket, req.lock_id, page)
            native.approved(m, page)
            native.require_intended_use(m, {'model_training'})
            registration = locked_pages[page].get('registration_review') or {}
            if (registration.get('accepted') is not True
                    or registration.get('aligned_sha256') != m['files'].get('returned_aligned.png')
                    or registration.get('homography_sha256') != m['files'].get('homography.json')):
                raise HTTPException(409, f'{page}: registration approval is missing or changed')
            files = native.verified_files(
                s3, bucket, req.lock_id, page, m,
                filenames=('returned_aligned.png', 'authoritative_mask.png'),
            )
            observed = root / f'page-{page_index:04d}-observed.png'
            seed = root / f'page-{page_index:04d}-reviewed.png'
            observed.write_bytes(files['returned_aligned.png'])
            seed.write_bytes(files['authoritative_mask.png'])
            roster.append({
                'page': page, 'observed': str(observed),
                'reviewed_mask': str(seed),
                'reviewed_mask_sha256': m['files']['authoritative_mask.png'],
                'source_group': m['source_group'], 'intended_use': m['intended_use'],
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
                dest = find_child_directory(out, row['page'])
                (dest / 'observed.png').write_bytes(Path(row['observed']).read_bytes())
                (dest / 'reviewed_seed.png').write_bytes(Path(row['reviewed_mask']).read_bytes())
                with np.load(dest / 'arrays.npz', allow_pickle=False) as z:
                    amb = z['ambiguous']
                if not cv2.imwrite(str(dest / 'ambiguous.png'), np.asarray(amb, np.uint8) * 255):
                    raise RuntimeError('Could not persist ambiguous map')
            (out / 'source_identity.json').write_text(json.dumps({
                'source_lock': req.lock_id, 'selected_pages': sorted(req.pages), 'post_lock_truth': False,
                'training_authorised': False, 'observable_only_inputs': True,
                'intended_use': 'model_training',
            }))
            identity = sha((req.lock_id + uuid.uuid4().hex).encode())
            publish(s3, bucket, N87 + identity + '/', out)
            _invalidate_inventory()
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
        source_manifest = json.loads((src / 'manifest.json').read_text())
        source_pages = source_manifest.get('pages')
        if (not isinstance(source_pages, list) or not source_pages
                or any(not isinstance(row, dict)
                       or row.get('intended_use') != 'model_training'
                       for row in source_pages)):
            raise HTTPException(409, 'N87 source is not designated for general model training')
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
        _invalidate_inventory()
        return {'dataset_id': identity, **manifest}


def paired_source_lock(s3, bucket, lock):
    """Find the original prepared lock and verify its content-addressed payload."""
    base = native.PREFIX.removesuffix('releases/') + 'batches/'
    token = None
    matches = []
    while True:
        args = {'Bucket': bucket, 'Prefix': base, 'MaxKeys': 1000}
        if token:
            args['ContinuationToken'] = token
        response = s3.list_objects_v2(**args)
        for item in response.get('Contents', []):
            key = item['Key']
            match = re.fullmatch(re.escape(base) + r'([a-f0-9]{32})/manifest\.json', key)
            if not match:
                continue
            batch = native.json_at(s3, bucket, key)
            if (batch.get('batch_id') == match.group(1)
                    and batch.get('lock_id') == lock and batch.get('state') == 'PUBLISHED'):
                matches.append(match.group(1))
        if not response.get('IsTruncated'):
            break
        token = response.get('NextContinuationToken')
        if not token:
            raise HTTPException(502, 'Incomplete paired batch listing')
    if len(matches) != 1:
        raise HTTPException(409, 'Cannot uniquely trace paired release to its published batch')
    document = native.json_at(s3, bucket, base + matches[0] + '/locks/' + lock + '.json')
    payload = document.get('payload')
    if not isinstance(payload, dict):
        raise HTTPException(409, 'Invalid paired source lock')
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    if (document.get('lock_id') != lock or sha(canonical) != lock
            or payload.get('schema') != 'paired-scans-v1'
            or payload.get('batch_id') != matches[0]
            or not isinstance(payload.get('pages'), list)
            or any(not isinstance(page, dict) for page in payload['pages'])):
        raise HTTPException(409, 'Paired source lock does not match release')
    return payload


@router.post('/build-n88-provisional-labels')
def build_n88_provisional_labels(req: Release):
    """Create post-lock diagnostic labels, never a training-authorised dataset."""
    from . import n88_dataset_builder as builder
    import pandas as pd

    if not native.HEX.fullmatch(req.release_id):
        raise HTTPException(422, 'Invalid N87 release ID')
    s3, bucket = native.connection()
    if req.release_id not in list_commits(s3, bucket, N87):
        raise HTTPException(404, 'N87 evidence not committed')
    if no_labels_exist(s3, bucket, req.release_id, req.pprint_run_id):
        raise HTTPException(409, 'No labels exist for this N87 release')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, out = root / 'source', root / 'output'
        restore(s3, bucket, N87 + req.release_id + '/', src)
        identity = json.loads((src / 'source_identity.json').read_text())
        manifest = json.loads((src / 'manifest.json').read_text())
        if (not isinstance(manifest.get('pages'), list)
                or not manifest['pages']
                or any(row.get('intended_use') != 'model_training'
                       for row in manifest['pages'] if isinstance(row, dict))
                or any(not isinstance(row, dict) for row in manifest['pages'])):
            raise HTTPException(409, 'N87 source is not designated for general model training')
        lock, pages = identity.get('source_lock'), identity.get('selected_pages')
        records = manifest.get('pages')
        if 'selected_pages' not in identity and isinstance(records, list) and all(
                isinstance(record, dict) for record in records):
            pages = [record.get('page') for record in records]
        if (not isinstance(lock, str) or not native.HEX.fullmatch(lock)
                or not isinstance(pages, list) or not pages
                or not all(native.valid_page(page) for page in pages)
                or len(pages) != len(set(pages))
                or identity.get('post_lock_truth') is not False
                or manifest.get('schema') != 'a5-n87-a1-evidence-v3'
                or manifest.get('clean_truth_read') is not False
                or manifest.get('model_training') is not False):
            raise HTTPException(409, 'N87 observable lock is invalid')
        if (not isinstance(records, list) or any(not isinstance(r, dict) for r in records)
                or len(records) != len(pages)
                or {r.get('page') for r in records} != set(pages)):
            raise HTTPException(409, 'N87 page roster mismatch')
        native.committed(s3, bucket, lock)
        source_lock = paired_source_lock(s3, bucket, lock)
        locked_pages = source_lock['pages']
        if (len(locked_pages) != len({row.get('page') for row in locked_pages})
                or not set(pages).issubset({row.get('page') for row in locked_pages})):
            raise HTTPException(409, 'Paired source lock page roster mismatch')
        locked_by_page = {row['page']: row for row in locked_pages}
        available = native.list_pages(s3, bucket, lock)
        if not set(pages).issubset(available):
            raise HTTPException(409, 'Paired release page roster mismatch')
        pprint_operator = None
        pprint_identity = None
        if req.pprint_run_id:
            try:
                from app.pprint_training.pprint_run_runtime import load_operator
                env = {key: os.getenv(key, '') for key in (
                    'A5_N87_V89_OPERATOR', 'A5_N87_PRINT_BUNDLE', 'A5_N87_REMOVE_BUNDLE')}
                if not all(env.values()) or not Path(env['A5_N87_V89_OPERATOR']).is_file():
                    raise RuntimeError('Frozen V8.9 runtime assets unavailable')
                pprint_operator, pprint_identity = load_operator(
                    s3, bucket, req.pprint_run_id, root / 'challenger_pprint',
                    env['A5_N87_V89_OPERATOR'], env['A5_N87_PRINT_BUNDLE'],
                    env['A5_N87_REMOVE_BUNDLE'], device=os.getenv('A5_N87_DEVICE', 'cpu'))
            except Exception as exc:
                raise HTTPException(
                    409, f'p_print challenger unavailable: {type(exc).__name__}: {exc}') from exc
        out.mkdir()
        audit = []
        skipped_pages = []
        training_rows = []
        cache_root = out / 'observable_channel_cache'
        cache_root.mkdir()
        for record in sorted(records, key=lambda row: row['page']):
            page = record['page']
            m = native.metadata(s3, bucket, lock, page)
            native.approved(m, page)
            native.require_intended_use(m, {'model_training'})
            locked = locked_by_page[page]
            if (m['files'] != locked.get('files')
                    or m['source_group'] != source_lock.get('source_group')
                    or ('registration' in locked and m.get('registration') != locked['registration'])
                    or locked.get('review', {}).get('approved') is not True
                    or locked.get('review', {}).get('mask_sha256') != m['files'].get('authoritative_mask.png')):
                raise HTTPException(409, f'{page}: published metadata differs from approved source lock')
            files = native.verified_files(
                s3, bucket, lock, page, m,
                filenames=('returned_aligned.png', 'authoritative_mask.png'))
            if (record.get('source_group') != m['source_group']
                    or record.get('observed_sha256') != sha(files['returned_aligned.png'])
                    or record.get('reviewed_mask_sha256') != sha(files['authoritative_mask.png'])
                    or sha((src / page / 'observed.png').read_bytes()) != sha(files['returned_aligned.png'])
                    or sha((src / page / 'reviewed_seed.png').read_bytes()) != sha(files['authoritative_mask.png'])):
                raise HTTPException(409, f'{page}: N87 inputs do not match paired evidence')
            for name in ('arrays.npz', 'A1_BASELINE.png'):
                if sha((src / page / name).read_bytes()) != (record.get('outputs') or {}).get(name):
                    raise HTTPException(409, f'{page}: N87 output mismatch for {name}')
            observed = native.image(files['returned_aligned.png'], 'returned_aligned.png')
            seed = native.image(files['authoritative_mask.png'], 'authoritative_mask.png')
            challenger_p_print = None
            if pprint_operator is not None:
                challenger = pprint_operator.run_page(observed, seed, page=page)
                challenger_p_print = np.asarray(challenger.p_print, dtype=np.float32)
            files.update(native.verified_files(
                s3, bucket, lock, page, m, filenames=('clean.png', 'homography.json')))
            originals = {}
            for name in ('clean_original.bin', 'returned_original.bin'):
                expected = m['files'].get(name)
                if not isinstance(expected, str) or not native.HEX.fullmatch(expected):
                    raise HTTPException(409, f'{page}: missing {name} hash')
                raw = native.read(s3, bucket, native.release_prefix(lock) + 'pages/' + page + '/' + name)
                if sha(raw) != expected:
                    raise HTTPException(409, f'{page}: {name} hash mismatch')
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is None or image.ndim != 2 or image.size > 28_000_000:
                    raise HTTPException(422, f'{page}: invalid original scan')
                originals[name] = image
            clean = native.image(files['clean.png'], 'clean.png')
            if not np.array_equal(clean, originals['clean_original.bin']):
                raise HTTPException(409, f'{page}: clean raster does not match original')
            with np.load(src / page / 'arrays.npz', allow_pickle=False) as arrays:
                if 'ambiguous' not in arrays.files:
                    raise HTTPException(409, f'{page}: missing N87 candidates')
                ambiguous = arrays['ambiguous']
            try:
                registration = locked.get('registration', m.get('registration')) or {}
                if not isinstance(registration, dict):
                    raise ValueError('Invalid registration evidence')
                method = registration.get('rescue_method')
                affine_methods = ('translation', 'euclidean', 'affine', 'staff_euclidean',
                                  'staff_affine', 'manual', 'refine')
                if method is not None and method not in (*affine_methods, 'tiled'):
                    raise ValueError('Unknown registration rescue method')
                labels, valid = builder.paired_truth_labels(
                    clean, observed, originals['returned_original.bin'],
                    json.loads(files['homography.json']), ambiguous, affine=method in affine_methods,
                )
            except (ValueError, TypeError, cv2.error) as exc:
                raise HTTPException(409, f'{page}: invalid registration or candidates: {exc}') from exc
            candidate_rows = np.argwhere((labels == builder.LABELS['PRINT'])
                                         | (labels == builder.LABELS['ANNOTATION']))
            if not len(candidate_rows):
                candidates = int(np.count_nonzero(ambiguous))
                skipped_pages.append({
                    'page': page,
                    'source_group': m['source_group'],
                    'reason': 'NO_AMBIGUOUS_CANDIDATES' if not candidates else 'NO_SUPERVISED_LABELS',
                    'candidate_pixels': candidates,
                    'uncertain_pixels': int((labels == builder.LABELS['UNCERTAIN']).sum()),
                })
                continue
            dest = out / page
            dest.mkdir()
            np.savez_compressed(dest / 'labels.npz', labels=labels, observed_valid=valid)
            ambiguous_mask = (ambiguous > 0).astype(np.uint8)
            if not cv2.imwrite(str(dest / 'ambiguous.png'), ambiguous_mask * 255):
                raise HTTPException(500, f'{page}: could not save candidate map')
            if not cv2.imwrite(str(dest / 'observed.png'), observed):
                raise HTTPException(500, f'{page}: could not save observed image')
            if not cv2.imwrite(str(dest / 'reviewed_seed.png'),
                               native.image(files['authoritative_mask.png'], 'authoritative_mask.png')):
                raise HTTPException(500, f'{page}: could not save reviewed mask')
            (dest / 'A1_BASELINE.png').write_bytes((src / page / 'A1_BASELINE.png').read_bytes())
            truth_rows = np.argwhere(labels >= 0)
            truth = pd.DataFrame({'y': truth_rows[:, 0], 'x': truth_rows[:, 1]})
            arrays_path = src / page / 'arrays.npz'
            with np.load(arrays_path, allow_pickle=False) as arrays:
                values = {key: arrays[key] for key in arrays.files}
            if challenger_p_print is not None:
                values['p_print'] = challenger_p_print
            np.savez_compressed(dest / 'arrays.npz', **values)
            channels = builder.build_channels(dest, truth)
            builder.save_channel_cache(cache_root / page, channels)
            sampled_counts = {}
            for label in (builder.LABELS['PRINT'], builder.LABELS['ANNOTATION']):
                selected = candidate_rows[labels[tuple(candidate_rows.T)] == label]
                if len(selected) > builder.MAX_PER_PAGE_CLASS:
                    selected = selected[np.random.default_rng(builder.SEED + label).choice(
                        len(selected), builder.MAX_PER_PAGE_CLASS, replace=False)]
                sampled_counts[label] = len(selected)
                training_rows.extend({
                    'page': page, 'source_group': m['source_group'],
                    'y': int(y), 'x': int(x), 'label': int(label),
                } for y, x in selected)
            registration_review = locked.get('registration_review') or {}
            review_verified = (
                registration_review.get('accepted') is True
                and registration_review.get('aligned_sha256') == m['files']['returned_aligned.png']
                and registration_review.get('homography_sha256') == m['files']['homography.json']
            )
            audit.append({
                'page': page, 'source_group': m['source_group'],
                'paired_file_sha256': m['files'], 'mask_approval_verified': True,
                'registration_review_verified': review_verified,
                'registration_replay': 'affine-linear' if method in affine_methods else 'perspective-cubic',
                'pprint_run_id': req.pprint_run_id,
                'observed_valid_fraction': float(valid.mean()),
                'print': int((labels == builder.LABELS['PRINT']).sum()),
                'annotation': int((labels == builder.LABELS['ANNOTATION']).sum()),
                'uncertain': int((labels == builder.LABELS['UNCERTAIN']).sum()),
                'supervised_print_sampled': sampled_counts[builder.LABELS['PRINT']],
                'supervised_annotation_sampled': sampled_counts[builder.LABELS['ANNOTATION']],
            })
        if not training_rows:
            result = {'status': 'NO_SUPERVISED_PAGES', 'source_n87_release': req.release_id,
                      'pprint_run_id': req.pprint_run_id,
                      'intended_use': 'model_training',
                      'pages': [], 'skipped_pages': skipped_pages, 'training_ready': False}
            outcome_id = (req.release_id if req.pprint_run_id is None else
                          sha((req.release_id + '|' + req.pprint_run_id).encode()))
            s3.put_object(
                Bucket=bucket, Key=N88_LABEL_OUTCOMES + outcome_id + '.json',
                Body=json.dumps(result).encode())
            return result
        pd.DataFrame(training_rows).to_parquet(out / 'training_rows.parquet', index=False)
        (out / 'channel_schema.json').write_text(json.dumps({
            'channels': list(builder.CHANNELS), 'patch': 33,
            'labels': builder.LABELS, 'excluded_from_loss': [builder.LABELS['UNCERTAIN']],
            'cache_format': 'npz-deflate-lossless-v1',
            'pprint_run_id': req.pprint_run_id,
        }, indent=2))
        result = {
            'schema': 'a5-n88-provisional-labels-v1',
            'source_n87_release': req.release_id, 'source_lock': lock,
            'pprint_run_id': req.pprint_run_id,
            'pprint_identity': pprint_identity,
            'intended_use': 'model_training',
            'n87_model_identity': {
                'checkpoint_sha256': manifest.get('checkpoint_sha256'),
                'v89_operator_sha256': manifest.get('v89_operator_sha256'),
                'settings': manifest.get('n87_settings'),
            },
            'observable_only_inputs_recorded': identity.get('observable_only_inputs') is True,
            'coordinate_system': 'paired-clean-canvas',
            'label_policy': 'notebook87-adapted-clean-canvas-radius-1',
            'observed_validity': 'returned-to-clean-nearest-neighbour',
            'training_ready': False, 'labels_are_provisional': True,
            'blockers': ['Truth labels are heuristic and remain provisional',
                         'Source-group eligibility is checked when a training cohort is created'],
            'pages': audit,
            'skipped_pages': skipped_pages,
        }
        (out / 'manifest.json').write_text(json.dumps(result, indent=2))
        release_id = sha((req.release_id + sha((out / 'manifest.json').read_bytes())).encode())
        publish(s3, bucket, N88_LABELS + release_id + '/', out)
        return {'release_id': release_id, **result}


def no_labels_exist(s3, bucket, release_id, pprint_run_id=None):
    if not native.HEX.fullmatch(release_id):
        raise HTTPException(422, 'Invalid N87 release ID')
    try:
        outcome_id = (release_id if pprint_run_id is None else
                      sha((release_id + '|' + pprint_run_id).encode()))
        outcome = native.json_at(s3, bucket, N88_LABEL_OUTCOMES + outcome_id + '.json')
    except Exception as exc:
        cause = exc.__cause__ or exc
        if getattr(cause, 'response', {}).get('Error', {}).get('Code') in (
                'NoSuchKey', '404', 'NotFound'):
            return False
        raise
    if (outcome.get('status') != 'NO_SUPERVISED_PAGES'
            or outcome.get('source_n87_release') != release_id
                or outcome.get('pprint_run_id') != pprint_run_id
            or outcome.get('pages') != []
            or outcome.get('training_ready') is not False):
        raise HTTPException(409, 'Invalid N88 label outcome')
    return True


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


def _invalidate_inventory():
    global _INDEX_CACHE, _INDEX_EXPIRES
    with _INDEX_LOCK:
        _INDEX_CACHE = None
        _INDEX_EXPIRES = 0.0


# A short-lived, per-process snapshot prevents repeated S3 enumeration on page load.
# Refresh after a successful build via TTL; never cache a failed or partial scan.
_INDEX_LOCK = threading.Lock()
_INDEX_CACHE = None
_INDEX_EXPIRES = 0.0
_INDEX_TTL_SECONDS = 20


def _verified_json(s3, bucket, base, commit, filename):
    expected = (commit.get('files') or {}).get(filename)
    if not expected:
        return None
    raw = native.read(s3, bucket, base + filename)
    if sha(raw) != expected:
        raise HTTPException(409, 'Committed evidence hash mismatch: ' + base + filename)
    return json.loads(raw)


def _batch_names(s3, bucket, locks):
    base = native.PREFIX.removesuffix('releases/') + 'batches/'
    names = {}
    paginator = s3.get_paginator('list_objects_v2')
    for result in paginator.paginate(Bucket=bucket, Prefix=base):
        for item in result.get('Contents', []):
            key = item['Key']
            match = re.fullmatch(re.escape(base) + r'([a-f0-9]{32})/manifest\.json', key)
            if not match:
                continue
            manifest = native.json_at(s3, bucket, key)
            lock = manifest.get('lock_id')
            name = manifest.get('name')
            if (manifest.get('batch_id') == match.group(1) and
                    manifest.get('state') == 'PUBLISHED' and lock in locks and
                    isinstance(name, str) and name.strip()):
                names[lock] = name.strip()
    return names


def _pprint_identity(s3, bucket, base, dataset_id, commit):
    identity = _verified_json(s3, bucket, base, commit, 'source_identity.json')
    if identity and native.HEX.fullmatch(identity.get('source_lock') or '') and isinstance(identity.get('selected_pages'), list):
        return {'lock_id': identity['source_lock'], 'pages': sorted(identity['selected_pages'])}
    try:
        side = json.loads(native.read(s3, bucket, RECON + dataset_id + '.json'))
    except Exception as exc:
        if 'NoSuchKey' not in str(exc) and '404' not in str(exc) and 'Not Found' not in str(exc):
            raise
        side = None
    if (side and side.get('schema') == 'a5-pprint-reconciliation-v1' and
            side.get('dataset_id') == dataset_id and native.HEX.fullmatch(side.get('source_lock') or '') and
            isinstance(side.get('selected_pages'), list) and side.get('verified') is True):
        observable = _verified_json(s3, bucket, base, commit, 'observable_lock.json')
        if observable and sha(json.dumps(observable, sort_keys=True).encode()) == side.get('observable_semantic_json_sha256'):
            return {'lock_id': side['source_lock'], 'pages': sorted(side['selected_pages'])}
    return None


def _inventory(s3, bucket):
    """One inventory pass per type; source identities are never guessed."""
    global _INDEX_CACHE, _INDEX_EXPIRES
    with _INDEX_LOCK:
        if _INDEX_CACHE is not None and time.monotonic() < _INDEX_EXPIRES:
            return _INDEX_CACHE
        from . import a5_pprint_routes as pp
        paired = list_commits(s3, bucket, native.PREFIX)
        n87_ids = list_commits(s3, bucket, N87)
        n88_ids = list_commits(s3, bucket, N88)
        pp_ids = list_commits(s3, bucket, pp.PREFIX)
        pr_ids = list_commits(s3, bucket, PREMOVE)
        n87 = {}
        for rid in n87_ids:
            base = N87 + rid + '/'
            commit = native.json_at(s3, bucket, base + 'COMMIT.json')
            if commit.get('schema') != 'a5-build-only-v1':
                continue
            identity = _verified_json(s3,bucket,base,commit,'source_identity.json')
            if not identity:
                continue
            lock = identity.get('source_lock')
            roster = identity.get('selected_pages')
            if not isinstance(roster,list):
                manifest = _verified_json(s3,bucket,base,commit,'manifest.json') or {}
                roster = _manifest_pages(manifest)
            if native.HEX.fullmatch(lock or '') and isinstance(roster,list) and roster and len(roster)==len(set(roster)):
                n87[rid] = {'lock_id':lock,'pages':sorted(roster)}
        n88 = {}
        for did in n88_ids:
            base=N88+did+'/'
            commit=native.json_at(s3,bucket,base+'COMMIT.json')
            if commit.get('schema')!='a5-build-only-v1':
                continue
            manifest=_verified_json(s3,bucket,base,commit,'dataset_manifest.json')
            if manifest and manifest.get('status')=='BUILD_COMPLETE_TRAINING_BLOCKED':
                source=manifest.get('source_n87_release')
                if source in n87:
                    n88[did]={'n87_id':source,**n87[source]}
        pprint = {}
        legacy=[]
        for did in pp_ids:
            base=pp.PREFIX+did+'/'
            commit=native.json_at(s3,bucket,base+'COMMIT.json')
            if commit.get('schema')!='a5-build-only-v1':
                continue
            manifest=_verified_json(s3,bucket,base,commit,'dataset_manifest.json')
            if not manifest or manifest.get('status') not in ('BUILD_COMPLETE_TRAINING_BLOCKED','NO_ELIGIBLE_PRINT_PIXELS'):
                continue
            if manifest.get('status') == 'NO_ELIGIBLE_PRINT_PIXELS':
                observable = _verified_json(s3,bucket,base,commit,'observable_lock.json')
                rows = observable.get('pages') if isinstance(observable,dict) else None
                if (not isinstance(rows,list) or not rows or
                    manifest.get('eligible') != 0 or
                    manifest.get('training_authorised') is not False or
                    manifest.get('observable_lock_sha256') != commit.get('files',{}).get('observable_lock.json') or
                    any(not isinstance(x,dict) or x.get('eligible') != 0 for x in rows)):
                    raise HTTPException(409,'Invalid zero-pixel completion evidence: '+did)

            identity=_pprint_identity(s3,bucket,base,did,commit)
            if identity:
                pprint[did]=identity
            else:
                observable=_verified_json(s3,bucket,base,commit,'observable_lock.json')
                if observable:
                    legacy.append({'dataset_id':did,'pages':observable.get('pages',[]),
                                   'operator_sha256':observable.get('operator_source_sha256')})
        premove = {}
        for did in pr_ids:
            base=PREMOVE+did+'/'
            commit=native.json_at(s3,bucket,base+'COMMIT.json')
            if commit.get('schema')!='a5-build-only-v1':
                continue
            manifest=_verified_json(s3,bucket,base,commit,'dataset_manifest.json')
            if not manifest or manifest.get('status') not in ('BUILD_COMPLETE_TRAINING_BLOCKED','NO_CANDIDATES'):
                continue
            identity=_verified_json(s3,bucket,base,commit,'source_identity.json')
            if identity and native.HEX.fullmatch(identity.get('source_lock') or '') and isinstance(identity.get('selected_pages'),list):
                premove[did]={'lock_id':identity['source_lock'],'pages':sorted(identity['selected_pages'])}
        result={'paired':paired,'n87':n87,'n88':n88,'pprint':pprint,'premove':premove,'legacy':legacy,
                'batch_names':_batch_names(s3, bucket, set(paired))}
        _INDEX_CACHE=result
        _INDEX_EXPIRES=time.monotonic()+_INDEX_TTL_SECONDS
        return result


def _manifest_pages(manifest):
    for key in ('selected_pages','pages'):
        value=manifest.get(key)
        if isinstance(value,list):
            if all(isinstance(x,str) for x in value): return value
            if all(isinstance(x,dict) and isinstance(x.get('page'),str) for x in value):
                return [x['page'] for x in value]
    return None


def _stage_plan(s3,bucket,lock_id,pages,index=None):
    index=index if index is not None else _inventory(s3,bucket)
    roster=sorted(pages)
    n87=next(((rid,row) for rid,row in index['n87'].items()
              if row['lock_id']==lock_id and row['pages']==roster),None)
    n88=next(((did,row) for did,row in index['n88'].items()
              if n87 and row['n87_id']==n87[0]),None)
    pp=next(((did,row) for did,row in index['pprint'].items()
             if row['lock_id']==lock_id and row['pages']==roster),None)
    pr=next(((did,row) for did,row in index['premove'].items()
             if row['lock_id']==lock_id and row['pages']==roster),None)
    return {'n87':{'status':'complete' if n87 else 'missing','id':n87[0] if n87 else None},
            'premove':{'status':'complete' if pr else 'missing','id':pr[0] if pr else None},
            'n88':{'status':'complete' if n88 else 'missing','id':n88[0] if n88 else None},
            'pprint':{'status':'complete' if pp else 'unverified' if any(sorted(p.get('page') for p in row['pages'] if isinstance(p,dict))==roster for row in index['legacy']) else 'missing',
                      'id':pp[0] if pp else None}}


@router.get('/build-plan')
def build_plan(lock_id: str, pages: str):
    if not native.HEX.fullmatch(lock_id): raise HTTPException(422,'Invalid release identity')
    roster=[x for x in pages.split(',') if x]
    if not roster or len(set(roster))!=len(roster): raise HTTPException(422,'Invalid page selection')
    s3,bucket=native.connection()
    return _stage_plan(s3,bucket,lock_id,roster)


@router.get('/stage-queues')
def stage_queues():
    s3,bucket=native.connection()
    idx=_inventory(s3,bucket)
    batch_names=idx['batch_names']
    locks_with_n87={row['lock_id'] for row in idx['n87'].values()}
    ready_n87=[{'lock_id':lock,'batch_name':batch_names.get(lock),'pages':native.list_pages(s3,bucket,lock)}
               for lock in idx['paired'] if lock not in locks_with_n87]
    ready_n88=[{'release_id':rid,'lock_id':row['lock_id'],'batch_name':batch_names.get(row['lock_id']),'pages':row['pages']}
               for rid,row in idx['n87'].items()
               if not any(n['n87_id']==rid for n in idx['n88'].values())]
    completed={(row['lock_id'],tuple(row['pages'])) for row in idx['pprint'].values()}
    ready_pprint=[]
    for did,row in idx['n88'].items():
        if (row['lock_id'],tuple(row['pages'])) in completed:
            continue
        ready_pprint.append({'dataset_id':did,'lock_id':row['lock_id'],
                            'batch_name':batch_names.get(row['lock_id']),'pages':row['pages'],
                            'status':'reconciliation_required' if any(sorted(p.get('page') for p in legacy['pages'] if isinstance(p,dict))==row['pages'] for legacy in idx['legacy']) else 'ready'})
    premove_done={(row['lock_id'],tuple(row['pages'])) for row in idx['premove'].values()}
    ready_premove=[{'dataset_id':did,'n87_id':row['n87_id'],'lock_id':row['lock_id'],
                    'batch_name':batch_names.get(row['lock_id']),'pages':row['pages']}
                   for did,row in idx['n88'].items()
                   if (row['lock_id'],tuple(row['pages'])) not in premove_done]
    return {'n87':ready_n87,'n88':ready_n88,'pprint':ready_pprint,'premove':ready_premove,
            'historical_unverified':len(idx['legacy'])}


@router.get('/pending-build-releases')
def pending_build_releases():
    # Compatibility with earlier clients: stage 1 only, not every incomplete stage.
    return {'releases':stage_queues()['n87']}


class ReconciliationCommit(BaseModel):
    dataset_id: str
    source_lock: str


def _audit_legacy(s3,bucket,index):
    from . import v89_p_print_dataset_builder as builder
    from . import a5_pprint_routes as pp
    operator_path=os.getenv('A5_N87_V89_OPERATOR','')
    operator_hash=sha(Path(operator_path).read_bytes()) if operator_path and Path(operator_path).is_file() else None
    operator=None
    results=[]
    for legacy in index['legacy']:
        did=legacy['dataset_id']
        base=pp.PREFIX+did+'/'
        commit=native.json_at(s3,bucket,base+'COMMIT.json')
        observable=_verified_json(s3,bucket,base,commit,'observable_lock.json')
        roster=sorted(x['page'] for x in observable.get('pages',[]) if isinstance(x,dict) and isinstance(x.get('page'),str))
        result={'dataset_id':did,'status':'unverified','candidates':[],'pages':roster}
        if not roster or len(roster)!=len(observable.get('pages',[])):
            result['reason']='Invalid page roster';results.append(result);continue
        if operator_hash!=observable.get('operator_source_sha256'):
            result['reason']='Frozen operator source hash differs or is unavailable';results.append(result);continue
        if operator is None: operator=builder.frozen_module(operator_path)
        for lock in index['paired']:
            if not native.HEX.fullmatch(lock):continue
            if sorted(native.list_pages(s3,bucket,lock))!=roster:continue
            matched=True
            for entry in observable['pages']:
                page=entry['page']
                m=native.metadata(s3,bucket,lock,page)
                if m.get('source_group')!=entry.get('source_group'):
                    matched=False;break
                files=native.verified_files(s3,bucket,lock,page,m)
                obs=cv2.imdecode(np.frombuffer(files['returned_aligned.png'],np.uint8),cv2.IMREAD_GRAYSCALE)
                seed=cv2.imdecode(np.frombuffer(files['authoritative_mask.png'],np.uint8),cv2.IMREAD_GRAYSCALE)
                if obs is None or seed is None:
                    matched=False;break
                hashes=entry.get('observable_semantic_hashes') or {}
                prepared=(operator.prepare_mask(seed)>0).astype(np.uint8)
                if builder.array_sha(obs)!=hashes.get('obs') or builder.array_sha(prepared)!=hashes.get('mask'):
                    matched=False;break
            if matched:result['candidates'].append(lock)
        result['status']='matched' if len(result['candidates'])==1 else 'ambiguous' if result['candidates'] else 'unmatched'
        result['observable_semantic_json_sha256']=sha(json.dumps(observable,sort_keys=True).encode())
        results.append(result)
    return results


@router.get('/pprint-reconciliation-audit')
def pprint_reconciliation_audit():
    s3,bucket=native.connection()
    rows=_audit_legacy(s3,bucket,_inventory(s3,bucket))
    return {'read_only':True,'datasets':rows,'matched':sum(x['status']=='matched' for x in rows)}


@router.post('/pprint-reconciliation-commit')
def pprint_reconciliation_commit(req: ReconciliationCommit):
    if not native.HEX.fullmatch(req.dataset_id) or not native.HEX.fullmatch(req.source_lock):
        raise HTTPException(422,'Invalid identity')
    s3,bucket=native.connection()
    matches=[x for x in _audit_legacy(s3,bucket,_inventory(s3,bucket)) if x['dataset_id']==req.dataset_id]
    if len(matches)!=1 or matches[0]['status']!='matched' or matches[0]['candidates']!=[req.source_lock]:
        raise HTTPException(409,'Unique hash-verified source match required')
    row=matches[0]
    payload={'schema':'a5-pprint-reconciliation-v1','dataset_id':req.dataset_id,'source_lock':req.source_lock,
             'selected_pages':row['pages'],'observable_semantic_json_sha256':row['observable_semantic_json_sha256'],
             'verified':True,'method':'observed-and-prepared-mask-array-sha256'}
    raw=json.dumps(payload,sort_keys=True,separators=(',',':')).encode()
    key=RECON+req.dataset_id+'.json'
    try:
        s3.put_object(Bucket=bucket,Key=key,Body=raw,IfNoneMatch='*')
    except Exception:
        try: existing=native.read(s3,bucket,key)
        except Exception: raise
        if existing!=raw:raise HTTPException(409,'Conflicting reconciliation evidence already exists')
    _invalidate_inventory()
    return {'dataset_id':req.dataset_id,'source_lock':req.source_lock,'status':'reconciled'}
