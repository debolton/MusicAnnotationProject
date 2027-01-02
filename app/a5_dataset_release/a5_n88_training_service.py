"""Development-only source-grouped trainer for committed N88 evidence."""
from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from app.training_status import StatusUploader
from app.training_timing import CudaBatchProfile, CudaLossAccumulator
from app.pprint_training.pprint_gpu_lane import gpu_lane
from . import a5_native_pipeline as native
from . import a5_selfserve_routes as selfserve
from . import n88_dataset_builder as builder

LABELS_PREFIX = selfserve.N88_LABELS
COHORTS_PREFIX = 'music_annotation_evidence/a5_n88/cohorts/'
RUNS_PREFIX = 'music_annotation_evidence/a5_n88/runs/'
MODEL_ID = 'a5-n88-context-cnn33-development-v1'
EPOCHS = 12
BATCH_SIZE = 512
LIVE_INTERVAL = 2.0
MEMMAPPED_PAGES = 8
PAGE_CACHE_DIR = Path(os.environ.get('N88_PAGE_CACHE_DIR')
                      or Path(tempfile.gettempdir()) / 'n88_page_cache')
LOG_LINES = 80
_guard = threading.Lock()
_jobs: dict[str, dict] = {}
_stops: dict[str, threading.Event] = {}


from app.common import sha256_bytes as sha


def _get(s3, bucket, key, expected=None):
    raw = native.read(s3, bucket, key)
    if expected and sha(raw) != expected:
        raise ValueError(f'Committed hash mismatch: {key}')
    return raw


def _label_release(s3, bucket, release_id):
    if not native.HEX.fullmatch(release_id):
        raise ValueError('Invalid provisional-label release ID')
    base = LABELS_PREFIX + release_id + '/'
    commit = native.json_at(s3, bucket, base + 'COMMIT.json')
    files = commit.get('files')
    if commit.get('schema') != 'a5-build-only-v1' or not isinstance(files, dict):
        raise ValueError(f'{release_id}: invalid commit')
    for name in ('manifest.json', 'training_rows.parquet', 'channel_schema.json'):
        if name not in files:
            raise ValueError(f'{release_id}: missing {name}')
    manifest = json.loads(_get(s3, bucket, base + 'manifest.json', files['manifest.json']))
    pprint_run_id = manifest.get('pprint_run_id')
    if (manifest.get('schema') != 'a5-n88-provisional-labels-v1'
            or manifest.get('training_ready') is not False
            or manifest.get('labels_are_provisional') is not True
            or manifest.get('intended_use') != 'model_training'
            or (pprint_run_id is not None
                and (not isinstance(pprint_run_id, str) or not native.HEX.fullmatch(pprint_run_id)))):
        raise ValueError(f'{release_id}: not a provisional N88 label release')
    pprint_identity = manifest.get('pprint_identity')
    if (pprint_run_id is None and pprint_identity is not None
            or pprint_run_id is not None
            and (not isinstance(pprint_identity, dict)
                 or pprint_identity.get('pprint_run_id') != pprint_run_id)):
        raise ValueError(f'{release_id}: p_print identity metadata mismatch')
    channel_schema = json.loads(_get(s3, bucket, base + 'channel_schema.json',
                                    files['channel_schema.json']))
    if (channel_schema.get('channels') != list(builder.CHANNELS)
            or channel_schema.get('patch') != 33
            or channel_schema.get('excluded_from_loss') != [builder.LABELS['UNCERTAIN']]
            or channel_schema.get('pprint_run_id') != pprint_run_id):
        raise ValueError(f'{release_id}: unsupported N88 channel schema')
    rows = pd.read_parquet(io.BytesIO(_get(
        s3, bucket, base + 'training_rows.parquet', files['training_rows.parquet'])))
    required = {'page', 'source_group', 'y', 'x', 'label'}
    if (not required.issubset(rows.columns) or rows[list(required)].isna().any().any()
            or not rows.label.isin([0, 1]).all()
            or rows.duplicated(['page', 'y', 'x']).any()):
        raise ValueError(f'{release_id}: invalid supervised training rows')
    if rows.groupby('page').source_group.nunique().gt(1).any():
        raise ValueError(f'{release_id}: page has multiple source groups')
    records = manifest.get('pages')
    if not isinstance(records, list) or not records:
        raise ValueError(f'{release_id}: empty page manifest')
    pages = {row.get('page'): row for row in records if isinstance(row, dict)}
    if len(pages) != len(records) or set(rows.page) - set(pages):
        raise ValueError(f'{release_id}: training rows do not match page roster')
    for page, record in pages.items():
        if not isinstance(record.get('source_group'), str) or not record['source_group']:
            raise ValueError(f'{release_id}/{page}: source group missing')
        if not record.get('mask_approval_verified'):
            raise ValueError(f'{release_id}/{page}: mask approval is not verified')
        archive_path = f'observable_channel_cache/{page}/observable_channels.npz'
        if archive_path not in files:
            raise ValueError(f'{release_id}/{page}: channel cache missing from commit')
        page_rows = rows.loc[rows.page == page, 'source_group']
        if not page_rows.empty and record.get('source_group') != page_rows.iloc[0]:
            raise ValueError(f'{release_id}/{page}: source group mismatch')
    return {'release_id': release_id, 'base': base, 'files': files,
            'manifest': manifest, 'rows': rows, 'pages': pages}


def list_datasets(s3, bucket):
    result, excluded = [], 0
    for release_id in selfserve.list_commits(s3, bucket, LABELS_PREFIX):
        try:
            release = _label_release(s3, bucket, release_id)
        except (ValueError, KeyError):
            excluded += 1
            continue
        rows = release['rows']
        result.append({
            'release_id': release_id,
            'source_lock': release['manifest'].get('source_lock'),
            'pprint_run_id': release['manifest'].get('pprint_run_id'),
            'pages': len(release['pages']),
            'source_groups': sorted(rows.source_group.astype(str).unique().tolist()),
            'samples': len(rows),
            'print': int((rows.label == 0).sum()),
            'annotation': int((rows.label == 1).sum()),
            'registration_review_verified': all(
                row.get('registration_review_verified') is True
                for row in release['pages'].values()),
            'training_ready': False,
            'role': 'DEVELOPMENT_ONLY',
        })
    return {'datasets': result, 'excluded': excluded}


def _passes_preflight(s3, bucket, identity, manifest):
    try:
        selfserve.preflight_n88_source(s3, bucket, identity, manifest)
    except HTTPException as exc:
        # A missing object rules out this release; other storage failures must surface.
        code = getattr(exc.__cause__, 'response', {}).get('Error', {}).get('Code')
        if exc.status_code not in (404, 409, 422) and code not in ('NoSuchKey', '404', 'NotFound'):
            raise
        return False
    except (ValueError, KeyError):
        return False
    return True


def list_n87_sources(s3, bucket, pprint_run_id=None, selectable_only=False):
    if pprint_run_id is not None and (
            not isinstance(pprint_run_id, str) or not native.HEX.fullmatch(pprint_run_id)):
        raise ValueError('Invalid p_print challenger ID')
    labelled_sources = set()
    for label_id in selfserve.list_commits(s3, bucket, LABELS_PREFIX):
        base = LABELS_PREFIX + label_id + '/'
        commit = native.json_at(s3, bucket, base + 'COMMIT.json')
        digest = (commit.get('files') or {}).get('manifest.json')
        if digest:
            manifest = json.loads(_get(s3, bucket, base + 'manifest.json', digest))
            if manifest.get('schema') == 'a5-n88-provisional-labels-v1':
                labelled_sources.add((manifest.get('source_n87_release'),
                                      manifest.get('pprint_run_id')))
    result, excluded = [], 0
    for release_id in selfserve.list_commits(s3, bucket, selfserve.N87):
        base = selfserve.N87 + release_id + '/'
        commit = native.json_at(s3, bucket, base + 'COMMIT.json')
        files = commit.get('files') or {}
        if (commit.get('schema') != 'a5-build-only-v1'
                or not {'manifest.json', 'source_identity.json'}.issubset(files)):
            continue
        manifest = json.loads(_get(s3, bucket, base + 'manifest.json', files['manifest.json']))
        identity = json.loads(_get(s3, bucket, base + 'source_identity.json',
                                   files['source_identity.json']))
        if (manifest.get('schema') != 'a5-n87-a1-evidence-v3'
                or manifest.get('model_training') is not False
                or manifest.get('clean_truth_read') is not False
                or identity.get('post_lock_truth') is not False
                or identity.get('training_authorised') is not False):
            continue
        labels_built = (release_id, pprint_run_id) in labelled_sources
        no_labels_exist = selfserve.no_labels_exist(
            s3, bucket, release_id, pprint_run_id)
        if selectable_only and (labels_built or no_labels_exist
                                or not _passes_preflight(s3, bucket, identity, manifest)):
            excluded += 1
            continue
        result.append({
            'release_id': release_id,
            'source_lock': identity.get('source_lock'),
            'pages': len(manifest.get('pages', [])),
            'status': manifest.get('status'),
            'labels_built': labels_built,
            'no_labels_exist': no_labels_exist,
        })
    return {'sources': result, 'excluded': excluded}


def assemble(s3, bucket, release_ids):
    if (not isinstance(release_ids, list) or len(release_ids) < 1
            or len(release_ids) != len(set(release_ids))):
        raise ValueError('Select distinct labelled releases')
    releases = [_label_release(s3, bucket, release_id) for release_id in sorted(release_ids)]
    model_identities = {
        json.dumps({'n87_model_identity': release['manifest'].get('n87_model_identity'),
                    'pprint_run_id': release['manifest'].get('pprint_run_id')},
                   sort_keys=True, separators=(',', ':'))
        for release in releases
    }
    if len(model_identities) != 1 or 'null' in model_identities:
        raise ValueError('N87 releases use different or missing frozen model identities')
    source_identity = json.loads(next(iter(model_identities)))
    model_identity = source_identity.get('n87_model_identity')
    pprint_run_id = source_identity.get('pprint_run_id')
    if (not isinstance(model_identity, dict)
            or not native.HEX.fullmatch(model_identity.get('checkpoint_sha256') or '')
            or not native.HEX.fullmatch(model_identity.get('v89_operator_sha256') or '')
            or not isinstance(model_identity.get('settings'), dict)):
        raise ValueError('N87 release is missing frozen model fingerprints')
    rows = []
    seen_observed = {}
    page_refs = {}
    for release in releases:
        manifest = release['manifest']
        for page, record in release['pages'].items():
            if record.get('registration_review_verified') is not True:
                raise ValueError(f'{release["release_id"]}/{page}: registration approval is not verified in source lock')
            digest = record.get('paired_file_sha256', {}).get('returned_aligned.png')
            if not isinstance(digest, str) or not native.HEX.fullmatch(digest):
                raise ValueError(f"{release['release_id']}/{page}: observed hash missing")
            if digest in seen_observed:
                raise ValueError(f'Duplicate observed page: {seen_observed[digest]} and {release["release_id"]}/{page}')
            seen_observed[digest] = f'{release["release_id"]}/{page}'
            page_refs[(release['release_id'], page)] = {
                'base': release['base'],
                'source_lock': manifest['source_lock'],
                'source_group': record['source_group'],
                'pprint_run_id': release['manifest'].get('pprint_run_id'),
                'observed_sha256': digest,
                'v89_operator_sha256': model_identity['v89_operator_sha256'],
                'archive': f'observable_channel_cache/{page}/observable_channels.npz',
                'archive_hash': release['files'].get(
                    f'observable_channel_cache/{page}/observable_channels.npz'),
                'shape': None,
            }
        rows.append(release['rows'].assign(dataset_id=release['release_id']))
    frame = pd.concat(rows, ignore_index=True)
    frame['source_group'] = frame.source_group.astype(str)
    if frame.source_group.nunique() < 3:
        raise ValueError('At least three paired-ingestion source groups are required')
    if frame.label.nunique() != 2:
        raise ValueError('Both PRINT and ANNOTATION labels are required')
    groups = frame.source_group
    n_groups = groups.nunique()
    splitter = LeaveOneGroupOut() if n_groups <= 10 else GroupKFold(n_splits=10)
    folds = np.full(len(frame), -1, dtype=np.int16)
    split_rows = []
    for fold, (train, test) in enumerate(splitter.split(frame, frame.label, groups), start=1):
        if set(groups.iloc[train]) & set(groups.iloc[test]):
            raise ValueError('Source-group split leakage')
        if set(frame.label.iloc[train]) != {0, 1}:
            raise ValueError(f'Fold {fold} training split lacks a class')
        folds[test] = fold
        split_rows.append({
            'fold': fold,
            'train_groups': int(groups.iloc[train].nunique()),
            'test_groups': int(groups.iloc[test].nunique()),
            'test_pages': int(frame.iloc[test].page.nunique()),
            'test_rows': len(test),
            'overlap_groups': 0,
        })
    if (folds < 1).any():
        raise ValueError('Incomplete grouped fold assignment')
    frame['fold'] = folds
    definition = {
        'schema': 'a5-n88-training-cohort-v1',
        'releases': [{'release_id': r['release_id'],
                      'manifest_sha256': r['files']['manifest.json'],
                      'training_rows_sha256': r['files']['training_rows.parquet']}
                     for r in releases],
        'n87_model_identity': model_identity,
        'pprint_run_id': pprint_run_id,
        'pages': len(page_refs), 'samples': len(frame),
        'source_groups': sorted(groups.unique().tolist()),
        'label_counts': {str(int(code)): int((frame.label == code).sum()) for code in (0, 1)},
        'folds': split_rows, 'development_only': True,
        'labels_are_provisional': True,
    }
    if pprint_run_id is not None:
        definition['pprint_run_id'] = pprint_run_id
    cohort_id = sha(json.dumps(definition, sort_keys=True, separators=(',', ':')).encode())
    return cohort_id, definition, frame, page_refs


def create_cohort(s3, bucket, release_ids):
    cohort_id, definition, _, _ = assemble(s3, bucket, release_ids)
    key = COHORTS_PREFIX + cohort_id + '/cohort.json'
    raw = json.dumps(definition, sort_keys=True, separators=(',', ':')).encode()
    try:
        stored = s3.get_object(Bucket=bucket, Key=key)['Body'].read(len(raw) + 1)
        if stored != raw:
            raise ValueError('Stored cohort does not match current releases')
    except Exception as exc:
        if getattr(exc, 'response', {}).get('Error', {}).get('Code') not in ('NoSuchKey', '404', 'NotFound'):
            raise
        s3.put_object(Bucket=bucket, Key=key, Body=raw, IfNoneMatch='*')
    return {'cohort_id': cohort_id, **definition}


def list_cohorts(s3, bucket):
    cohorts, token = [], None
    while True:
        args = {'Bucket': bucket, 'Prefix': COHORTS_PREFIX, 'MaxKeys': 1000}
        if token:
            args['ContinuationToken'] = token
        response = s3.list_objects_v2(**args)
        for obj in response.get('Contents', []):
            key = obj['Key']
            parts = key.removeprefix(COHORTS_PREFIX).split('/')
            if len(parts) != 2 or not native.HEX.fullmatch(parts[0]) or parts[1] != 'cohort.json':
                continue
            raw = _get(s3, bucket, key)
            if sha(raw) != parts[0]:
                continue
            try:
                cohort = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                continue
            if (not isinstance(cohort, dict)
                    or cohort.get('schema') != 'a5-n88-training-cohort-v1'
                    or not isinstance(cohort.get('pages'), int)
                    or not isinstance(cohort.get('source_groups'), list)):
                continue
            cohorts.append({'cohort_id': parts[0], 'pages': cohort['pages'],
                            'source_groups': cohort['source_groups'],
                            'pprint_run_id': cohort.get('pprint_run_id')})
        if not response.get('IsTruncated'):
            break
        token = response['NextContinuationToken']
    return {'cohorts': sorted(cohorts, key=lambda cohort: cohort['cohort_id'])}


def load_cohort(s3, bucket, cohort_id):
    if not native.HEX.fullmatch(cohort_id):
        raise ValueError('Invalid N88 cohort ID')
    saved = json.loads(_get(s3, bucket, COHORTS_PREFIX + cohort_id + '/cohort.json'))
    actual_id, definition, frame, page_refs = assemble(
        s3, bucket, [ref['release_id'] for ref in saved['releases']])
    if actual_id != cohort_id or saved != definition:
        raise ValueError('N88 cohort inputs changed')
    return saved, frame, page_refs


def _fold_indices(frame):
    n = frame.source_group.nunique()
    splitter = LeaveOneGroupOut() if n <= 10 else GroupKFold(n_splits=10)
    return list(splitter.split(frame, frame.label, frame.source_group))


class _PageCache:
    def __init__(self, s3, bucket, refs):
        self.s3, self.bucket, self.refs = s3, bucket, refs
        self.channels = builder.CHANNELS
        self.extra_channels = {}
        self.data = OrderedDict()
        self.views = {}
        self.fetches = 0
        self.fetch_seconds = 0.0

    def _materialise(self, ref):
        """Download and decompress a page once, then serve it from uncompressed local files."""
        digest = ref.get('archive_hash') or sha((ref['base'] + ref['archive']).encode())
        folder = PAGE_CACHE_DIR / digest
        if not (folder / '.complete').exists():
            started = time.perf_counter()
            archive = _get(self.s3, self.bucket, ref['base'] + ref['archive'], ref['archive_hash'])
            PAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(dir=PAGE_CACHE_DIR))
            with np.load(io.BytesIO(archive), allow_pickle=False) as saved:
                for name in builder.CHANNELS:
                    np.save(staging / f'{name}.npy', saved[name])
            (staging / '.complete').touch()
            try:
                os.replace(staging, folder)
            except OSError:
                shutil.rmtree(staging, ignore_errors=True)
            self.fetches += 1
            self.fetch_seconds += time.perf_counter() - started
        return folder

    def prepare(self, report=None, cancelled=lambda: False):
        started = time.perf_counter()
        for number, key in enumerate(self.refs, 1):
            if cancelled():
                raise RuntimeError('Cancelled')
            page_started = time.perf_counter()
            self._materialise(self.refs[key])
            if report:
                report(stage='caching_pages', pages_cached=number, pages_total=len(self.refs),
                       event=f'Cached page {number}/{len(self.refs)} ({key[1]}) in '
                             f'{time.perf_counter() - page_started:.1f}s')
        if report:
            report(event=f'All {len(self.refs)} pages cached locally in '
                         f'{time.perf_counter() - started:.1f}s')

    def get(self, dataset_id, page):
        key = (dataset_id, page)
        if key in self.data:
            self.data.move_to_end(key)
        else:
            folder = self._materialise(self.refs[key])
            self.data[key] = {name: np.load(folder / f'{name}.npy', mmap_mode='r')
                              for name in builder.CHANNELS}
            self.data[key].update({
                name: np.load(value, mmap_mode='r') if isinstance(value, Path) else value
                for name, value in self.extra_channels.get(key, {}).items()
            })
            if len(self.data) > MEMMAPPED_PAGES:
                evicted, _ = self.data.popitem(last=False)
                self.views.pop(evicted, None)
        return self.data[key]

    def patches(self, rows):
        out = np.empty((len(rows), len(self.channels), 33, 33), dtype=np.float32)
        for (dataset_id, page), indices in rows.groupby(['dataset_id', 'page'], sort=False).indices.items():
            arrays = self.get(dataset_id, page)
            ys = rows.iloc[indices].y.to_numpy(int)
            xs = rows.iloc[indices].x.to_numpy(int)
            h, w = arrays['observed'].shape
            interior_mask = (ys >= 16) & (ys < h - 16) & (xs >= 16) & (xs < w - 16)
            interior = np.flatnonzero(interior_mask)
            edges = np.flatnonzero(~interior_mask)
            if len(interior):
                key = (dataset_id, page)
                if key not in self.views:
                    self.views[key] = {name: np.lib.stride_tricks.sliding_window_view(arrays[name], (33, 33))
                                       for name in self.channels}
            if len(edges):
                yi = builder.reflected_indices(ys[edges], h)
                xi = builder.reflected_indices(xs[edges], w)
            for channel, name in enumerate(self.channels):
                groups = []
                if len(interior):
                    groups.append((interior, self.views[key][name][ys[interior] - 16, xs[interior] - 16]))
                if len(edges):
                    groups.append((edges, arrays[name][yi[:, :, None], xi[:, None, :]]))
                for positions, patches in groups:
                    values = np.asarray(patches, dtype=np.float32)
                    if name in ('observed', 'local_normalised'):
                        values /= np.float32(255)
                    elif name == 'mask_depth':
                        values = np.clip(values / np.float32(16), 0, 1)
                    out[indices[positions], channel] = values
        if not np.isfinite(out).all():
            raise ValueError('Non-finite N88 patch tensor')
        return out


def _prefetched(pages, frame, order):
    """Yield pinned inputs and labels while the next batch is built on a worker."""
    import torch
    starts = list(range(0, len(order), BATCH_SIZE))
    labels = frame.label.to_numpy(np.int64)

    def build(index):
        batch = order[starts[index]:starts[index] + BATCH_SIZE]
        inputs = torch.from_numpy(pages.patches(frame.iloc[batch])).pin_memory()
        targets = torch.from_numpy(labels[batch]).pin_memory()
        return inputs, targets

    with ThreadPoolExecutor(max_workers=1) as loader:
        pending = loader.submit(build, 0)
        for index, start in enumerate(starts):
            patches = pending.result()
            if index + 1 < len(starts):
                pending = loader.submit(build, index + 1)
            yield start, patches


def _train_model(frame, pages, train_idx, epochs, cancelled, report, tag, timing=None):
    import torch
    with gpu_lane(cancelled=cancelled):
        try:
            return _train_model_locked(frame, pages, train_idx, epochs, cancelled, report, tag, timing)
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()


def _train_model_locked(frame, pages, train_idx, epochs, cancelled, report, tag, timing=None):
    import torch
    from torch import nn
    from ..a5_n88_operator import Notebook88CNN

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda':
        raise RuntimeError('A CUDA GPU is required for N88 CNN training')
    torch.manual_seed(42)
    np.random.seed(42)
    model = Notebook88CNN(input_channels=len(pages.channels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    y = frame.label.to_numpy(np.int64)
    counts = np.bincount(y[train_idx], minlength=2)
    weights = torch.as_tensor(counts.sum() / np.maximum(counts, 1), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    rng = np.random.default_rng(42)
    batches = -(-len(train_idx) // BATCH_SIZE)
    run_started = time.perf_counter()
    last_report = 0.0
    for epoch in range(epochs):
        if cancelled():
            raise RuntimeError('Cancelled')
        model.train()
        order = rng.permutation(train_idx)
        losses = CudaLossAccumulator(torch)
        profile = CudaBatchProfile(torch.cuda) if timing else None
        report(stage='training', model=tag, epoch=epoch + 1, epochs=epochs,
               batch=0, batches=batches, epochs_done=epoch, loss_is_live=False,
               page_fetches=pages.fetches, page_fetch_seconds=round(pages.fetch_seconds, 1))
        epoch_started = time.perf_counter()
        wait_seconds = transfer_seconds = compute_seconds = loss_seconds = callback_seconds = 0.0
        forward_seconds = backward_seconds = optimizer_seconds = readback_seconds = 0.0
        finished = epoch_started
        for number, (start, (patches, targets)) in enumerate(_prefetched(pages, frame, order), 1):
            if cancelled():
                raise RuntimeError('Cancelled')
            batch = order[start:start + BATCH_SIZE]
            loaded = time.perf_counter()
            wait_seconds += loaded - finished
            if profile:
                profile.start(number)
            inputs = patches.to(device, non_blocking=True)
            labels = targets.to(device, non_blocking=True)
            if profile:
                profile.transfer_complete()
            computing = time.perf_counter()
            transfer_seconds += computing - loaded
            if profile:
                profile.mark(2)
            tick = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), labels)
            forward_seconds += time.perf_counter() - tick
            if profile:
                profile.mark(3)
            tick = time.perf_counter()
            loss.backward()
            backward_seconds += time.perf_counter() - tick
            if profile:
                profile.mark(4)
            tick = time.perf_counter()
            optimizer.step()
            optimizer_seconds += time.perf_counter() - tick
            if profile:
                profile.mark(5)
            done = time.perf_counter()
            compute_seconds += done - computing
            if profile:
                profile.finish()
            tick = time.perf_counter()
            losses.add(loss, len(batch))
            loss_seconds += time.perf_counter() - tick
            finished = time.perf_counter()
        tick = time.perf_counter()
        mean_loss = losses.mean()
        elapsed_loss = time.perf_counter() - tick
        loss_seconds += elapsed_loss
        readback_seconds += elapsed_loss
        if timing:
            wall = time.perf_counter() - epoch_started
            fields = {'model': tag, 'epoch': epoch + 1, 'device': 'cuda',
                      'wall_seconds': round(wall, 3), 'batch_wait_seconds': round(wait_seconds, 3),
                      'transfer_seconds': round(transfer_seconds, 3),
                      'cuda_compute_host_seconds': round(compute_seconds, 3),
                      'cuda_host_forward_seconds': round(forward_seconds, 3),
                      'cuda_host_backward_seconds': round(backward_seconds, 3),
                      'cuda_host_optimizer_seconds': round(optimizer_seconds, 3),
                      'cuda_loss_readback_seconds': round(readback_seconds, 3),
                      'loss_reporting_seconds': round(loss_seconds, 3),
                      'progress_callback_seconds': round(callback_seconds, 3), 'timings_overlap': True}
            fields['other_serial_seconds'] = round(wall - wait_seconds - transfer_seconds - compute_seconds
                                                   - loss_seconds - callback_seconds, 3)
            fields.update(profile.fields())
            timing(fields)
        report(stage='training', model=tag, epoch=epoch + 1, epochs=epochs,
               batch=batches, batches=batches, epochs_done=epoch + 1, loss=mean_loss, loss_is_live=False,
               page_fetches=pages.fetches, page_fetch_seconds=round(pages.fetch_seconds, 1),
               event=(f'{tag} epoch {epoch + 1}/{epochs} finished in '
                      f'{time.perf_counter() - epoch_started:.1f}s · loss {mean_loss:.4f} · '
                      f'data and transfer {wait_seconds + transfer_seconds:.1f}s · '
                      f'host compute {compute_seconds:.1f}s'))
    return model


def _predict(model, frame, pages, indexes, cancelled, report=None, tag=''):
    import torch
    with gpu_lane(cancelled=cancelled):
        try:
            return _predict_locked(model, frame, pages, indexes, cancelled, report, tag)
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()


def _predict_locked(model, frame, pages, indexes, cancelled, report=None, tag=''):
    import torch
    model.eval()
    scores = np.empty(len(indexes), dtype=np.float64)
    batches = -(-len(indexes) // BATCH_SIZE)
    started = last_report = time.perf_counter()
    with torch.no_grad():
        for number, start in enumerate(range(0, len(indexes), BATCH_SIZE), 1):
            if cancelled():
                raise RuntimeError('Cancelled')
            positions = indexes[start:start + BATCH_SIZE]
            x = torch.from_numpy(pages.patches(frame.iloc[positions])).to(next(model.parameters()).device)
            scores[start:start + len(positions)] = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
            now = time.perf_counter()
            if report and now - last_report >= LIVE_INTERVAL and number < batches:
                last_report = now
                report(stage='scoring', model=tag, batch=number, batches=batches,
                       samples_per_second=round((start + len(positions)) / max(now - started, 1e-9)))
    return scores


def _model_bytes(model, cancelled):
    import torch
    buf = io.BytesIO()
    with gpu_lane(cancelled=cancelled):
        try:
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, buf)
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
    return buf.getvalue()


def _saved_fold(s3, bucket, prefix, fold, size):
    """Return (model_sha, oof_scores) for a fully saved fold, else None."""
    try:
        marker = json.loads(_get(s3, bucket, f'{prefix}folds/fold_{fold}.json'))
        _get(s3, bucket, f'{prefix}models/fold_{fold}.pt', marker['model_sha256'])
        raw = _get(s3, bucket, f'{prefix}folds/fold_{fold}_oof.npy', marker['oof_sha256'])
        scores = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception:
        return None
    if scores.shape != (size,) or not np.isfinite(scores).all():
        return None
    return marker['model_sha256'], scores


def _save_fold_scores(s3, bucket, prefix, fold, model_sha, scores):
    buf = io.BytesIO()
    np.save(buf, scores, allow_pickle=False)
    data = buf.getvalue()
    s3.put_object(Bucket=bucket, Key=f'{prefix}folds/fold_{fold}_oof.npy', Body=data)
    # Written last: a fold counts as saved for resume only once this marker exists.
    s3.put_object(Bucket=bucket, Key=f'{prefix}folds/fold_{fold}.json',
                  Body=json.dumps({'fold': fold, 'model_sha256': model_sha,
                                   'oof_sha256': sha(data)}).encode())


def _rescore_saved_model(s3, bucket, prefix, fold, frame, pages, test_idx, cancelled, report):
    """Recover scores for a fold whose model was saved before scores were persisted."""
    import torch
    from ..a5_n88_operator import Notebook88CNN
    try:
        raw = _get(s3, bucket, f'{prefix}models/fold_{fold}.pt')
    except Exception:
        return None
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with gpu_lane(cancelled=cancelled):
        try:
            model = Notebook88CNN(input_channels=len(pages.channels)).to(device)
            model.load_state_dict(torch.load(io.BytesIO(raw), map_location=device))
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
    scores = _predict(model, frame, pages, test_idx, cancelled, report, f'fold_{fold}')
    del model
    torch.cuda.empty_cache()
    return sha(raw), scores


def _job(s3, bucket, run_id, initial):
    key = RUNS_PREFIX + run_id + '/status.json'
    s3.put_object(Bucket=bucket, Key=key,
                  Body=json.dumps(initial, sort_keys=True, default=str).encode())


def _completed(s3, bucket, run_id):
    base = RUNS_PREFIX + run_id + '/'
    try:
        commit = json.loads(_get(s3, bucket, base + 'COMMIT.json'))
    except Exception as exc:
        cause = exc.__cause__ or exc
        if getattr(cause, 'response', {}).get('Error', {}).get('Code') in ('NoSuchKey', '404', 'NotFound'):
            return None
        raise
    if commit.get('schema') != 'a5-n88-training-run-v1' or commit.get('run_id') != run_id:
        raise ValueError('N88 run commit identity mismatch')
    files = commit.get('files')
    if not isinstance(files, dict) or 'result.json' not in files:
        raise ValueError('N88 run commit inventory incomplete')
    result_raw = _get(s3, bucket, base + 'result.json', files['result.json'])
    for name, digest in files.items():
        if name == 'result.json':
            continue
        _get(s3, bucket, base + name, digest)
    return json.loads(result_raw)


def start(s3, bucket, cohort_id, premove_run_id=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('N88 training requires a CUDA GPU; switch the Space to T4 first')
    if premove_run_id is not None and not native.HEX.fullmatch(premove_run_id):
        raise ValueError('Invalid p_remove run ID')
    if premove_run_id:
        cohort, _, _ = load_cohort(s3, bucket, cohort_id)
        from app.premove_training import premove_training_service
        premove_result = premove_training_service.saved(s3, bucket, premove_run_id)
        if (not isinstance(premove_result, dict)
                or premove_result.get('whole_model_status') != 'TRAINED'
                or premove_result.get('pprint_run_id') != cohort.get('pprint_run_id')):
            raise ValueError('p_remove and N88 must use the same p_print run')
    suffix = f'|premove={premove_run_id}' if premove_run_id else ''
    run_id = sha(f'{cohort_id}|{MODEL_ID}|epochs={EPOCHS}{suffix}'.encode())
    saved = _completed(s3, bucket, run_id)
    if saved is not None:
        return {'run_id': run_id, 'state': 'completed', 'result': saved}
    with _guard:
        if any(job.get('state') == 'running' for job in _jobs.values()):
            raise RuntimeError('An N88 training job is already running')
        stop = _stops[run_id] = threading.Event()
        _jobs[run_id] = {'run_id': run_id, 'state': 'running', 'stage': 'queued',
                         'started': time.time(), 'role': 'DEVELOPMENT_ONLY'}

    def status_error(exc):
        with _guard:
            if exc is None:
                _jobs[run_id].pop('status_upload_error', None)
            else:
                _jobs[run_id]['status_upload_error'] = f'{type(exc).__name__}: {exc}'

    uploader = StatusUploader(lambda state: _job(s3, bucket, run_id, state), status_error,
                              f'Failed to upload N88 training status for {run_id}')

    def report(**fields):
        now = time.time()
        event = fields.pop('event', None)
        with _guard:
            job = _jobs[run_id]
            stage = fields.get('stage')
            if stage and stage != job.get('stage'):
                previous = job.get('stage')
                if previous:
                    seconds = job.setdefault('stage_seconds', {})
                    seconds[previous] = round(
                        seconds.get(previous, 0) + now - job.get('stage_started', job['started']), 1)
                job['stage_started'] = now
            if event:
                lines = job.setdefault('log', [])
                lines.append({'elapsed': round(now - job['started'], 1), 'message': event})
                del lines[:-LOG_LINES]
            job.update(fields)
            state = dict(job)
        uploader.submit(state)

    def work():
        try:
            if premove_run_id:
                result = train(s3, bucket, cohort_id, run_id, stop.is_set, report, premove_run_id)
            else:
                result = train(s3, bucket, cohort_id, run_id, stop.is_set, report)
            state = {'run_id': run_id, 'state': 'completed', 'stage': 'completed',
                     'result': result}
        except Exception as exc:
            state = {'run_id': run_id, 'state': 'cancelled' if stop.is_set() else 'failed',
                     'stage': 'cancelled' if stop.is_set() else 'failed',
                     'error': f'{type(exc).__name__}: {exc}'}
        with _guard:
            status_record = {**_jobs[run_id], **state, 'finished': time.time()}
        uploader.close(status_record)
        with _guard:
            _jobs[run_id].update(state, finished=status_record['finished'])

    threading.Thread(target=work, daemon=True).start()
    return dict(_jobs[run_id])


def train(s3, bucket, cohort_id, run_id, cancelled, report, premove_run_id=None):
    from sklearn.metrics import roc_auc_score
    from app import training_timing
    attempt_id = uuid.uuid4().hex

    def timing(fields):
        model = fields['model']
        event = training_timing.write(
            s3, bucket, RUNS_PREFIX + run_id + '/timings/',
            {'run_id': run_id, 'attempt_id': attempt_id, 'arm': 'n88',
             'training_phase': 'whole_model' if model == 'whole' else 'oof',
             'fold': None if model == 'whole' else int(model.removeprefix('fold_')), **fields})
        report(training_timing_last_epoch=event)
    report(stage='loading_cohort', progress=0, event='Loading and verifying the cohort from S3')
    loading = time.perf_counter()
    cohort, frame, refs = load_cohort(s3, bucket, cohort_id)
    pages = _PageCache(s3, bucket, refs)
    report(stage='caching_pages', pages_total=len(refs), pages_cached=0, progress=1,
           event=f'Downloading and decompressing {len(refs)} page archives once into the local cache')
    pages.prepare(report, cancelled)
    if premove_run_id:
        from .n88_premove_inputs import load_scores
        report(stage='loading_premove', event='Verifying p_remove source-group scores and page identities')
        pages.premove_cache = tempfile.TemporaryDirectory(prefix='n88_premove_', dir=PAGE_CACHE_DIR)
        pages.extra_channels, _ = load_scores(
            s3, bucket, premove_run_id, refs, pages, pages.premove_cache.name)
        pages.data.clear()
        pages.views.clear()
        pages.channels = (*builder.CHANNELS, 'p_remove_value', 'p_remove_available')
    y = frame.label.to_numpy(np.int64)
    folds = _fold_indices(frame)
    raw_oof = np.full(len(frame), np.nan, dtype=np.float64)
    artifact_prefix = RUNS_PREFIX + run_id + '/'
    inventory_models, inventory_calibrators = [], []
    report(samples=len(frame), folds=len(folds), event=(
        f'Cohort ready in {time.perf_counter() - loading:.1f}s: {len(frame):,} samples, '
        f'{cohort["pages"]} pages, {len(folds)} held-out folds'))
    for fold, (train_idx, test_idx) in enumerate(folds, 1):
        fold_started = time.perf_counter()
        resumed = _saved_fold(s3, bucket, artifact_prefix, fold, len(test_idx))
        if not resumed:
            resumed = _rescore_saved_model(s3, bucket, artifact_prefix, fold, frame, pages,
                                           test_idx, cancelled, report)
            if resumed:
                _save_fold_scores(s3, bucket, artifact_prefix, fold, *resumed)
        if resumed:
            raw_oof[test_idx] = resumed[1]
            inventory_models.append({'fold': fold, 'path': f'models/fold_{fold}.pt',
                                     'sha256': resumed[0]})
            report(stage='fold_complete', fold=fold, folds=len(folds),
                   progress=int(80 * fold / len(folds)),
                   event=f'Fold {fold}/{len(folds)}: resumed from saved model and scores')
            continue
        report(stage='training', fold=fold, folds=len(folds), epoch=0, batch=0,
               loss=None, loss_is_live=False,
               progress=int(80 * (fold - 1) / len(folds)),
               event=f'Fold {fold}/{len(folds)}: training on {len(train_idx):,} samples, '
                     f'holding out {len(test_idx):,}')
        def fold_report(**fields):
            done = float(fields.get('epochs_done', EPOCHS))
            progress = int(80 * ((fold - 1) + done / EPOCHS) / len(folds))
            report(fold=fold, folds=len(folds), progress=progress, **fields)

        model = _train_model(frame, pages, train_idx, EPOCHS, cancelled,
                             fold_report, f'fold_{fold}', timing)
        trained = time.perf_counter()
        report(stage='scoring', fold=fold, batch=0,
               event=f'Fold {fold}/{len(folds)}: scoring {len(test_idx):,} held-out samples')
        raw_oof[test_idx] = _predict(model, frame, pages, test_idx, cancelled, fold_report,
                                     f'fold_{fold}')
        scored = time.perf_counter()
        report(stage='saving_fold', event=(
            f'Fold {fold}/{len(folds)}: trained in {trained - fold_started:.1f}s, '
            f'scored in {scored - trained:.1f}s'))
        model_name = f'fold_{fold}.pt'
        model_data = _model_bytes(model, cancelled)
        key = artifact_prefix + 'models/' + model_name
        s3.put_object(Bucket=bucket, Key=key, Body=model_data)
        _save_fold_scores(s3, bucket, artifact_prefix, fold, sha(model_data), raw_oof[test_idx])
        inventory_models.append({'fold': fold, 'path': 'models/' + model_name,
                                 'sha256': sha(model_data)})
        del model
        import torch
        torch.cuda.empty_cache()
        report(stage='fold_complete', fold=fold, folds=len(folds),
               progress=int(80 * fold / len(folds)),
               event=f'Fold {fold}/{len(folds)} complete in {time.perf_counter() - fold_started:.1f}s')
    if not np.isfinite(raw_oof).all():
        raise RuntimeError('OOF scoring incomplete')
    report(stage='calibrating', progress=80, event='Fitting per-fold isotonic calibrators')
    calibrating = time.perf_counter()
    calibrated_oof = np.empty_like(raw_oof)
    for fold, (train_idx, test_idx) in enumerate(folds, 1):
        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(raw_oof[train_idx], y[train_idx])
        calibrated_oof[test_idx] = calibrator.predict(raw_oof[test_idx])
        data = io.BytesIO()
        import joblib
        joblib.dump(calibrator, data)
        name = f'fold_{fold}.joblib'
        raw = data.getvalue()
        s3.put_object(Bucket=bucket, Key=artifact_prefix + 'calibrators/' + name, Body=raw)
        inventory_calibrators.append({'fold': fold, 'path': 'calibrators/' + name,
                                      'sha256': sha(raw)})
    report(stage='training', progress=85, fold=0, epoch=0, batch=0, loss=None, loss_is_live=False, event=(
        f'Calibrators saved in {time.perf_counter() - calibrating:.1f}s; '
        f'training the whole-development model on {len(frame):,} samples'))
    whole_started = time.perf_counter()
    def whole_report(**fields):
        done = float(fields.get('epochs_done', 0))
        report(progress=int(85 + 14 * done / EPOCHS), **fields)

    whole = _train_model(frame, pages, np.arange(len(frame)), EPOCHS, cancelled,
                         whole_report, 'whole', timing)
    report(stage='saving_results', event=(
        f'Whole-development model trained in {time.perf_counter() - whole_started:.1f}s; '
        'saving artefacts'))
    whole_calibrator = IsotonicRegression(out_of_bounds='clip').fit(raw_oof, y)
    whole_data = _model_bytes(whole, cancelled)
    s3.put_object(Bucket=bucket, Key=artifact_prefix + 'models/whole.pt', Body=whole_data)
    import joblib
    buf = io.BytesIO()
    joblib.dump(whole_calibrator, buf)
    whole_calibration_data = buf.getvalue()
    s3.put_object(Bucket=bucket, Key=artifact_prefix + 'calibrators/whole.joblib',
                  Body=whole_calibration_data)
    schema = {
        'schema': 'a5-n88-training-bundle-v1',
        'channels': list(pages.channels), 'patch': 33,
        'normalisation': {'observed': 'divide_255', 'local_normalised': 'divide_255',
                          'mask_depth': 'clip(distanceTransform(reviewed_seed)/16,0,1)'},
        'label_mapping': {'PRINT': 0, 'ANNOTATION': 1},
        'model_architecture': 'a5_n88_operator.Notebook88CNN',
        'pprint_run_id': cohort.get('pprint_run_id'),
        'premove_run_id': premove_run_id,
    }
    model_inventory = ['fold,path,sha256'] + [
        f"{row['fold']},{row['path']},{row['sha256']}" for row in inventory_models]
    calibrator_inventory = ['fold,path,sha256'] + [
        f"{row['fold']},{row['path']},{row['sha256']}" for row in inventory_calibrators]
    outputs = {
        'channel_schema.json': json.dumps(schema, indent=2).encode(),
        'model_inventory.csv': ('\n'.join(model_inventory) + '\n').encode(),
        'calibrator_inventory.csv': ('\n'.join(calibrator_inventory) + '\n').encode(),
    }
    for name, data in outputs.items():
        s3.put_object(Bucket=bucket, Key=artifact_prefix + name, Body=data)
    target = (frame.label.to_numpy() == 1).astype(np.int8)
    thresholds = {}
    for threshold in (0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
        selected = calibrated_oof >= threshold
        thresholds[str(threshold)] = {
            'selected': int(selected.sum()),
            'false_remove_print_pixels': int((selected & (target == 0)).sum()),
            'missed_annotation_pixels': int((~selected & (target == 1)).sum()),
        }
    result = {
        'schema': 'a5-n88-training-run-v1', 'run_id': run_id,
        'cohort_id': cohort_id, 'model': MODEL_ID, 'role': 'DEVELOPMENT_ONLY',
        'pprint_run_id': cohort.get('pprint_run_id'),
        'training_ready_for_promotion': False, 'labels_are_provisional': True,
        'pages': cohort['pages'], 'source_groups': len(cohort['source_groups']),
        'folds': len(folds), 'samples': len(frame),
        'label_counts': cohort['label_counts'],
        'oof_annotation_auc': float(roc_auc_score(target, raw_oof)),
        'calibrated_oof_annotation_brier': float(np.mean((calibrated_oof - target) ** 2)),
        'threshold_sensitivity': thresholds,
        'threshold_population': 'source-group OOF predictions on the sampled development rows',
        'epochs': EPOCHS, 'batch_size': BATCH_SIZE,
        'whole_model_sha256': sha(whole_data),
        'whole_calibrator_sha256': sha(whole_calibration_data),
        'whole_model_role': 'in-sample development visualization only',
        'fold_models': inventory_models, 'fold_calibrators': inventory_calibrators,
    }
    if premove_run_id:
        result['premove_run_id'] = premove_run_id
        result['fold_evidence'] = (
            'EXPLORATORY: p_remove was not nested within the N88 folds; '
            'independent final review is required.'
        )
    result_data = json.dumps(result, sort_keys=True, indent=2).encode()
    s3.put_object(Bucket=bucket, Key=artifact_prefix + 'result.json', Body=result_data)
    commit_files = {
        'result.json': sha(result_data),
        **{f'models/{r["path"].split("/")[-1]}': r['sha256'] for r in inventory_models},
        **{f'calibrators/{r["path"].split("/")[-1]}': r['sha256'] for r in inventory_calibrators},
        'models/whole.pt': sha(whole_data),
        'calibrators/whole.joblib': sha(whole_calibration_data),
        **{name: sha(data) for name, data in outputs.items()},
    }
    commit = {'schema': 'a5-n88-training-run-v1', 'run_id': run_id,
              'files': commit_files, 'role': 'DEVELOPMENT_ONLY'}
    s3.put_object(Bucket=bucket, Key=artifact_prefix + 'COMMIT.json',
                  Body=json.dumps(commit, sort_keys=True, indent=2).encode())
    report(stage='completed', progress=100, event='Training run committed')
    return result


def status(s3, bucket, run_id):
    if not native.HEX.fullmatch(run_id):
        raise ValueError('Invalid N88 run ID')
    with _guard:
        current = dict(_jobs.get(run_id, {}))
    if current:
        if current.get('state') == 'running':
            now = time.time()
            current['elapsed'] = round(now - current['started'], 1)
            current['stage_elapsed'] = round(now - current.get('stage_started', current['started']), 1)
        return current
    try:
        return json.loads(_get(s3, bucket, RUNS_PREFIX + run_id + '/status.json'))
    except Exception as exc:
        if getattr(exc, 'response', {}).get('Error', {}).get('Code') not in ('NoSuchKey', '404', 'NotFound'):
            raise
    raise ValueError('N88 run not found')


def cancel(run_id):
    with _guard:
        job = _jobs.get(run_id)
        if not job or job.get('state') != 'running':
            raise ValueError('No active N88 training run')
        _stops[run_id].set()
    return {'run_id': run_id, 'state': 'cancelling'}
