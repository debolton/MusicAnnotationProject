from __future__ import annotations

import base64
import hashlib
import io
import json
import threading
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Optional

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image

from .config import settings

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
MASK_HINTS = ('mask', 'masks', 'corrected')
ALLOWED_LIMITS = {50, 100, 250, 500}
MAX_BATCH_ITEMS = 500
MAX_CORRECTED_MASKS = 100


def _normalise_limit(value: Any) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 50
    if limit not in ALLOWED_LIMITS:
        raise ValueError('limit must be 50, 100, 250 or 500')
    return limit


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def item_id(path: str) -> str:
    return hashlib.sha256(path.encode('utf-8')).hexdigest()[:24]


class AtomicBatchConflict(RuntimeError):
    pass


class AtomicBatchValidation(RuntimeError):
    pass


class HFTrainingStore:
    _inventory_lock = threading.Lock()
    _inventory_revision: Optional[str] = None
    _inventory: Optional[dict[str, Any]] = None

    def __init__(self) -> None:
        if not settings.repo_id:
            raise RuntimeError('YOLO_DATASET_REPO is not configured.')
        if not settings.hf_token:
            raise RuntimeError('HF_TOKEN is not configured.')
        self.api = HfApi(token=settings.hf_token)

    @property
    def records_path(self) -> str:
        return f'{settings.records_prefix}/records.json'

    def revision(self) -> Optional[str]:
        info = self.api.repo_info(
            settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
        )
        return getattr(info, 'sha', None)

    def _download_bytes(self, path: str, revision: Optional[str] = None) -> bytes:
        local = hf_hub_download(
            repo_id=settings.repo_id,
            filename=path,
            repo_type=settings.repo_type,
            revision=revision or settings.working_revision,
            token=settings.hf_token,
        )
        return Path(local).read_bytes()

    def file_bytes(self, path: str) -> bytes:
        return self._download_bytes(path)

    def records(self) -> dict[str, Any]:
        try:
            value = json.loads(self._download_bytes(self.records_path).decode('utf-8'))
            if not isinstance(value, dict) or not isinstance(value.get('items', {}), dict):
                raise ValueError('Invalid records.json structure')
            value.setdefault('version', 1)
            value.setdefault('updated_utc', None)
            value.setdefault('items', {})
            return value
        except Exception:
            return {'version': 1, 'updated_utc': None, 'items': {}}

    @staticmethod
    def _is_training_image(path: str) -> bool:
        lower = path.lower()
        return (
            Path(path).suffix.lower() in IMAGE_EXTS
            and '/images/' in f'/{lower}'
            and not any(hint in lower for hint in MASK_HINTS)
        )

    @staticmethod
    def _candidate_label_path(image_path: str) -> str:
        p = PurePosixPath(image_path)
        parts = list(p.parts)
        try:
            parts[parts.index('images')] = 'labels'
        except ValueError:
            return ''
        return str(PurePosixPath(*parts).with_suffix('.txt'))

    @staticmethod
    def _candidate_mask_paths(image_path: str) -> list[str]:
        p = PurePosixPath(image_path)
        stem = p.stem
        candidates = []
        for source, target in (('images', 'masks'), ('images', 'corrected_masks')):
            parts = list(p.parts)
            if source in parts:
                parts[parts.index(source)] = target
                base = PurePosixPath(*parts)
                candidates.extend([
                    str(base.with_suffix('.png')),
                    str(base.with_name(stem + '_mask.png')),
                ])
        return candidates

    def _build_inventory(self, revision: str) -> dict[str, Any]:
        paths = []
        for entry in self.api.list_repo_tree(
            repo_id=settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
            recursive=True,
            expand=False,
        ):
            path = getattr(entry, 'path', '')
            if path:
                paths.append(path)
        path_set = set(paths)
        images = sorted(path for path in paths if self._is_training_image(path))
        pairs = {}
        for image_path in images:
            label_path = self._candidate_label_path(image_path)
            mask_path = next((p for p in self._candidate_mask_paths(image_path) if p in path_set), None)
            pairs[image_path] = {
                'label_path': label_path if label_path in path_set else None,
                'mask_path': mask_path,
            }
        return {'revision': revision, 'images': images, 'pairs': pairs}

    def inventory(self, force: bool = False) -> dict[str, Any]:
        revision = self.revision()
        if not revision:
            raise RuntimeError('Unable to resolve repository revision.')
        with self._inventory_lock:
            if force or self._inventory_revision != revision or self._inventory is None:
                self.__class__._inventory = self._build_inventory(revision)
                self.__class__._inventory_revision = revision
            return self._inventory

    def index(self, limit: int = 50, status_filter: str = 'all', query: str = '') -> dict[str, Any]:
        limit = _normalise_limit(limit)
        if status_filter not in {'all', 'approved', 'needs_review', 'quarantined', 'protected'}:
            raise ValueError(f'invalid status filter: {status_filter}')
        query = (query or '').strip().lower()
        inventory = self.inventory()
        records_doc = self.records()
        records = records_doc.get('items', {})

        totals = {'all': len(inventory['images']), 'needs_review': 0, 'approved': 0, 'quarantined': 0, 'protected': 0}
        output = []
        for image_path in inventory['images']:
            iid = item_id(image_path)
            record = records.get(iid, {})
            role = record.get('role', 'train')
            protected = role in {'regression', 'independent'}
            status = record.get('status', 'protected' if protected else 'needs_review')
            if status in totals:
                totals[status] += 1

            searchable = ' '.join([
                image_path,
                str(record.get('source_group', '')),
                str(record.get('reason', '')),
                role,
                status,
            ]).lower()
            if status_filter != 'all' and status != status_filter:
                continue
            if query and query not in searchable:
                continue
            if len(output) >= limit:
                continue

            inferred = inventory['pairs'].get(image_path, {})
            output.append({
                'id': iid,
                'image_path': image_path,
                'mask_path': record.get('mask_path') or inferred.get('mask_path'),
                'label_path': record.get('label_path') or inferred.get('label_path'),
                'has_overlay': bool(record.get('mask_path') or inferred.get('mask_path') or inferred.get('label_path')),
                'status': status,
                'role': role,
                'source_group': record.get('source_group', 'unclassified'),
                'issue': record.get('reason', 'Unreviewed'),
                'updated_utc': record.get('updated_utc'),
                'protected': protected,
            })

        return {
            'revision': inventory['revision'],
            'items': output,
            'limit': limit,
            'returned': len(output),
            'totals': totals,
            'total_items': totals['all'],
            'server_limited': True,
            'inventory_cached': True,
        }

    @staticmethod
    def _records_bytes(records: dict[str, Any]) -> bytes:
        records['updated_utc'] = utcnow()
        return json.dumps(records, indent=2, sort_keys=True).encode('utf-8')

    def _validate_expected_revision(self, expected_revision: Optional[str]) -> str:
        current = self.revision()
        if not current:
            raise AtomicBatchConflict('Unable to resolve the current repository revision.')
        if expected_revision and current != expected_revision:
            raise AtomicBatchConflict('Repository changed since this review batch was loaded. Refresh and restage before saving.')
        return current

    @staticmethod
    def _validate_mask_png(data_url_or_base64: str) -> bytes:
        try:
            raw = base64.b64decode(data_url_or_base64.split(',', 1)[-1], validate=True)
            with Image.open(io.BytesIO(raw)) as image:
                image.verify()
                fmt = image.format
            if fmt != 'PNG':
                raise AtomicBatchValidation('Corrected masks must be PNG files.')
            return raw
        except AtomicBatchValidation:
            raise
        except Exception as error:
            raise AtomicBatchValidation(f'Invalid corrected mask: {error}') from error

    @staticmethod
    def _validate_mask_path(path: str) -> str:
        clean = str(path).strip().lstrip('/')
        if not clean or clean.endswith('/') or '..' in Path(clean).parts:
            raise AtomicBatchValidation(f'Invalid mask path: {path!r}')
        if Path(clean).suffix.lower() != '.png':
            raise AtomicBatchValidation('Corrected mask repository paths must end in .png')
        return clean

    def save_review_batch_atomic(self, *, approve_ids: list[str], quarantine_ids: list[str], corrected_masks: list[dict[str, Any]], expected_revision: Optional[str], note: str, request_id: str) -> dict[str, Any]:
        parent_commit = self._validate_expected_revision(expected_revision)
        approve, quarantine = set(approve_ids), set(quarantine_ids)
        corrected_ids = {str(x.get('item_id', '')) for x in corrected_masks}
        unique_ids = approve | quarantine | corrected_ids
        if '' in corrected_ids:
            raise AtomicBatchValidation('Every corrected mask requires an item_id.')
        if approve & quarantine:
            raise AtomicBatchValidation('An item cannot be both approved and quarantined.')
        if corrected_ids & quarantine:
            raise AtomicBatchValidation('A corrected mask cannot be quarantined in the same Save.')
        if not unique_ids:
            raise AtomicBatchValidation('No staged decisions or corrected masks supplied.')
        if len(unique_ids) > MAX_BATCH_ITEMS or len(corrected_masks) > MAX_CORRECTED_MASKS:
            raise AtomicBatchValidation('Batch exceeds configured limits.')
        if not request_id or len(request_id) < 8:
            raise AtomicBatchValidation('A stable request_id is required.')

        records = self.records()
        items = records.setdefault('items', {})
        by_id = {item_id(p): p for p in self.inventory()['images']}
        now = utcnow()
        operations: list[CommitOperationAdd] = []
        mask_results = []

        for iid in unique_ids:
            role = items.get(iid, {}).get('role', 'train')
            if role in {'regression', 'independent'}:
                raise AtomicBatchValidation(f'{iid} is protected {role} evidence.')

        for iid in sorted(approve):
            items.setdefault(iid, {}).update(image_path=by_id.get(iid), status='approved', reason='Quick approve batch', note=note, updated_utc=now, last_request_id=request_id)
        for iid in sorted(quarantine):
            items.setdefault(iid, {}).update(image_path=by_id.get(iid), status='quarantined', reason='Rejected during quick review', note=note, updated_utc=now, last_request_id=request_id)

        seen_paths = set()
        for correction in corrected_masks:
            iid = str(correction['item_id'])
            raw = self._validate_mask_png(str(correction['mask_png_base64']))
            current = items.setdefault(iid, {})
            proposed = correction.get('mask_path') or current.get('mask_path') or f'{settings.records_prefix}/corrected_masks/{iid}.png'
            mask_path = self._validate_mask_path(str(proposed))
            if mask_path in seen_paths:
                raise AtomicBatchValidation(f'Two corrections target {mask_path}')
            seen_paths.add(mask_path)
            operations.append(CommitOperationAdd(path_in_repo=mask_path, path_or_fileobj=raw))
            digest = sha256_bytes(raw)
            current.update(image_path=by_id.get(iid), mask_path=mask_path, status='approved', reason=correction.get('reason') or 'Mask corrected', note=correction.get('note') or note, mask_sha256=digest, updated_utc=now, last_request_id=request_id)
            mask_results.append({'item_id': iid, 'mask_path': mask_path, 'sha256': digest})

        operations.append(CommitOperationAdd(path_in_repo=self.records_path, path_or_fileobj=self._records_bytes(records)))
        commit = self.api.create_commit(
            repo_id=settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
            operations=operations,
            commit_message=f'training-library: save {len(approve)} approved, {len(quarantine)} quarantined, {len(corrected_masks)} corrected masks [{request_id}]',
            commit_description=json.dumps({'request_id': request_id, 'expected_parent': parent_commit}, sort_keys=True),
            parent_commit=parent_commit,
        )
        self.__class__._inventory_revision = None
        return {'ok': True, 'commit_oid': commit.oid, 'commit_url': getattr(commit, 'commit_url', None), 'request_id': request_id, 'approved': len(approve), 'quarantined': len(quarantine), 'corrected_masks': len(corrected_masks), 'mask_results': mask_results, 'operations': len(operations), 'one_commit': True}

    def duplicate_scan(self, limit: int = 250) -> dict[str, Any]:
        limit = _normalise_limit(limit)
        indexed = self.index(limit=limit)['items']
        groups, failures = {}, []
        for item in indexed:
            try:
                digest = sha256_bytes(self._download_bytes(item['image_path']))
                groups.setdefault(digest, []).append(item)
            except Exception as error:
                failures.append({'image_path': item['image_path'], 'error': str(error)})
        return {'exact_groups': [{'sha256': k, 'items': v} for k, v in groups.items() if len(v) > 1], 'near_groups': [], 'scanned': len(indexed), 'failures': failures}
