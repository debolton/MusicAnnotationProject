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


def _text(value: Any) -> str:
    return str(value or '').strip()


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
        path = PurePosixPath(image_path)
        parts = list(path.parts)
        try:
            parts[parts.index('images')] = 'labels'
        except ValueError:
            return ''
        return str(PurePosixPath(*parts).with_suffix('.txt'))

    @staticmethod
    def _candidate_mask_paths(image_path: str) -> list[str]:
        path = PurePosixPath(image_path)
        stem = path.stem
        candidates = []
        for source, target in (('images', 'masks'), ('images', 'corrected_masks')):
            parts = list(path.parts)
            if source in parts:
                parts[parts.index(source)] = target
                base = PurePosixPath(*parts)
                candidates.extend([
                    str(base.with_suffix('.png')),
                    str(base.with_name(stem + '_mask.png')),
                ])
        return candidates

    @staticmethod
    def _manifest_image_path(row: dict[str, Any]) -> str:
        direct = _text(row.get('image_path'))
        if direct:
            return direct
        paths = row.get('paths')
        if isinstance(paths, dict):
            return _text(paths.get('image'))
        return ''

    @staticmethod
    def _manifest_path_value(row: dict[str, Any], direct_key: str, nested_key: str) -> Optional[str]:
        direct = _text(row.get(direct_key))
        if direct:
            return direct
        paths = row.get('paths')
        if isinstance(paths, dict):
            nested = _text(paths.get(nested_key))
            return nested or None
        return None

    def _manifest_provenance(self, manifest_paths: list[str], revision: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
        by_image: dict[str, dict[str, Any]] = {}
        failures: list[dict[str, str]] = []

        for manifest_path in sorted(manifest_paths):
            try:
                manifest = json.loads(self._download_bytes(manifest_path, revision).decode('utf-8'))
                if not isinstance(manifest, dict):
                    raise ValueError('manifest root is not an object')
                manifest_group = _text(manifest.get('source_group'))
                manifest_origin = _text(manifest.get('source_group_origin'))
                sample_id = _text(manifest.get('sample_id'))
                source = manifest.get('source') if isinstance(manifest.get('source'), dict) else {}
                source_group = manifest_group or _text(source.get('source_group')) or sample_id
                source_origin = (
                    manifest_origin
                    or _text(source.get('source_group_origin'))
                    or ('manifest.sample_id' if sample_id else '')
                )
                if not source_group:
                    raise ValueError('manifest has no recoverable source_group')
                rows = manifest.get('items')
                if not isinstance(rows, list):
                    raise ValueError('manifest items is not a list')

                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    image_path = self._manifest_image_path(row)
                    if not image_path:
                        continue
                    group = _text(row.get('source_group')) or source_group
                    origin = _text(row.get('source_group_origin')) or source_origin
                    candidate = {
                        'sample_id': _text(row.get('sample_id')) or sample_id,
                        'source_group': group,
                        'source_group_origin': origin or 'ingestion_manifest',
                        'manifest_path': manifest_path,
                        'mask_path': self._manifest_path_value(row, 'mask_path', 'mask'),
                        'label_path': self._manifest_path_value(row, 'label_path', 'label'),
                    }
                    existing = by_image.get(image_path)
                    if existing and existing.get('source_group') != group:
                        raise ValueError(
                            f'conflicting source_group for {image_path}: '
                            f'{existing.get("source_group")} versus {group}'
                        )
                    by_image[image_path] = candidate
            except Exception as error:
                failures.append({'manifest_path': manifest_path, 'error': str(error)})

        return by_image, failures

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
        manifests = [path for path in paths if path.endswith('/ingestion_manifest.json')]
        provenance, manifest_failures = self._manifest_provenance(manifests, revision)
        pairs: dict[str, dict[str, Any]] = {}

        for image_path in images:
            label_path = self._candidate_label_path(image_path)
            mask_path = next(
                (path for path in self._candidate_mask_paths(image_path) if path in path_set),
                None,
            )
            item_provenance = provenance.get(image_path, {})
            pairs[image_path] = {
                'label_path': item_provenance.get('label_path') or (
                    label_path if label_path in path_set else None
                ),
                'mask_path': item_provenance.get('mask_path') or mask_path,
                'sample_id': item_provenance.get('sample_id'),
                'source_group': item_provenance.get('source_group'),
                'source_group_origin': item_provenance.get('source_group_origin'),
                'manifest_path': item_provenance.get('manifest_path'),
            }

        return {
            'revision': revision,
            'images': images,
            'pairs': pairs,
            'ingestion_manifests': len(manifests),
            'manifest_failures': manifest_failures,
        }

    def inventory(self, force: bool = False) -> dict[str, Any]:
        revision = self.revision()
        if not revision:
            raise RuntimeError('Unable to resolve repository revision.')
        with self._inventory_lock:
            if force or self._inventory_revision != revision or self._inventory is None:
                self.__class__._inventory = self._build_inventory(revision)
                self.__class__._inventory_revision = revision
            return self._inventory

    @staticmethod
    def _merged_provenance(record: dict[str, Any], inferred: dict[str, Any]) -> dict[str, Any]:
        return {
            'sample_id': _text(record.get('sample_id')) or _text(inferred.get('sample_id')) or None,
            'source_group': _text(record.get('source_group')) or _text(inferred.get('source_group')) or None,
            'source_group_origin': (
                _text(record.get('source_group_origin'))
                or _text(inferred.get('source_group_origin'))
                or None
            ),
            'manifest_path': _text(record.get('manifest_path')) or _text(inferred.get('manifest_path')) or None,
        }

    def index(self, limit: int = 50, status_filter: str = 'all', query: str = '') -> dict[str, Any]:
        limit = _normalise_limit(limit)
        if status_filter not in {'all', 'approved', 'needs_review', 'quarantined', 'protected'}:
            raise ValueError(f'invalid status filter: {status_filter}')
        query = (query or '').strip().lower()
        inventory = self.inventory()
        records_doc = self.records()
        records = records_doc.get('items', {})

        totals = {
            'all': len(inventory['images']),
            'needs_review': 0,
            'approved': 0,
            'quarantined': 0,
            'protected': 0,
        }
        output = []
        for image_path in inventory['images']:
            iid = item_id(image_path)
            record = records.get(iid, {})
            if not isinstance(record, dict):
                record = {}
            inferred = inventory['pairs'].get(image_path, {})
            provenance = self._merged_provenance(record, inferred)
            role = record.get('role', 'train')
            protected = role in {'regression', 'independent'}
            status = record.get('status', 'protected' if protected else 'needs_review')
            if status in totals:
                totals[status] += 1

            searchable = ' '.join([
                image_path,
                str(provenance.get('source_group') or ''),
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

            mask_path = record.get('mask_path') or inferred.get('mask_path')
            label_path = record.get('label_path') or inferred.get('label_path')
            output.append({
                'id': iid,
                'image_path': image_path,
                'mask_path': mask_path,
                'label_path': label_path,
                'has_overlay': bool(mask_path or label_path),
                'status': status,
                'role': role,
                'sample_id': provenance.get('sample_id'),
                'source_group': provenance.get('source_group') or '',
                'source_group_origin': provenance.get('source_group_origin'),
                'manifest_path': provenance.get('manifest_path'),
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
            'ingestion_manifests': inventory.get('ingestion_manifests', 0),
            'manifest_failures': inventory.get('manifest_failures', []),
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
            raise AtomicBatchConflict(
                'Repository changed since this review batch was loaded. '
                'Refresh and restage before saving.'
            )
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

    def _hydrate_record(
        self,
        items: dict[str, Any],
        iid: str,
        by_id: dict[str, str],
        pairs: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        image_path = by_id.get(iid)
        if not image_path:
            raise AtomicBatchValidation(f'Unknown training item: {iid}')
        current = items.setdefault(iid, {})
        if not isinstance(current, dict):
            raise AtomicBatchValidation(f'Invalid stored record for {iid}')
        inferred = pairs.get(image_path, {})
        provenance = self._merged_provenance(current, inferred)
        if not provenance.get('source_group'):
            raise AtomicBatchValidation(
                f'{iid} has no source_group in its record or ingestion manifest.'
            )
        current.setdefault('image_path', image_path)
        current.setdefault('sample_id', provenance.get('sample_id'))
        current.setdefault('source_group', provenance['source_group'])
        current.setdefault('source_group_origin', provenance.get('source_group_origin'))
        current.setdefault('manifest_path', provenance.get('manifest_path'))
        current.setdefault('mask_path', inferred.get('mask_path'))
        current.setdefault('label_path', inferred.get('label_path'))
        return current

    def source_group_repair_preflight(self) -> dict[str, Any]:
        inventory = self.inventory(force=True)
        records = self.records().get('items', {})
        rows = []
        unresolved = []
        existing = 0
        repairable = 0
        approved_missing = 0

        for image_path in inventory['images']:
            iid = item_id(image_path)
            record = records.get(iid, {})
            if not isinstance(record, dict):
                record = {}
            inferred = inventory['pairs'].get(image_path, {})
            current_group = _text(record.get('source_group'))
            inferred_group = _text(inferred.get('source_group'))
            if current_group:
                existing += 1
                continue
            if record.get('status') == 'approved':
                approved_missing += 1
            if inferred_group:
                repairable += 1
                rows.append({
                    'item_id': iid,
                    'image_path': image_path,
                    'status': record.get('status', 'needs_review'),
                    'source_group': inferred_group,
                    'source_group_origin': inferred.get('source_group_origin'),
                    'manifest_path': inferred.get('manifest_path'),
                })
            else:
                unresolved.append({
                    'item_id': iid,
                    'image_path': image_path,
                    'status': record.get('status', 'needs_review'),
                })

        return {
            'revision': inventory['revision'],
            'records_with_source_group': existing,
            'missing_source_group': repairable + len(unresolved),
            'approved_missing_source_group': approved_missing,
            'repairable': repairable,
            'unresolved': unresolved,
            'manifest_failures': inventory.get('manifest_failures', []),
            'ready': repairable > 0 and not unresolved and not inventory.get('manifest_failures'),
            'proposed_rows': rows,
        }

    def repair_source_groups_atomic(
        self,
        *,
        expected_revision: Optional[str],
        request_id: str,
    ) -> dict[str, Any]:
        parent_commit = self._validate_expected_revision(expected_revision)
        if not request_id or len(request_id) < 8:
            raise AtomicBatchValidation('A stable request_id is required.')
        preflight = self.source_group_repair_preflight()
        if preflight['revision'] != parent_commit:
            raise AtomicBatchConflict('Repository changed while source-group repair was prepared.')
        if not preflight['ready']:
            raise AtomicBatchValidation(
                'Source-group repair is not ready. Resolve manifest failures or unresolved items first.'
            )

        records = self.records()
        items = records.setdefault('items', {})
        repaired = 0
        now = utcnow()
        for row in preflight['proposed_rows']:
            current = items.setdefault(row['item_id'], {})
            if _text(current.get('source_group')):
                continue
            current.setdefault('image_path', row['image_path'])
            current['source_group'] = row['source_group']
            current['source_group_origin'] = row.get('source_group_origin') or 'ingestion_manifest'
            current['manifest_path'] = row.get('manifest_path')
            current['source_group_repaired_utc'] = now
            current['source_group_repair_request_id'] = request_id
            repaired += 1

        records['source_group_repair'] = {
            'updated_utc': now,
            'request_id': request_id,
            'expected_parent': parent_commit,
            'repaired_records': repaired,
            'approved_missing_before': preflight['approved_missing_source_group'],
        }
        operation = CommitOperationAdd(
            path_in_repo=self.records_path,
            path_or_fileobj=self._records_bytes(records),
        )
        commit = self.api.create_commit(
            repo_id=settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
            operations=[operation],
            commit_message=f'training-library: repair source_group for {repaired} records [{request_id}]',
            commit_description=json.dumps(
                {'request_id': request_id, 'expected_parent': parent_commit},
                sort_keys=True,
            ),
            parent_commit=parent_commit,
        )
        self.__class__._inventory_revision = None
        return {
            'ok': True,
            'one_commit': True,
            'commit_oid': commit.oid,
            'commit_url': getattr(commit, 'commit_url', None),
            'request_id': request_id,
            'repaired': repaired,
            'approved_repaired': preflight['approved_missing_source_group'],
            'operations': 1,
        }

    def save_review_batch_atomic(
        self,
        *,
        approve_ids: list[str],
        quarantine_ids: list[str],
        corrected_masks: list[dict[str, Any]],
        expected_revision: Optional[str],
        note: str,
        request_id: str,
    ) -> dict[str, Any]:
        parent_commit = self._validate_expected_revision(expected_revision)
        approve, quarantine = set(approve_ids), set(quarantine_ids)
        corrected_ids = {str(item.get('item_id', '')) for item in corrected_masks}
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
        inventory = self.inventory()
        by_id = {item_id(path): path for path in inventory['images']}
        pairs = inventory['pairs']
        now = utcnow()
        operations: list[CommitOperationAdd] = []
        mask_results = []

        hydrated = {
            iid: self._hydrate_record(items, iid, by_id, pairs)
            for iid in unique_ids
        }
        for iid, current in hydrated.items():
            role = current.get('role', 'train')
            if role in {'regression', 'independent'}:
                raise AtomicBatchValidation(f'{iid} is protected {role} evidence.')

        for iid in sorted(approve):
            hydrated[iid].update(
                status='approved',
                reason='Quick approve batch',
                note=note,
                updated_utc=now,
                last_request_id=request_id,
            )
        for iid in sorted(quarantine):
            hydrated[iid].update(
                status='quarantined',
                reason='Rejected during quick review',
                note=note,
                updated_utc=now,
                last_request_id=request_id,
            )

        seen_paths = set()
        for correction in corrected_masks:
            iid = str(correction['item_id'])
            raw = self._validate_mask_png(str(correction['mask_png_base64']))
            current = hydrated[iid]
            proposed = (
                correction.get('mask_path')
                or current.get('mask_path')
                or f'{settings.records_prefix}/corrected_masks/{iid}.png'
            )
            mask_path = self._validate_mask_path(str(proposed))
            if mask_path in seen_paths:
                raise AtomicBatchValidation(f'Two corrections target {mask_path}')
            seen_paths.add(mask_path)
            operations.append(CommitOperationAdd(path_in_repo=mask_path, path_or_fileobj=raw))
            digest = sha256_bytes(raw)
            current.update(
                mask_path=mask_path,
                status='approved',
                reason=correction.get('reason') or 'Mask corrected',
                note=correction.get('note') or note,
                mask_sha256=digest,
                updated_utc=now,
                last_request_id=request_id,
            )
            mask_results.append({'item_id': iid, 'mask_path': mask_path, 'sha256': digest})

        operations.append(
            CommitOperationAdd(
                path_in_repo=self.records_path,
                path_or_fileobj=self._records_bytes(records),
            )
        )
        commit = self.api.create_commit(
            repo_id=settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
            operations=operations,
            commit_message=(
                f'training-library: save {len(approve)} approved, '
                f'{len(quarantine)} quarantined, {len(corrected_masks)} '
                f'corrected masks [{request_id}]'
            ),
            commit_description=json.dumps(
                {'request_id': request_id, 'expected_parent': parent_commit},
                sort_keys=True,
            ),
            parent_commit=parent_commit,
        )
        self.__class__._inventory_revision = None
        return {
            'ok': True,
            'commit_oid': commit.oid,
            'commit_url': getattr(commit, 'commit_url', None),
            'request_id': request_id,
            'approved': len(approve),
            'quarantined': len(quarantine),
            'corrected_masks': len(corrected_masks),
            'mask_results': mask_results,
            'operations': len(operations),
            'one_commit': True,
        }

    def duplicate_scan(self, limit: int = 250) -> dict[str, Any]:
        limit = _normalise_limit(limit)
        indexed = self.index(limit=limit)['items']
        groups: dict[str, list[dict[str, Any]]] = {}
        failures = []
        for item in indexed:
            try:
                digest = sha256_bytes(self._download_bytes(item['image_path']))
                groups.setdefault(digest, []).append(item)
            except Exception as error:
                failures.append({'image_path': item['image_path'], 'error': str(error)})
        return {
            'exact_groups': [
                {'sha256': digest, 'items': values}
                for digest, values in groups.items()
                if len(values) > 1
            ],
            'near_groups': [],
            'scanned': len(indexed),
            'failures': failures,
        }
