from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import numpy as np
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image

from .config import settings
from ..dataset_ingestion.config import settings as ingestion_settings
from ..dataset_ingestion.source_group import authoritative_page_number

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
MASK_HINTS = ('mask', 'masks', 'corrected')
ALLOWED_LIMITS = {50, 100, 250, 500}
MAX_BATCH_ITEMS = 500
MAX_CORRECTED_MASKS = 100
MAX_PAGE_TILES = 2_000
MAX_PAGE_PIXELS = 50_000_000
MAX_CORRECTED_LABEL_POINTS = 100_000
MAX_CORRECTED_BRIDGE_QUERIES = 50_000_000
logger = logging.getLogger(__name__)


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
            and '/images/tiles/' not in f'/{lower}'
            and not any(hint in lower for hint in MASK_HINTS)
        )

    @staticmethod
    def _is_release_output(path: str) -> bool:
        prefix = str(settings.releases_prefix or '').strip('/')
        if not prefix:
            return False

        clean_path = str(path).strip('/')
        return (
            clean_path == prefix
            or clean_path.startswith(prefix + '/')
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

    @staticmethod
    def _filename_provenance(image_path: str) -> dict[str, Any]:
        path = PurePosixPath(image_path)
        match = re.fullmatch(r'([0-9a-f]{64})_y([0-9]+)_x([0-9]+)', path.stem)
        if not match:
            return {}
        sample_id, y, x = match.groups()
        # Only recover the content-addressed layout written by DatasetIngestion.
        if f'/{sample_id}/dataset/images/' not in f'/{image_path}':
            return {}
        return {
            'sample_id': sample_id,
            'tile': {'x': int(x), 'y': int(y)},
        }

    def _manifest_provenance(self, manifest_paths: list[str], revision: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
        by_image: dict[str, dict[str, Any]] = {}
        failures: list[dict[str, str]] = []

        for manifest_path in sorted(manifest_paths):
            try:
                manifest = json.loads(self._download_bytes(manifest_path, revision).decode('utf-8'))
                if not isinstance(manifest, dict):
                    raise ValueError('manifest root is not an object')
                rows = manifest.get('items')
                if not isinstance(rows, list):
                    raise ValueError('manifest items is not a list')

                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    image_path = self._manifest_image_path(row)
                    if not image_path:
                        continue
                    try:
                        group, origin = authoritative_page_number(
                            image_path=image_path,
                            manifest=manifest,
                            item=row,
                        )
                    except Exception:
                        group, origin = '', ''
                    candidate = {
                        'sample_id': _text(row.get('sample_id')) or _text(manifest.get('sample_id')) or None,
                        'source_group': group,
                        'source_group_origin': origin or None,
                        'manifest_path': manifest_path,
                        'mask_path': self._manifest_path_value(row, 'mask_path', 'mask'),
                        'label_path': self._manifest_path_value(row, 'label_path', 'label'),
                        'tile': {
                            key: row.get(key)
                            for key in ('x', 'y', 'width', 'height')
                            if row.get(key) is not None
                        },
                    }
                    nested_tile = row.get('tile')
                    if isinstance(nested_tile, dict):
                        for key in ('x', 'y', 'width', 'height'):
                            if key not in candidate['tile'] and nested_tile.get(key) is not None:
                                candidate['tile'][key] = nested_tile[key]
                    recovered = self._filename_provenance(image_path)
                    if recovered and candidate['sample_id'] in {None, recovered['sample_id']}:
                        candidate['sample_id'] = candidate['sample_id'] or recovered['sample_id']
                        for key, value in recovered['tile'].items():
                            candidate['tile'].setdefault(key, value)
                    existing = by_image.get(image_path)
                    if existing and existing.get('source_group') and group and existing['source_group'] != group:
                        raise ValueError(
                            f'conflicting source_group for {image_path}: '
                            f'{existing["source_group"]} versus {group}'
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
        images = sorted(
            path 
            for path in paths 
            if self._is_training_image(path)
            and not self._is_release_output(path)
        )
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
            if not item_provenance:
                item_provenance = self._filename_provenance(image_path)
                if item_provenance:
                    item_provenance['recovered_from_filename'] = True
            pairs[image_path] = {
                'label_path': item_provenance.get('label_path') or (
                    label_path if label_path in path_set else None
                ),
                'mask_path': item_provenance.get('mask_path') or mask_path,
                'sample_id': item_provenance.get('sample_id'),
                'source_group': item_provenance.get('source_group'),
                'source_group_origin': item_provenance.get('source_group_origin'),
                'manifest_path': item_provenance.get('manifest_path'),
                'tile': item_provenance.get('tile') or {},
                'recovered_from_filename': item_provenance.get('recovered_from_filename', False),
            }

        expected_page_tiles: dict[str, set[str]] = {}
        for image_path, item_provenance in provenance.items():
            sample_id = _text(item_provenance.get('sample_id'))
            if sample_id:
                expected_page_tiles.setdefault(sample_id, set()).add(image_path)

        expected_counts = {sample_id: len(paths) for sample_id, paths in expected_page_tiles.items()}
        if ingestion_settings.ledger_path in path_set:
            try:
                ledger = json.loads(self._download_bytes(ingestion_settings.ledger_path, revision))
                for sample_id, entry in ledger['objects'].items():
                    count = int(entry['tiles'])
                    if count > 0:
                        expected_counts[sample_id] = max(count, expected_counts.get(sample_id, 0))
                for pair in pairs.values():
                    entry = ledger['objects'].get(pair.get('sample_id'), {})
                    if not pair.get('source_group') and _text(entry.get('source_group')):
                        pair['source_group'] = _text(entry['source_group'])
                        pair['source_group_origin'] = _text(entry.get('source_group_origin')) or 'ingestion_ledger'
            except Exception as error:
                manifest_failures.append({'manifest_path': ingestion_settings.ledger_path, 'error': str(error)})

        return {
            'revision': revision,
            'images': images,
            'pairs': pairs,
            'ingestion_manifests': len(manifests),
            'manifest_failures': manifest_failures,
            'expected_page_tiles': expected_counts,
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
                'tile': inferred.get('tile') or {},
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

    def _source_page_groups(self) -> dict[str, dict[str, Any]]:
        inventory = self.inventory()
        records = self.records()
        item_records = records.get('items', {})
        page_reviews = records.get('pages', {})
        if not isinstance(item_records, dict):
            item_records = {}
        if not isinstance(page_reviews, dict):
            page_reviews = {}

        groups: dict[str, dict[str, Any]] = {}
        for image_path in inventory['images']:
            iid = item_id(image_path)
            record = item_records.get(iid, {})
            if not isinstance(record, dict):
                record = {}
            inferred = inventory['pairs'].get(image_path, {})
            sample_id = _text(record.get('sample_id')) or _text(inferred.get('sample_id'))
            # A sample_id identifies one source page; source_group may span pages for dataset splitting.
            page_id = sample_id or f'image:{iid}'
            provenance_missing = (
                not sample_id
                and '/dataset/images/' in f'/{image_path.strip("/")}/'
            )
            role = record.get('role', 'train')
            protected = role in {'regression', 'independent'}
            group = groups.setdefault(page_id, {
                'id': page_id,
                'sample_id': sample_id or None,
                'source_group': _text(record.get('source_group')) or _text(inferred.get('source_group')),
                'manifest_path': _text(record.get('manifest_path')) or _text(inferred.get('manifest_path')),
                'status': 'needs_review',
                'items': [],
                'protected': False,
                'provenance_missing': False,
                'coverage_unknown': False,
            })
            group['provenance_missing'] = group['provenance_missing'] or provenance_missing
            group['protected'] = group['protected'] or protected
            group['coverage_unknown'] = group['coverage_unknown'] or (
                inferred.get('recovered_from_filename', False)
                and sample_id not in inventory.get('expected_page_tiles', {})
            )
            group['items'].append({
                'id': iid,
                'image_path': image_path,
                'mask_path': record.get('mask_path') or inferred.get('mask_path'),
                'label_path': record.get('label_path') or inferred.get('label_path'),
                'tile': inferred.get('tile') or {},
                'protected': protected,
            })

        for page_id, group in groups.items():
            review = page_reviews.get(page_id, {})
            if isinstance(review, dict) and review.get('status') in {'approved', 'quarantined'}:
                group['status'] = review['status']
            def position(item: dict[str, Any], key: str) -> int:
                try:
                    value = int(item['tile'].get(key, 0) or 0)
                    return value if value >= 0 else -1
                except (TypeError, ValueError):
                    return -1

            group['items'].sort(key=lambda item: (
                position(item, 'y'),
                position(item, 'x'),
                item['image_path'],
            ))
            group['tile_count'] = len(group['items'])
            group['expected_tile_count'] = (
                inventory.get('expected_page_tiles', {}).get(group['sample_id'])
                if group['sample_id']
                else None
            )
            group['preview_ready'] = all(
                all(key in item['tile'] for key in ('x', 'y'))
                and position(item, 'x') >= 0
                and position(item, 'y') >= 0
                for item in group['items']
            ) or (len(group['items']) == 1 and not group['sample_id'])
            if group['provenance_missing'] or group['coverage_unknown']:
                group['preview_ready'] = False
            if (
                group['expected_tile_count'] is not None
                and group['expected_tile_count'] != group['tile_count']
            ):
                group['preview_ready'] = False
            group['item_paths'] = [item['image_path'] for item in group['items']]
        return groups

    def source_pages(
        self,
        limit: int = 50,
        status_filter: str = 'all',
        query: str = '',
    ) -> dict[str, Any]:
        limit = _normalise_limit(limit)
        if status_filter not in {'all', 'approved', 'needs_review', 'quarantined', 'protected'}:
            raise ValueError(f'invalid page status filter: {status_filter}')
        query = (query or '').strip().lower()
        groups = self._source_page_groups()
        output = []
        totals = {'all': len(groups), 'needs_review': 0, 'approved': 0, 'quarantined': 0, 'protected': 0}
        for page in groups.values():
            status = 'protected' if page['protected'] else page['status']
            totals[status] += 1
            searchable = ' '.join([
                page['id'],
                page.get('source_group') or '',
                page.get('manifest_path') or '',
                *page['item_paths'],
            ]).lower()
            if status_filter not in {'all', status} or (query and query not in searchable):
                continue
            if len(output) < limit:
                output.append({
                    key: value for key, value in page.items()
                    if key not in {'items', 'item_paths'}
                } | {'items': page['items']})
        return {
            'revision': self.inventory()['revision'],
            'pages': output,
            'returned': len(output),
            'total_pages': totals['all'],
            'totals': totals,
        }

    def source_page(self, page_id: str) -> dict[str, Any]:
        if not page_id or len(page_id) > 200:
            raise AtomicBatchValidation('Invalid source page ID.')
        page = self._source_page_groups().get(page_id)
        if page is None:
            raise AtomicBatchValidation(f'Unknown source page: {page_id}')
        if len(page['items']) > MAX_PAGE_TILES:
            raise AtomicBatchValidation('Source page contains too many tiles to compose.')
        return page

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

    @staticmethod
    def _corrected_label_bytes(binary: Any) -> bytes:
        import cv2
        import numpy as np
        from scipy.spatial import cKDTree
        from ..dataset_ingestion.core import label_bytes

        contours, hierarchy = cv2.findContours(
            binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        if hierarchy is None or not np.any(hierarchy[0, :, 3] >= 0):
            return label_bytes(binary.astype(np.uint8))

        # Join interior rings with zero-width bridges so each connected annotation
        # remains one YOLO instance, rather than filling holes or fragmenting it.
        height, width = binary.shape
        lines: list[str] = []
        if sum(len(contour) for contour in contours) > MAX_CORRECTED_LABEL_POINTS:
            raise AtomicBatchValidation('Corrected mask exceeds the safe contour point count.')
        queries_left = MAX_CORRECTED_BRIDGE_QUERIES

        def nearest(tree: Any, ring: Any) -> tuple[float, int, int, int]:
            nonlocal queries_left
            queries_left -= len(ring)
            if queries_left < 0:
                raise AtomicBatchValidation('Corrected mask exceeds the safe hole-bridging complexity.')
            distances, indices = tree.query(ring)
            index = int(distances.argmin())
            x, y = tree.data[indices[index]]
            return float(distances[index]), int(x), int(y), index

        for index, contour in enumerate(contours):
            if hierarchy[0, index, 3] >= 0 or cv2.contourArea(contour) < ingestion_settings.minimum_contour_area:
                continue
            polygon = contour.reshape(-1, 2)
            holes = {
                child_index: child.reshape(-1, 2) for child_index, child in enumerate(contours)
                if hierarchy[0, child_index, 3] == index
            }
            tree = cKDTree(polygon)
            matches = {child_index: nearest(tree, hole) for child_index, hole in holes.items()}
            while holes:
                child_index = min(matches, key=lambda child_index: (matches[child_index], child_index))
                _, x, y, hole_index = matches.pop(child_index)
                outer_index = int(np.flatnonzero(np.all(polygon == (x, y), axis=1))[0])
                hole = holes.pop(child_index)
                ring = np.concatenate((hole[hole_index:], hole[:hole_index + 1]))
                polygon = np.concatenate((polygon[:outer_index + 1], ring, polygon[outer_index:]))
                if holes:
                    # Previously searched points are unchanged; only the new ring
                    # can improve the remaining holes' cached nearest bridges.
                    tree = cKDTree(hole)
                    for child_index, remaining in holes.items():
                        matches[child_index] = min(matches[child_index], nearest(tree, remaining))
            polygon = cv2.approxPolyDP(polygon.reshape(-1, 1, 2), 0, True).reshape(-1, 2)
            # A quarter-pixel offset survives both preview rounding and training
            # rasterization's integer truncation without changing selected pixels.
            coordinates = ((polygon.astype(np.float64) + .25) / (width, height)).reshape(-1)
            lines.append('0 ' + ' '.join(f'{value:.10f}' for value in coordinates))
        return (('\n'.join(lines) + '\n') if lines else '').encode()

    @staticmethod
    def _approved_page_tiles(
        image_bytes: bytes,
        mask_bytes: bytes,
        root: str,
        page_id: str,
        source_group: str,
        now: str,
    ) -> tuple[list[CommitOperationAdd], list[dict[str, Any]]]:
        """Create training tiles only from a whole page's approved image and mask."""
        with Image.open(io.BytesIO(image_bytes)) as source:
            page = source.convert('RGB')
        with Image.open(io.BytesIO(mask_bytes)) as source:
            mask = source.convert('L').point(lambda value: 255 if value > 0 else 0)
        if page.size != mask.size:
            raise AtomicBatchValidation('Approved page image and mask dimensions do not match.')
        width, height = page.size
        if width * height > MAX_PAGE_PIXELS:
            raise AtomicBatchValidation('Approved page dimensions exceed the safe tiling limit.')
        tile_size = ingestion_settings.tile_size
        stride = ingestion_settings.tile_stride
        if tile_size < 1 or stride < 1 or stride > tile_size:
            raise AtomicBatchValidation('YOLO tile size or stride is invalid.')

        def positions(length: int) -> list[int]:
            if length <= tile_size:
                return [0]
            result = list(range(0, length - tile_size + 1, stride))
            if result[-1] != length - tile_size:
                result.append(length - tile_size)
            return result

        x_positions, y_positions = positions(width), positions(height)
        if len(x_positions) * len(y_positions) > MAX_PAGE_TILES:
            raise AtomicBatchValidation('Approved page would generate too many training tiles.')
        operations: list[CommitOperationAdd] = []
        tile_records: list[dict[str, Any]] = []
        for y in y_positions:
            for x in x_positions:
                name = f'{page_id}_y{y:04d}_x{x:04d}'
                bounds = (x, y, min(x + tile_size, width), min(y + tile_size, height))
                tile_image = page.crop(bounds)
                tile_mask = mask.crop(bounds)
                image_path = f'{root}/images/tiles/candidates/{name}.jpg'
                mask_path = f'{root}/masks/tiles/candidates/{name}.png'
                label_path = f'{root}/labels/tiles/candidates/{name}.txt'
                image_output = io.BytesIO()
                tile_image.save(image_output, format='JPEG', quality=95)
                mask_output = io.BytesIO()
                tile_mask.save(mask_output, format='PNG')
                operations.extend([
                    CommitOperationAdd(path_in_repo=image_path, path_or_fileobj=image_output.getvalue()),
                    CommitOperationAdd(path_in_repo=mask_path, path_or_fileobj=mask_output.getvalue()),
                    CommitOperationAdd(
                        path_in_repo=label_path,
                        path_or_fileobj=HFTrainingStore._corrected_label_bytes(
                            np.asarray(tile_mask) > 0
                        ),
                    ),
                ])
                tile_records.append({
                    'id': item_id(image_path),
                    'image_path': image_path,
                    'mask_path': mask_path,
                    'label_path': label_path,
                    'source_page_id': page_id,
                    'source_group': source_group,
                    'status': 'approved',
                    'role': 'train',
                    'tile': {
                        'x': x, 'y': y,
                        'width': tile_image.width, 'height': tile_image.height,
                    },
                    'updated_utc': now,
                })
        return operations, tile_records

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
            try:
                page, origin = authoritative_page_number(
                    image_path=image_path,
                    record=current,
                )
            except Exception:
                page, origin = '', ''

            if page:
                current['source_group'] = page
                current['source_group_origin'] = origin
                current['source_group_authority'] = 'page_number'
                provenance['source_group'] = page
                provenance['source_group_origin'] = origin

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
        """GET-safe preview. No repository mutation occurs."""
        inventory = self.inventory(force=True)
        records_doc = self.records()
        records = records_doc.get('items', {})
        proposed_rows = []
        unresolved = []
        unchanged = 0
        changed = 0
        approved_changed = 0

        for image_path in inventory['images']:
            iid = item_id(image_path)
            record = records.get(iid, {})
            if not isinstance(record, dict):
                unresolved.append({
                    'item_id': iid,
                    'image_path': image_path,
                    'reason': 'stored record is not an object',
                })
                continue

            current = _text(record.get('source_group'))
            if current:
                unchanged += 1
                continue

            try:
                source_group, origin = authoritative_page_number(
                    image_path=image_path,
                    record=record,
                    manifest={},
                )
            except Exception:
                logger.exception('Source-group preflight could not resolve an item')
                unresolved.append({
                    'item_id': iid,
                    'image_path': image_path,
                    'status': record.get('status', 'needs_review'),
                    'reason': 'Could not determine the authoritative source group.',
                })
                continue

            changed += 1
            if record.get('status') == 'approved':
                approved_changed += 1
            proposed_rows.append({
                'item_id': iid,
                'image_path': image_path,
                'status': record.get('status', 'needs_review'),
                'previous_source_group': None,
                'source_group': source_group,
                'source_group_origin': origin,
                'source_group_authority': 'page_number',
            })

        return {
            'revision': inventory['revision'],
            'policy': 'page_number_is_authoritative_source_group',
            'records_scanned': len(inventory['images']),
            'unchanged': unchanged,
            'changed': changed,
            'approved_changed': approved_changed,
            'unresolved': unresolved,
            'ready': changed > 0 and not unresolved,
            'proposed_rows': proposed_rows,
        }

    def repair_source_groups_atomic(
        self,
        *,
        expected_revision: Optional[str],
        request_id: str,
    ) -> dict[str, Any]:
        """Apply the GET preflight proposal in one parent-guarded commit."""
        parent_commit = self._validate_expected_revision(expected_revision)
        if not request_id or len(request_id) < 8:
            raise AtomicBatchValidation('A stable request_id is required.')

        preflight = self.source_group_repair_preflight()
        if preflight['revision'] != parent_commit:
            raise AtomicBatchConflict(
                'Repository changed while page-number source-group repair was prepared.'
            )
        if not preflight['ready']:
            raise AtomicBatchValidation(
                'Page-number source-group repair is not ready. '
                'Resolve every unresolved or conflicting page number first.'
            )

        records = self.records()
        items = records.setdefault('items', {})
        now = utcnow()
        changed = 0

        for row in preflight['proposed_rows']:
            current = items.setdefault(row['item_id'], {})
            if not isinstance(current, dict):
                raise AtomicBatchValidation(
                    f"Invalid stored record for {row['item_id']}"
                )
            if _text(current.get('source_group')):
                raise AtomicBatchConflict(
                    f"Source group appeared during repair preparation for {row['item_id']}"
                )

            resolved, origin = authoritative_page_number(
                image_path=row['image_path'],
                record=current,
            )
            if resolved != row['source_group']:
                raise AtomicBatchConflict(
                    f"Page-number evidence changed for {row['item_id']}"
                )

            current.setdefault('image_path', row['image_path'])
            current['source_group'] = resolved
            current['source_group_origin'] = origin
            current['source_group_authority'] = 'page_number'
            current['source_group_updated_utc'] = now
            current['source_group_repair_request_id'] = request_id
            changed += 1

        records['source_group_repair'] = {
            'updated_utc': now,
            'request_id': request_id,
            'expected_parent': parent_commit,
            'changed_records': changed,
            'approved_changed': preflight['approved_changed'],
            'policy': 'page_number_is_authoritative_source_group',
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
            commit_message=(
                f'training-library: set page-number source groups for '
                f'{changed} records [{request_id}]'
            ),
            commit_description=json.dumps(
                {
                    'request_id': request_id,
                    'expected_parent': parent_commit,
                    'policy': 'page_number_is_authoritative_source_group',
                },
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
            'changed': changed,
            'approved_changed': preflight['approved_changed'],
            'operations': 1,
            'policy': 'page_number_is_authoritative_source_group',
        }

    def save_review_batch_atomic(
        self,
        *,
        approve_ids: list[str],
        quarantine_ids: list[str],
        approve_pages: list[str],
        quarantine_pages: list[str],
        corrected_masks: list[dict[str, Any]],
        expected_revision: Optional[str],
        note: str,
        request_id: str,
        corrected_pages: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Persist staged reviews and corrected masks in one HF commit."""
        corrected_pages = corrected_pages or []
        corrected_masks = list(corrected_masks)
        corrected_page_ids = [str(page.get('page_id') or '') for page in corrected_pages]
        if (
            any(not page_id for page_id in corrected_page_ids)
            or len(corrected_page_ids) != len(set(corrected_page_ids))
        ):
            raise AtomicBatchValidation('Each corrected page must have a unique page_id.')
        if set(corrected_page_ids) & set(approve_pages + quarantine_pages):
            raise AtomicBatchValidation('A corrected page cannot also have a page decision.')
        if len(corrected_pages) > MAX_CORRECTED_MASKS:
            raise AtomicBatchValidation('A batch may contain at most 100 corrected pages.')
        approve_ids = list(dict.fromkeys(str(value) for value in approve_ids))
        quarantine_ids = list(dict.fromkeys(str(value) for value in quarantine_ids))
        approve_pages = list(dict.fromkeys(str(value) for value in approve_pages))
        quarantine_pages = list(dict.fromkeys(str(value) for value in quarantine_pages))
        if (
            len(approve_ids) > MAX_BATCH_ITEMS
            or len(quarantine_ids) > MAX_BATCH_ITEMS
            or len(approve_pages) > MAX_BATCH_ITEMS
            or len(quarantine_pages) > MAX_BATCH_ITEMS
        ):
            raise AtomicBatchValidation('A batch may contain at most 500 approvals or quarantines.')
        if len(corrected_masks) > MAX_CORRECTED_MASKS:
            raise AtomicBatchValidation('A batch may contain at most 100 corrected masks.')
        if set(approve_ids) & set(quarantine_ids):
            raise AtomicBatchValidation('Items cannot be both approved and quarantined.')
        if not approve_ids and not quarantine_ids and not approve_pages and not quarantine_pages and not corrected_masks and not corrected_pages:
            raise AtomicBatchValidation('Batch is empty.')
        if set(approve_ids) & set(quarantine_ids):
            raise AtomicBatchValidation('Items cannot be both approved and quarantined.')
        if set(approve_pages) & set(quarantine_pages):
            raise AtomicBatchValidation('Pages cannot be both approved and quarantined.')
        if not request_id or len(request_id) < 8:
            raise AtomicBatchValidation('A stable request_id is required.')

        parent_commit = self._validate_expected_revision(expected_revision)
        inventory = self.inventory(force=True)
        if inventory['revision'] != parent_commit:
            raise AtomicBatchConflict('Repository changed while the review batch was prepared.')

        by_id = {item_id(image_path): image_path for image_path in inventory['images']}
        records = self.records()
        items = records.setdefault('items', {})
        page_reviews = records.setdefault('pages', {})
        if not isinstance(items, dict):
            raise AtomicBatchValidation('Stored records.json items value is invalid.')
        if not isinstance(page_reviews, dict):
            raise AtomicBatchValidation('Stored records.json pages value is invalid.')

        page_groups = self._source_page_groups()
        correction_ids = [str(item.get('item_id') or '') for item in corrected_masks]
        if len(correction_ids) != len(set(correction_ids)):
            raise AtomicBatchValidation('Each corrected mask must have a unique item_id.')
        requested_tile_ids = (
            set(approve_ids)
            | set(quarantine_ids)
            | set(correction_ids)
        )
        protected_tile_ids = {
            iid for iid in requested_tile_ids
            if isinstance(items.get(iid), dict)
            and items[iid].get('role') in {'regression', 'independent'}
        }
        if protected_tile_ids:
            raise AtomicBatchValidation(
                'Protected regression/independent evidence cannot be batch-disposed or corrected.'
            )
        selected_pages = set(approve_pages) | set(quarantine_pages) | set(corrected_page_ids)
        if len(requested_tile_ids) + len(selected_pages) > MAX_BATCH_ITEMS:
            raise AtomicBatchValidation('A Save may contain at most 500 unique items.')
        if selected_pages & set(approve_ids + quarantine_ids):
            raise AtomicBatchValidation('A page cannot be combined with tile decisions in the same Save.')
        if selected_pages & {str(item.get('item_id') or '') for item in corrected_masks}:
            raise AtomicBatchValidation('A page cannot be combined with tile corrections in the same Save.')
        unknown_pages = selected_pages - page_groups.keys()
        if unknown_pages:
            raise AtomicBatchValidation(f'Unknown source page(s): {sorted(unknown_pages)}')
        incomplete_pages = [
            page_id for page_id in selected_pages
            if not page_groups[page_id]['preview_ready']
        ]
        if incomplete_pages:
            raise AtomicBatchValidation(
                'Pages with incomplete provenance or tile coverage cannot be reviewed: '
                f'{sorted(incomplete_pages)}'
            )
        page_item_ids = {
            item['id']
            for page_id in selected_pages
            for item in page_groups[page_id]['items']
        }
        if page_item_ids & (set(approve_ids) | set(quarantine_ids) | {
            str(item.get('item_id') or '') for item in corrected_masks
        }):
            raise AtomicBatchValidation('Page review conflicts with a tile decision in the same Save.')
        if any(page_groups[page_id]['protected'] for page_id in selected_pages):
            raise AtomicBatchValidation('Protected regression/independent pages cannot be batch-disposed.')

        for correction in corrected_pages:
            page = page_groups[correction['page_id']]
            if len(page['items']) > MAX_PAGE_TILES:
                raise AtomicBatchValidation('Source page contains too many tiles to correct.')
            raw = self._validate_mask_png(str(correction.get('mask_png_base64') or ''))
            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > MAX_PAGE_PIXELS:
                    raise AtomicBatchValidation('Corrected page dimensions exceed the safe limit.')
                mask = source.convert('L').point(lambda value: 255 if value > 0 else 0)
            bounds = []
            for tile in page['items']:
                with Image.open(io.BytesIO(self.file_bytes(tile['image_path']))) as image:
                    width, height = image.size
                geometry = tile.get('tile') or {}
                x, y = int(geometry.get('x', 0)), int(geometry.get('y', 0))
                if x < 0 or y < 0 or width * height > MAX_PAGE_PIXELS:
                    raise AtomicBatchValidation('Invalid tile dimensions for page correction.')
                if any(
                    geometry.get(key) is not None and int(geometry[key]) != value
                    for key, value in (('width', width), ('height', height))
                ):
                    raise AtomicBatchValidation('Manifest tile dimensions do not match the image.')
                bounds.append((x, y, x + width, y + height))
            expected_size = (max(box[2] for box in bounds), max(box[3] for box in bounds))
            if mask.size != expected_size:
                raise AtomicBatchValidation('Corrected page mask dimensions do not match the composed page.')
            for tile, box in zip(page['items'], bounds):
                output = io.BytesIO()
                tile_mask = mask.crop(box)
                tile_mask.save(output, format='PNG')
                corrected_masks.append({
                    'item_id': tile['id'],
                    'mask_png_base64': base64.b64encode(output.getvalue()).decode('ascii'),
                    'reason': correction.get('reason') or 'Page mask corrected',
                    'note': correction.get('note') or '',
                })
            approve_pages.append(correction['page_id'])

        now = utcnow()
        operations: list[CommitOperationAdd] = []
        corrected_page_masks: dict[str, bytes] = {}
        changed = 0
        changed_pages = 0

        def invalidate_page_review(iid: str) -> None:
            image_path = by_id.get(iid)
            if not image_path:
                return
            inferred = inventory['pairs'].get(image_path, {})
            record = items.get(iid, {})
            sample_id = _text(record.get('sample_id')) or _text(inferred.get('sample_id'))
            page_id = sample_id or f'image:{iid}'
            if page_id in corrected_page_ids:
                return
            existing = page_reviews.get(page_id)
            if isinstance(existing, dict):
                existing.update({
                    'status': 'needs_review',
                    'invalidated_utc': now,
                    'invalidation_reason': 'A child tile changed after whole-page review.',
                })

        for iid in approve_ids:
            record = self._hydrate_record(items, iid, by_id, inventory['pairs'])
            record['status'] = 'approved'
            record['reason'] = note or 'Training-library staged batch'
            record['note'] = note or ''
            record['updated_utc'] = now
            record['review_request_id'] = request_id
            record['role'] = record.get('role', 'train')
            invalidate_page_review(iid)
            changed += 1

        for iid in quarantine_ids:
            record = self._hydrate_record(items, iid, by_id, inventory['pairs'])
            record['status'] = 'quarantined'
            record['reason'] = note or 'Training-library staged batch'
            record['note'] = note or ''
            record['updated_utc'] = now
            record['review_request_id'] = request_id
            record['role'] = record.get('role', 'train')
            invalidate_page_review(iid)
            changed += 1

        for page_id, status in [
            *((page_id, 'approved') for page_id in approve_pages),
            *((page_id, 'quarantined') for page_id in quarantine_pages),
        ]:
            page = page_groups[page_id]
            page_reviews[page_id] = {
                'status': status,
                'sample_id': page.get('sample_id'),
                'source_group': page.get('source_group'),
                'item_ids': [item['id'] for item in page['items']],
                'reason': note or 'Whole-page quality assurance',
                'note': note or '',
                'updated_utc': now,
                'review_request_id': request_id,
            }
            for page_item in page['items']:
                record = self._hydrate_record(items, page_item['id'], by_id, inventory['pairs'])
                record.update({
                    'status': status,
                    'reason': note or 'Whole-page quality assurance',
                    'note': note or '',
                    'updated_utc': now,
                    'review_request_id': request_id,
                    'role': record.get('role', 'train'),
                })
                changed += 1
            changed_pages += 1

        for correction in corrected_masks:
            iid = str(correction.get('item_id') or '')
            if not iid:
                raise AtomicBatchValidation('Each corrected mask must have a unique item_id.')
            if iid in quarantine_ids:
                raise AtomicBatchValidation('Corrected masks cannot be quarantined in the same Save.')

            record = self._hydrate_record(items, iid, by_id, inventory['pairs'])
            image_path = by_id[iid]
            raw = self._validate_mask_png(str(correction.get('mask_png_base64') or ''))
            corrected_page_masks[iid] = raw
            import numpy as np

            with Image.open(io.BytesIO(raw)) as source:
                if source.width * source.height > MAX_PAGE_PIXELS:
                    raise AtomicBatchValidation('Corrected mask dimensions exceed the safe limit.')
                binary = np.asarray(source.convert('L')) > 0
            label_path = str(PurePosixPath(image_path).with_suffix('.txt')).replace(
                '/images/', '/corrected_labels/', 1
            )
            operations.append(CommitOperationAdd(
                path_in_repo=label_path, path_or_fileobj=self._corrected_label_bytes(binary)
            ))

            mask_path = self._validate_mask_path(
                str(correction.get('mask_path') or '')
                or str(PurePosixPath(image_path).with_name(PurePosixPath(image_path).stem + '_mask.png')).replace('/images/', '/corrected_masks/', 1)
            )

            operations.append(CommitOperationAdd(path_in_repo=mask_path, path_or_fileobj=raw))
            record['status'] = 'approved'
            record['mask_path'] = mask_path
            record['reason'] = str(correction.get('reason') or 'Mask corrected')[:200]
            record['note'] = str(correction.get('note') or '')[:2000]
            record['updated_utc'] = now
            record['review_request_id'] = request_id
            record['role'] = record.get('role', 'train')
            record['corrected_mask_sha256'] = sha256_bytes(raw)
            record['corrected_mask_updated_utc'] = now
            record['label_path'] = label_path
            invalidate_page_review(iid)
            changed += 1

        tiled_pages: dict[str, int] = {}
        for page_id in approve_pages:
            page = page_groups[page_id]
            page_item = page['items'][0]
            image_path = page_item['image_path']
            marker = '/images/whole_pages/'
            if marker not in image_path:
                continue
            if not re.fullmatch(r'[0-9a-f]{64}', page_id):
                raise AtomicBatchValidation('Whole-page source IDs must be content-addressed.')
            if not page.get('source_group'):
                raise AtomicBatchValidation('Approved whole page has no source group for training splits.')
            page_item_id = page_item['id']
            page_record = items.get(page_item_id, {})
            mask_path = page_record.get('mask_path') or page_item.get('mask_path')
            if not mask_path:
                raise AtomicBatchValidation('Approved whole page has no authoritative mask.')
            mask_path = self._validate_mask_path(mask_path)
            mask_bytes = corrected_page_masks.get(page_item_id)
            if mask_bytes is None:
                mask_bytes = self.file_bytes(mask_path)
            root = image_path.split(marker, 1)[0]
            safe_image_path = str(PurePosixPath(image_path)).strip('/')
            if (
                not safe_image_path
                or '\\' in safe_image_path
                or '..' in PurePosixPath(safe_image_path).parts
            ):
                raise AtomicBatchValidation('Approved whole-page image path is invalid.')
            tile_operations, tile_records = self._approved_page_tiles(
                image_bytes=self.file_bytes(safe_image_path),
                mask_bytes=mask_bytes,
                root=root,
                page_id=page_id,
                source_group=page['source_group'],
                now=now,
            )
            if sum(tiled_pages.values()) + len(tile_records) > MAX_PAGE_TILES:
                raise AtomicBatchValidation('Review batch would generate too many training tiles.')
            operations.extend(tile_operations)
            for tile_record in tile_records:
                tile_id = tile_record.pop('id')
                items[tile_id] = tile_record
            tiled_pages[page_id] = len(tile_records)
            page_reviews[page_id]['training_tile_count'] = len(tile_records)
            page_reviews[page_id]['training_tiles_updated_utc'] = now

        for page_id in quarantine_pages:
            page = page_groups[page_id]
            if not any('/images/whole_pages/' in item['image_path'] for item in page['items']):
                continue
            for record in items.values():
                if isinstance(record, dict) and record.get('source_page_id') == page_id:
                    record['status'] = 'quarantined'
                    record['updated_utc'] = now
            page_reviews[page_id]['training_tile_count'] = 0

        operations.append(CommitOperationAdd(
            path_in_repo=self.records_path,
            path_or_fileobj=self._records_bytes(records),
        ))

        commit = self.api.create_commit(
            repo_id=settings.repo_id,
            repo_type=settings.repo_type,
            revision=settings.working_revision,
            operations=operations,
            commit_message=f'training-library: save {changed} staged review item(s) [{request_id}]',
            commit_description=json.dumps({
                'request_id': request_id,
                'expected_parent': parent_commit,
                'approved': len(approve_ids),
                'quarantined': len(quarantine_ids),
                'approved_pages': len(approve_pages),
                'quarantined_pages': len(quarantine_pages),
                'corrected_masks': len(corrected_masks),
                'corrected_pages': len(corrected_pages),
            }, sort_keys=True),
            parent_commit=parent_commit,
        )

        self.__class__._inventory_revision = None
        return {
            'ok': True,
            'one_commit': True,
            'commit_oid': commit.oid,
            'commit_url': getattr(commit, 'commit_url', None),
            'request_id': request_id,
            'changed': changed,
            'approved': len(approve_ids),
            'quarantined': len(quarantine_ids),
            'corrected_masks': len(corrected_masks),
            'corrected_pages': len(corrected_pages),
            'approved_pages': len(approve_pages),
            'quarantined_pages': len(quarantine_pages),
            'tiled_pages': len(tiled_pages),
            'training_tiles': sum(tiled_pages.values()),
            'changed_pages': changed_pages,
            'operations': len(operations),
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
            except Exception:
                logger.exception('Duplicate scan could not inspect a training item')
                failures.append({
                    'image_path': item['image_path'],
                    'error': 'Could not inspect this training item.',
                })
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
