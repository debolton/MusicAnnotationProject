#
from __future__ import annotations

import io
import logging
import mimetypes
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response
from PIL import Image, ImageChops, ImageDraw, UnidentifiedImageError

from .models import AtomicReviewBatch, ReleaseRequest
from .storage import (
    AtomicBatchConflict,
    AtomicBatchValidation,
    HFTrainingStore,
    item_id as make_item_id,
)

router = APIRouter(prefix='/api/training-library', tags=['training-library'])
logger = logging.getLogger(__name__)
MAX_PATH_LENGTH = 1_000
MAX_ITEM_ID_LENGTH = 100
MAX_COMPOSITE_PIXELS = 50_000_000
ALLOWED_STATUS_FILTERS = {'all', 'approved', 'needs_review', 'quarantined', 'protected'}


def store() -> HFTrainingStore:
    try:
        return HFTrainingStore()
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail='Training-library storage is unavailable.',
        ) from error


def _safe_repo_path(path: str) -> str:
    clean = str(path).strip().lstrip('/')
    if not clean:
        raise HTTPException(status_code=422, detail='A repository path is required.')
    if len(clean) > MAX_PATH_LENGTH:
        raise HTTPException(status_code=422, detail='Repository path is too long.')
    parts = clean.split('/')
    if '..' in parts or any(part in {'', '.'} for part in parts):
        raise HTTPException(status_code=422, detail='Invalid repository path.')
    return clean


def _content_type(path: str, payload: bytes) -> str:
    guessed, _ = mimetypes.guess_type(path)
    if guessed:
        return guessed
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image_format = (image.format or '').upper()
        return Image.MIME.get(image_format, 'application/octet-stream')
    except Exception:
        return 'application/octet-stream'


def _red_overlay(image_bytes: bytes, mask_bytes: bytes, alpha: float = .48) -> bytes:
    if not 0 <= alpha <= .90:
        raise ValueError('alpha must be between 0.0 and 0.90')
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert('RGB')
        with Image.open(io.BytesIO(mask_bytes)) as source_mask:
            mask = source_mask.convert('L')
    except UnidentifiedImageError as error:
        raise ValueError('The image or mask is not a readable image file.') from error
    if image.size != mask.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    array = np.asarray(image, dtype=np.float32).copy()
    selected = np.asarray(mask) > 0
    red = np.zeros_like(array)
    red[..., 0] = 255.
    array[selected] = array[selected] * (1 - alpha) + red[selected] * alpha
    output = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
    buffer = io.BytesIO()
    output.save(buffer, 'PNG')
    return buffer.getvalue()


def _yolo_label_mask(image_bytes: bytes, label_bytes: bytes) -> bytes:
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            width, height = source.size
    except UnidentifiedImageError as error:
        raise ValueError('The training image is not readable.') from error
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    polygons = 0
    try:
        text = label_bytes.decode('utf-8-sig')
    except UnicodeDecodeError as error:
        raise ValueError('The YOLO label file is not valid UTF-8 text.') from error
    for line_number, raw in enumerate(text.splitlines(), 1):
        values = raw.strip().split()
        if not values or len(values) < 7 or (len(values) - 1) % 2 != 0:
            continue
        try:
            coordinates = [float(value) for value in values[1:]]
        except ValueError as error:
            raise ValueError(f'Invalid numeric value in YOLO label line {line_number}.') from error
        if not all(np.isfinite(coordinates)):
            raise ValueError(f'Non-finite coordinate in YOLO label line {line_number}.')
        if any(value < 0 or value > 1 for value in coordinates):
            raise ValueError(f'Out-of-range normalized coordinate in YOLO label line {line_number}.')
        points = [
            (
                min(width - 1, max(0, round(coordinates[index] * width))),
                min(height - 1, max(0, round(coordinates[index + 1] * height))),
            )
            for index in range(0, len(coordinates), 2)
        ]
        if len(points) >= 3:
            draw.polygon(points, fill=255)
            polygons += 1
    if polygons == 0:
        raise ValueError('The YOLO label contains no segmentation polygons.')
    output = io.BytesIO()
    mask.save(output, 'PNG')
    return output.getvalue()


def _blank_mask_for_image(image_bytes: bytes) -> bytes:
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            size = source.size
    except UnidentifiedImageError as error:
        raise ValueError('The training image is not readable.') from error
    mask = Image.new('L', size, 0)
    output = io.BytesIO()
    mask.save(output, format='PNG')
    return output.getvalue()


def _find_item_by_id(storage: HFTrainingStore, requested_item_id: str) -> dict[str, Any]:
    if not requested_item_id or len(requested_item_id) > MAX_ITEM_ID_LENGTH:
        raise HTTPException(status_code=422, detail='Invalid training item ID.')
    inventory = storage.inventory()
    records = storage.records().get('items', {})
    image_path = next(
        (path for path in inventory.get('images', []) if make_item_id(path) == requested_item_id),
        None,
    )
    record = records.get(requested_item_id, {})
    if not isinstance(record, dict):
        record = {}
    if image_path is None:
        candidate = record.get('image_path')
        if candidate and make_item_id(candidate) == requested_item_id:
            image_path = candidate
    if image_path is None:
        raise HTTPException(status_code=404, detail='Training item not found.')
    pair = inventory.get('pairs', {}).get(image_path, {})
    role = record.get('role', 'train')
    protected = role in {'regression', 'independent'}
    return {
        'id': requested_item_id,
        'image_path': image_path,
        'mask_path': record.get('mask_path') or pair.get('mask_path'),
        'label_path': record.get('label_path') or pair.get('label_path'),
        'sample_id': record.get('sample_id') or pair.get('sample_id'),
        'source_group': record.get('source_group') or pair.get('source_group'),
        'source_group_origin': (
            record.get('source_group_origin') or pair.get('source_group_origin')
        ),
        'manifest_path': record.get('manifest_path') or pair.get('manifest_path'),
        'status': record.get('status', 'protected' if protected else 'needs_review'),
        'role': role,
        'protected': protected,
    }


@router.get('/items')
def items(
    limit: Annotated[int, Query()] = 50,
    status: Annotated[str, Query(max_length=40)] = 'all',
    q: Annotated[str, Query(max_length=300)] = '',
) -> dict[str, Any]:
    if status not in ALLOWED_STATUS_FILTERS:
        raise HTTPException(status_code=422, detail='Invalid status filter.')
    try:
        return store().index(limit=limit, status_filter=status, query=q)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail='Unable to load the training-library index.') from error


@router.get('/source-pages')
def source_pages(
    limit: Annotated[int, Query()] = 50,
    status: Annotated[str, Query(max_length=40)] = 'all',
    q: Annotated[str, Query(max_length=300)] = '',
) -> dict[str, Any]:
    if status not in ALLOWED_STATUS_FILTERS:
        raise HTTPException(status_code=422, detail='Invalid page status filter.')
    try:
        return store().source_pages(limit=limit, status_filter=status, query=q)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail='Unable to load whole-page QA.') from error


@router.get('/source-pages/{page_id}/preview')
def source_page_preview(
    page_id: str,
    view: Annotated[Literal['overlay', 'image', 'mask'], Query()] = 'overlay',
) -> Response:
    storage = store()
    try:
        page = storage.source_page(page_id)
        if not page.get('preview_ready'):
            raise AtomicBatchValidation(
                'Tile coordinates are incomplete; this page cannot be composed safely.'
            )
        tiles = page['items']
        if not tiles:
            raise AtomicBatchValidation('Source page has no training tiles.')

        dimensions = []
        max_x = max_y = 0
        for tile in tiles:
            image_bytes = storage.file_bytes(_safe_repo_path(tile['image_path']))
            with Image.open(io.BytesIO(image_bytes)) as source:
                width, height = source.size
            geometry = tile.get('tile') or {}
            x = int(geometry.get('x', 0) or 0)
            y = int(geometry.get('y', 0) or 0)
            if x < 0 or y < 0:
                raise AtomicBatchValidation('Tile coordinates must not be negative.')
            if len(tiles) > 1 and (
                (geometry.get('width') is not None and int(geometry['width']) != width)
                or (geometry.get('height') is not None and int(geometry['height']) != height)
            ):
                raise AtomicBatchValidation('Manifest tile dimensions do not match the image.')
            if width < 1 or height < 1 or width * height > MAX_COMPOSITE_PIXELS:
                raise AtomicBatchValidation('Tile dimensions exceed the safe composition limit.')
            max_x = max(max_x, x + width)
            max_y = max(max_y, y + height)
            dimensions.append((x, y, width, height))

        if not max_x or not max_y or max_x * max_y > MAX_COMPOSITE_PIXELS:
            raise AtomicBatchValidation('Composed source page dimensions exceed the safe limit.')
        page_image = Image.new('RGB', (max_x, max_y))
        page_mask = Image.new('L', (max_x, max_y), 0)
        for tile, (x, y, width, height) in zip(tiles, dimensions):
            image_bytes = storage.file_bytes(_safe_repo_path(tile['image_path']))
            with Image.open(io.BytesIO(image_bytes)) as source:
                image = source.convert('RGB')
            page_image.paste(image, (x, y))
            if tile.get('mask_path'):
                raw_mask = storage.file_bytes(_safe_repo_path(tile['mask_path']))
                with Image.open(io.BytesIO(raw_mask)) as source_mask:
                    mask = source_mask.convert('L')
                if mask.size != (width, height):
                    mask = mask.resize((width, height), Image.Resampling.NEAREST)
            elif tile.get('label_path'):
                raw_label = storage.file_bytes(_safe_repo_path(tile['label_path']))
                try:
                    mask_bytes = _yolo_label_mask(image_bytes, raw_label)
                    with Image.open(io.BytesIO(mask_bytes)) as source_mask:
                        mask = source_mask.convert('L')
                except ValueError as error:
                    if str(error) != 'The YOLO label contains no segmentation polygons.':
                        raise
                    mask = Image.new('L', (width, height), 0)
            else:
                mask = Image.new('L', (width, height), 0)
            mask = mask.point(lambda value: 255 if value > 0 else 0)
            bounds = (x, y, x + mask.width, y + mask.height)
            page_mask.paste(ImageChops.lighter(page_mask.crop(bounds), mask), (x, y))

        output = io.BytesIO()
        page_image.save(output, format='PNG')
        mask_output = io.BytesIO()
        page_mask.save(mask_output, format='PNG')
        composed_image = output.getvalue()
        composed_mask = mask_output.getvalue()
        if view == 'overlay':
            content = _red_overlay(composed_image, composed_mask, .48)
        elif view == 'image':
            content = composed_image
        else:
            content = composed_mask
    except AtomicBatchValidation as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=409, detail='Unable to compose the whole-page preview.') from error
    return Response(
        content=content,
        media_type='image/png',
        headers={
            'Cache-Control': 'no-store',
            'X-Content-Type-Options': 'nosniff',
            'X-Page-Width': str(max_x),
            'X-Page-Height': str(max_y),
            'X-Page-Tiles': str(len(tiles)),
            **({'X-Mask-Source': 'page_mask'} if view == 'mask' else {}),
        },
    )


@router.get('/file')
def repository_file(
    path: Annotated[str, Query(min_length=1, max_length=MAX_PATH_LENGTH)],
    revision: Annotated[str | None, Query(max_length=100)] = None,
) -> Response:
    del revision
    safe = _safe_repo_path(path)
    try:
        payload = store().file_bytes(safe)
    except Exception as error:
        raise HTTPException(status_code=404, detail='Repository file not found.') from error
    return Response(
        content=payload,
        media_type=_content_type(safe, payload),
        headers={
            'Cache-Control': 'private, max-age=31536000, immutable',
            'X-Content-Type-Options': 'nosniff',
        },
    )


@router.get('/items/{item_id}/mask-preview')
def mask_preview(
    item_id: str,
    revision: Annotated[str | None, Query(max_length=100)] = None,
) -> Response:
    del revision
    storage = store()
    item = _find_item_by_id(storage, item_id)
    mask_source = 'blank'
    try:
        image_bytes = storage.file_bytes(_safe_repo_path(item['image_path']))
        if item.get('mask_path'):
            raw = storage.file_bytes(_safe_repo_path(item['mask_path']))
            with Image.open(io.BytesIO(raw)) as source:
                mask = source.convert('L')
            with Image.open(io.BytesIO(image_bytes)) as source_image:
                size = source_image.size
            if mask.size != size:
                mask = mask.resize(size, Image.Resampling.NEAREST)
            mask = mask.point(lambda value: 255 if value > 0 else 0, mode='L')
            buffer = io.BytesIO()
            mask.save(buffer, format='PNG')
            output = buffer.getvalue()
            mask_source = 'raster_mask'
        elif item.get('label_path'):
            label_bytes = storage.file_bytes(_safe_repo_path(item['label_path']))
            try:
                output = _yolo_label_mask(image_bytes, label_bytes)
                mask_source = 'yolo_label'
            except ValueError as error:
                if str(error) == 'The YOLO label contains no segmentation polygons.':
                    output = _blank_mask_for_image(image_bytes)
                    mask_source = 'blank'
                else:
                    raise
        else:
            output = _blank_mask_for_image(image_bytes)
            mask_source = 'blank'
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=409, detail='Unable to create the mask preview.') from error
    return Response(
        content=output,
        media_type='image/png',
        headers={
            'Cache-Control': 'private, max-age=31536000, immutable',
            'X-Content-Type-Options': 'nosniff',
            'X-Mask-Source': mask_source,
        },
    )


@router.get('/items/{item_id}/annotated-preview')
def annotated_preview(
    item_id: str,
    alpha: Annotated[float, Query(ge=0, le=.90)] = .48,
    revision: Annotated[str | None, Query(max_length=100)] = None,
) -> Response:
    del revision
    storage = store()
    item = _find_item_by_id(storage, item_id)
    try:
        image_bytes = storage.file_bytes(_safe_repo_path(item['image_path']))
        if item.get('mask_path'):
            mask_bytes = storage.file_bytes(_safe_repo_path(item['mask_path']))
        elif item.get('label_path'):
            label_bytes = storage.file_bytes(_safe_repo_path(item['label_path']))
            try:
                mask_bytes = _yolo_label_mask(image_bytes, label_bytes)
            except ValueError as error:
                if str(error) == 'The YOLO label contains no segmentation polygons.':
                    mask_bytes = _blank_mask_for_image(image_bytes)
                else:
                    raise
        else:
            raise HTTPException(
                status_code=404,
                detail='No raster mask or YOLO segmentation label is recorded for this item.',
            )
        output = _red_overlay(image_bytes, mask_bytes, alpha)
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=409, detail='Unable to create the annotated preview.') from error
    return Response(
        content=output,
        media_type='image/png',
        headers={
            'Cache-Control': 'private, max-age=31536000, immutable',
            'X-Content-Type-Options': 'nosniff',
        },
    )


@router.post('/save')
def save_atomic_batch(body: AtomicReviewBatch) -> dict[str, Any]:
    try:
        batch_args = dict(
            approve_ids=body.approve_ids,
            quarantine_ids=body.quarantine_ids,
            approve_pages=body.approve_pages,
            quarantine_pages=body.quarantine_pages,
            corrected_masks=[item.model_dump() for item in body.corrected_masks],
            expected_revision=body.expected_revision,
            note=body.note,
            request_id=body.request_id,
        )
        if body.corrected_pages:
            batch_args['corrected_pages'] = [
                item.model_dump() for item in body.corrected_pages
            ]
        result = store().save_review_batch_atomic(**batch_args)
    except AtomicBatchConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except AtomicBatchValidation as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail='Hugging Face commit failed. No successful atomic batch commit was confirmed.',
        ) from error
    if result.get('one_commit') is not True or not result.get('commit_oid'):
        raise HTTPException(status_code=502, detail='Storage did not confirm one-commit save semantics.')
    return result


@router.get('/source-groups/preflight')
def source_group_repair_preflight() -> dict[str, Any]:
    """Read-only API GET preview of the page-number repair."""
    try:
        return store().source_group_repair_preflight()
    except Exception as error:
        logger.exception('Source-group preflight failed')
        raise HTTPException(
            status_code=502,
            detail='Source-group preflight failed.',
        ) from error


@router.post('/source-groups/repair')
def repair_source_groups(
    expected_revision: Annotated[str, Query(min_length=8, max_length=100)],
    request_id: Annotated[str, Query(min_length=8, max_length=200)],
) -> dict[str, Any]:
    """Apply the exact GET proposal atomically after revision confirmation."""
    try:
        result = store().repair_source_groups_atomic(
            expected_revision=expected_revision,
            request_id=request_id,
        )
    except AtomicBatchConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except AtomicBatchValidation as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception('Source-group repair failed')
        raise HTTPException(
            status_code=502,
            detail='Source-group repair failed.',
        ) from error
    if result.get('one_commit') is not True or not result.get('commit_oid'):
        raise HTTPException(
            status_code=502,
            detail='Storage did not confirm one-commit repair semantics.',
        )
    return result



@router.post('/duplicates/scan')
def duplicates(limit: Annotated[int, Query()] = 250) -> dict[str, Any]:
    try:
        return store().duplicate_scan(limit=limit)
    except ValueError as error:
        logger.exception('Duplicate scan request was rejected')
        raise HTTPException(status_code=422, detail='Invalid duplicate scan request.') from error
    except Exception as error:
        raise HTTPException(status_code=502, detail='Duplicate scanning failed.') from error


@router.post('/releases')
def release(body: ReleaseRequest) -> None:
    del body
    raise HTTPException(
        status_code=501,
        detail=(
            'Wire this endpoint to the existing immutable dataset builder. '
            'Do not build a release from only the currently visible items and '
            'do not mutate a prior release.'
        ),
    )


