"""Read-only Doyen YOLO vs difference-mask benchmark for paired-scan HF app.

Mount via: from .paired_scan_yolo_benchmark import router as benchmark_router
         app.include_router(benchmark_router)
Set PAIR_SCAN_YOLO_CHECKPOINT to a trusted local HF path to a YOLO *segmentation* .pt.
Requires ultralytics, opencv-python-headless, numpy, botocore.
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
import re
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from . import paired_scan_ingestion as psi
from .. import yolo as existing_yolo

router = APIRouter(prefix='/api/paired-scan-ingestion', tags=['paired-scan-benchmark'])
_LOCK = threading.RLock()
_TILE = 1024
_OVERLAP = 192
_MIN_REGION = 8


def _hash(b):
    return hashlib.sha256(b).hexdigest()


def _get(path):
    return psi.read_obj(path)


def _optional(path):
    try:
        return _get(path)
    except HTTPException as exc:
        if exc.status_code == 404:
            return None
        raise


def _decode(data, name):
    if data is None:
        raise HTTPException(409, f'Missing {name}')
    arr = psi.grayscale(data)
    return arr


def _regions(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return int(sum(stats[i, cv2.CC_STAT_AREA] >= _MIN_REGION for i in range(1, n)))


def _score(pred, truth):
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    return {
        'true_positive_pixels': tp,
        'false_positive_pixels_to_erase': fp,
        'false_negative_pixels_to_add': fn,
        'xor_pixels_to_correct': fp + fn,
        'false_positive_regions_8connected_min8': _regions(pred & ~truth),
        'false_negative_regions_8connected_min8': _regions(~pred & truth),
        'precision': tp / (tp + fp) if tp + fp else (1.0 if not truth.any() else 0.0),
        'recall': tp / (tp + fn) if tp + fn else 1.0,
        'dice': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        'iou': tp / (tp + fp + fn) if tp + fp + fn else 1.0,
    }


def _overlay(image, predicted, truth):
    # BGR: green=correct positive, red=FP/erase, amber=FN/add.
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    tint = base.copy()
    tint[predicted & truth] = (60, 175, 60)
    tint[predicted & ~truth] = (50, 50, 230)
    tint[~predicted & truth] = (0, 190, 255)
    return cv2.addWeighted(base, .55, tint, .45, 0)


def _candidate(batch_id, page, record, shape):
    version = record.get('candidate_version')
    if not version or not re.fullmatch(r'[a-f0-9]{16}', str(version)):
        raise HTTPException(409, f'{page}: original candidate version missing')
    path = psi.page_path(batch_id, page, f'candidate_versions/{version}/candidate_mask.png')
    data = _get(path)
    image = _decode(data, f'{page} original candidate')
    if image.shape != shape:
        raise HTTPException(409, f'{page}: candidate dimensions mismatch')
    expected = record.get('candidate_mask_sha256') or (record.get('candidate') or {}).get('sha256')
    if expected and _hash(data) != expected:
        raise HTTPException(409, f'{page}: original candidate hash mismatch')
    return image > 127, data, version


def _reviewed(batch_id, page, record, shape):
    if record.get('status') != 'REVIEWED' or not (record.get('review') or {}).get('approved'):
        raise HTTPException(409, f'{page}: authoritative mask is not approved')
    data = _get(psi.page_path(batch_id, page, 'authoritative_mask.png'))
    revision = record.get('mask_revision') or {}
    if not revision.get('sha256') or _hash(data) != revision['sha256'] or _hash(data) != record['review'].get('mask_sha256'):
        raise HTTPException(409, f'{page}: approved mask hash mismatch')
    image = _decode(data, f'{page} approved mask')
    if image.shape != shape:
        raise HTTPException(409, f'{page}: approved mask dimensions mismatch')
    return image > 127, data


def _checkpoint():
    raw = os.getenv('PAIR_SCAN_YOLO_CHECKPOINT', '/code/frozen/yolo_detector/best.pt').strip()
    if not raw:
        raise HTTPException(503, 'Set PAIR_SCAN_YOLO_CHECKPOINT to an existing trusted HF checkpoint path')
    path = Path(raw).resolve()
    if not path.is_file() or path.suffix.lower() != '.pt':
        raise HTTPException(503, 'Configured YOLO checkpoint not found or not a .pt file')
    return path


@router.get('/batches/{batch_id}/benchmark/yolo-vs-difference')
def benchmark_yolo_vs_difference(batch_id: str):
    """Return a ZIP; no S3 writes, no manifest changes, no retraining."""
    # Match the deployed YOLO path, not a new benchmark-specific tiling regime.
    conf, imgsz = existing_yolo.CONF, existing_yolo.TILE
    checkpoint = _checkpoint()
    with _LOCK:
        manifest, _ = psi.load_manifest(batch_id)
        pages = sorted(manifest['pages'].items())
        if not pages or len(pages) > 20:
            raise HTTPException(409, 'Benchmark accepts 1 to 20 reviewed pages')
        # Preflight every page before loading the model.
        inputs = []
        for page, record in pages:
            observed_bytes = _get(psi.page_path(batch_id, page, 'returned_aligned.png'))
            observed = _decode(observed_bytes, f'{page} aligned observed')
            truth, truth_bytes = _reviewed(batch_id, page, record, observed.shape)
            difference, difference_bytes, version = _candidate(batch_id, page, record, observed.shape)
            inputs.append((page, observed, observed_bytes, truth, truth_bytes,
                           difference, difference_bytes, version))
        try:
            from ultralytics import YOLO
            model = YOLO(str(checkpoint))
            if getattr(model, 'task', None) != 'segment':
                raise HTTPException(409, 'Checkpoint is not a YOLO segmentation model')
        except ImportError as exc:
            raise HTTPException(503, 'ultralytics is not installed in this Space') from exc
        # Loading .pt uses pickle internally: only use your trusted checkpoint.
        rows = []
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as z:
            for page, observed, obs_bytes, truth, truth_bytes, difference, diff_bytes, version in inputs:
                predicted = existing_yolo.confidence_map(observed, model) >= existing_yolo.CONF
                for name, mask in [('difference', difference), ('yolo', predicted)]:
                    score = _score(mask, truth)
                    rows.append({'page': page, 'generator': name, **score})
                    ok, png_bytes = cv2.imencode('.png', mask.astype(np.uint8) * 255)
                    if not ok:
                        raise HTTPException(500, 'Unable to encode mask')
                    z.writestr(f'{page}/{name}_draft.png', png_bytes.tobytes())
                    ok, overlay = cv2.imencode('.png', _overlay(observed, mask, truth))
                    if not ok:
                        raise HTTPException(500, 'Unable to encode overlay')
                    z.writestr(f'{page}/{name}_errors.png', overlay.tobytes())
                z.writestr(f'{page}/aligned_observed.png', obs_bytes)
                z.writestr(f'{page}/approved_reference.png', truth_bytes)
                z.writestr(f'{page}/original_difference_draft.png', diff_bytes)
            fields = list(rows[0])
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=fields)
            writer.writeheader(); writer.writerows(rows)
            z.writestr('results_by_page.csv', buf.getvalue())
            pooled = {}
            for generator in ('difference', 'yolo'):
                subset = [r for r in rows if r['generator'] == generator]
                tp = sum(r['true_positive_pixels'] for r in subset)
                fp = sum(r['false_positive_pixels_to_erase'] for r in subset)
                fn = sum(r['false_negative_pixels_to_add'] for r in subset)
                pooled[generator] = {
                    'true_positive_pixels': tp, 'false_positive_pixels_to_erase': fp,
                    'false_negative_pixels_to_add': fn, 'xor_pixels_to_correct': fp + fn,
                    'false_positive_regions': sum(r['false_positive_regions_8connected_min8'] for r in subset),
                    'false_negative_regions': sum(r['false_negative_regions_8connected_min8'] for r in subset),
                    'precision': tp/(tp+fp) if tp+fp else None,
                    'recall': tp/(tp+fn) if tp+fn else None,
                    'dice': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                }
            report = {
                'batch_id': batch_id, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'pages': len(inputs), 'read_only': True, 'model_checkpoint_sha256': _hash(checkpoint.read_bytes()),
                'model_path_label': checkpoint.name, 'confidence': conf, 'imgsz': imgsz,
                'tile': existing_yolo.TILE, 'stride': existing_yolo.STRIDE, 'device': 'cpu', 'retina_masks': True,
                'inference_implementation': 'existing yolo.confidence_map',
                'candidate_versions': {row[0]: row[-1] for row in inputs},
                'pooled': pooled,
                'interpretation': 'Pixel/region correction burden proxy, NOT measured editing time. Approved masks are operational references, not guaranteed perfect truth.',
                'warning': 'Inference reuses the supplied HF yolo.py. Notebook 06 equivalence requires an independent replay check.'
            }
            z.writestr('summary.json', json.dumps(report, indent=2))
            z.writestr('README.txt', 'Read-only benchmark. Red = false positive (erase), amber = missed annotation (add), green = correct proposed annotation.\nNo training, approval, S3, or batch mutation. Pixel/region counts are proxies, not measured editing time.\n')
        return Response(output.getvalue(), media_type='application/zip', headers={
            'Content-Disposition': f'attachment; filename="paired_scan_yolo_benchmark_{batch_id}.zip"',
            'Cache-Control': 'no-store'
        })
