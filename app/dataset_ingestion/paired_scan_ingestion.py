"""S3-native paired scan ingestion with versioned YOLO draft annotation masks.

YOLO drafts are provisional. Only human-approved masks become authoritative.
"""
from __future__ import annotations
import base64
import json
import os
import re
import threading
from pathlib import Path
from typing import Annotated
from uuid import uuid4

import cv2
import numpy as np
from botocore.exceptions import ClientError
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from . import storage as store
from app.pdf_upload import iter_pdf_pages, pdf_page_count
# Registration is inlined below from paired_scan_registration_fix.py



# Canonical registration helper, source: paired_scan_registration_fix.py
def _ink(im):
    return cv2.adaptiveThreshold(im, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 41, 15) > 0

def _agreement(clean, aligned, valid):
    # Symmetric distance of printed-ink-like pixels; annotations are outliers.
    a = _ink(clean) & valid
    b = _ink(aligned) & valid
    if min(a.sum(), b.sum()) < 1000:
        raise ValueError('Too little overlapping printed content')
    da = cv2.distanceTransform((~a).astype('uint8'), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype('uint8'), cv2.DIST_L2, 5)
    # Exclude a 30 px outer frame, which is susceptible to crop boundaries.
    interior = valid.copy()
    interior[:30] = False; interior[-30:] = False
    interior[:, :30] = False; interior[:, -30:] = False
    aa = a & interior; bb = b & interior
    return {'median_ink_distance_px': float(np.median(np.r_[da[bb], db[aa]])),
            'p90_ink_distance_px': float(np.percentile(np.r_[da[bb], db[aa]], 90)),
            'ink_overlap_within_2px': float(((da[bb] <= 2).sum() + (db[aa] <= 2).sum()) /
                                           max(int(bb.sum()+aa.sum()), 1))}

def aligned_pair(clean, returned):
    if clean.ndim != 2 or returned.ndim != 2:
        raise ValueError('Grayscale images required')
    cs = min(1.0, REG['max_feature_dimension'] / max(clean.shape))
    rs = min(1.0, REG['max_feature_dimension'] / max(returned.shape))
    c = cv2.resize(clean, None, fx=cs, fy=cs, interpolation=cv2.INTER_AREA)
    r = cv2.resize(returned, None, fx=rs, fy=rs, interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(2.0, (8,8))
    sift = cv2.SIFT_create(nfeatures=REG['sift_features'], contrastThreshold=.015, edgeThreshold=15)
    rk, rd = sift.detectAndCompute(clahe.apply(r), None)
    ck, cd = sift.detectAndCompute(clahe.apply(c), None)
    if rd is None or cd is None: raise ValueError('Missing SIFT descriptors')
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=120))
    good = [m for pair in matcher.knnMatch(rd, cd, k=2) if len(pair)==2
            for m,n in [pair] if m.distance < REG['ratio_test']*n.distance]
    if len(good) < REG['minimum_matches']: raise ValueError('Insufficient feature matches')
    src = np.float32([rk[m.queryIdx].pt for m in good]) / rs
    dst = np.float32([ck[m.trainIdx].pt for m in good]) / cs
    H, inlier = cv2.findHomography(src,dst,cv2.RANSAC,REG['ransac_threshold'],maxIters=15000,confidence=.999)
    if H is None or inlier is None or not np.isfinite(H).all(): raise ValueError('Homography failed')
    count = int(inlier.sum()); pct = 100*count/len(good)
    if count < REG['minimum_inliers'] or pct < REG['minimum_inlier_percentage']:
        raise ValueError(f'RANSAC support insufficient: {count} / {len(good)}')
    # Check spatial coverage: feature consensus in multiple page quadrants.
    xy = dst[inlier.ravel()>0]
    quadrants = set(zip((xy[:,0] >= clean.shape[1]/2).astype(int),
                        (xy[:,1] >= clean.shape[0]/2).astype(int)))
    if len(quadrants) < 3: raise ValueError('Inliers concentrated in too few page quadrants')
    # Reject flipped, degenerate, and extreme transformations; do not constrain legitimate scan DPI scale.
    corners = np.float32([[[0,0]],[[returned.shape[1]-1,0]],
                          [[returned.shape[1]-1,returned.shape[0]-1]],[[0,returned.shape[0]-1]]])
    mapped = cv2.perspectiveTransform(corners,H).reshape(-1,2)
    if not np.isfinite(mapped).all() or cv2.contourArea(mapped.astype(np.float32),oriented=True) <= 0:
        raise ValueError('Degenerate or flipped transform')
    aligned = cv2.warpPerspective(returned,H,(clean.shape[1],clean.shape[0]),
                                  flags=cv2.INTER_CUBIC,borderValue=255)
    valid = cv2.warpPerspective(np.full(returned.shape,255,np.uint8),H,
                                (clean.shape[1],clean.shape[0]),flags=cv2.INTER_NEAREST)>0
    if aligned.shape != clean.shape: raise AssertionError('Warp output shape mismatch')
    # Explicitly diagnostic, not a calibrated production safety gate.
    agreement = _agreement(clean,aligned,valid)
    diag = {'matches':len(good),'inliers':count,'inlier_percentage':round(pct,2),
            'inlier_quadrants':len(quadrants),'valid_coverage':float(valid.mean()),
            'agreement':agreement,'registration_settings':REG,
            'automatic_gate':'REVIEW',
            'reason':'Residual agreement thresholds not independently calibrated; manual review required'}
    return aligned,H,diag

router = APIRouter(prefix='/api/paired-scan-ingestion', tags=['paired-scan-ingestion'])
GUARD = threading.RLock()
MAX_FILE = 35 * 1024 * 1024
MAX_PAGES = 100
MAX_PIXELS = 28_000_000
ALLOWED = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
INTENDED_USES = {
    'model_training',
    'pprint_final_cnn',
    'pprint_calibration',
    'pprint_threshold',
    'pprint_comparison',
}
PREFIX = 'paired_scan_evidence/v1'
REG = {'max_feature_dimension': 1800, 'sift_features': 6000,
       'ratio_test': .75, 'ransac_threshold': 3.0,
       'minimum_matches': 20, 'minimum_inliers': 18,
       'minimum_inlier_percentage': 55.0}
TILED_REG = {'rows': 4, 'columns': 3, 'overlap': .15, 'sift_features': 9000}


def tiled_alignment(clean, returned):
    """Propose one global homography from matches constrained to overlapping tiles."""
    if clean.ndim != 2 or returned.ndim != 2:
        raise ValueError('Grayscale images required')
    h, w = clean.shape
    rh, rw = returned.shape
    factor = min(1.0, REG['max_feature_dimension'] / max(h, w))
    width, height = max(1, round(w * factor)), max(1, round(h * factor))
    clahe = cv2.createCLAHE(2.0, (8, 8))
    sift = cv2.SIFT_create(nfeatures=TILED_REG['sift_features'], contrastThreshold=.015, edgeThreshold=15)
    clean_small = cv2.resize(clean, (width, height), interpolation=cv2.INTER_LINEAR)
    returned_small = cv2.resize(returned, (width, height), interpolation=cv2.INTER_LINEAR)
    ck, cd = sift.detectAndCompute(clahe.apply(clean_small), None)
    rk, rd = sift.detectAndCompute(clahe.apply(returned_small), None)
    if cd is None or rd is None or len(ck) < 2 or len(rk) < 2:
        raise ValueError('Missing tiled SIFT descriptors')
    cp = np.float32([point.pt for point in ck])
    rp = np.float32([point.pt for point in rk])
    matches = {}
    matcher = cv2.BFMatcher()
    rows, cols, overlap = TILED_REG['rows'], TILED_REG['columns'], TILED_REG['overlap']
    for y in range(rows):
        for x in range(cols):
            x0, x1 = (x - overlap) * width / cols, (x + 1 + overlap) * width / cols
            y0, y1 = (y - overlap) * height / rows, (y + 1 + overlap) * height / rows
            ci = np.flatnonzero((cp[:, 0] >= x0) & (cp[:, 0] < x1) & (cp[:, 1] >= y0) & (cp[:, 1] < y1))
            ri = np.flatnonzero((rp[:, 0] >= x0) & (rp[:, 0] < x1) & (rp[:, 1] >= y0) & (rp[:, 1] < y1))
            if len(ci) < 2 or len(ri) < 2:
                continue
            for pair in matcher.knnMatch(rd[ri], cd[ci], k=2):
                if len(pair) != 2 or pair[0].distance >= REG['ratio_test'] * pair[1].distance:
                    continue
                match = pair[0]
                source, target = int(ri[match.queryIdx]), int(ci[match.trainIdx])
                if source not in matches or match.distance < matches[source][1]:
                    matches[source] = (target, match.distance)
    unique = []
    targets = set()
    for source, (target, distance) in sorted(matches.items(), key=lambda item: (item[1][1], item[0])):
        if target not in targets:
            unique.append((source, target))
            targets.add(target)
    if len(unique) < REG['minimum_matches']:
        raise ValueError('Insufficient tiled feature matches')
    src = np.float32([rk[source].pt for source, _ in unique])
    dst = np.float32([ck[target].pt for _, target in unique])
    matrix, inlier = cv2.findHomography(src, dst, cv2.RANSAC, REG['ransac_threshold'] * factor,
                                         maxIters=15000, confidence=.999)
    if matrix is None or inlier is None or not np.isfinite(matrix).all():
        raise ValueError('Tiled homography failed')
    count = int(inlier.sum())
    percentage = 100 * count / len(unique)
    if count < REG['minimum_inliers'] or percentage < REG['minimum_inlier_percentage']:
        raise ValueError(f'Tiled RANSAC support insufficient: {count} / {len(unique)}')
    points = dst[inlier.ravel() > 0]
    quadrants = set(zip((points[:, 0] >= width / 2).astype(int),
                        (points[:, 1] >= height / 2).astype(int)))
    if len(quadrants) < 3:
        raise ValueError('Tiled inliers concentrated in too few page quadrants')
    homography = np.diag([w / width, h / height, 1.0]) @ matrix @ np.diag([width / rw, height / rh, 1.0])
    corners = np.float32([[[0, 0]], [[rw - 1, 0]], [[rw - 1, rh - 1]], [[0, rh - 1]]])
    mapped = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    if not np.isfinite(mapped).all() or cv2.contourArea(mapped.astype(np.float32), oriented=True) <= 0:
        raise ValueError('Degenerate or flipped tiled transform')
    aligned = cv2.warpPerspective(returned, homography, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    valid = cv2.warpPerspective(np.full(returned.shape, 255, np.uint8), homography, (w, h),
                                flags=cv2.INTER_NEAREST) > 0
    coverage = float(valid.mean())
    if coverage < .5:
        raise ValueError('Less than 50% page overlap')
    agreement = _agreement(clean, aligned, valid)
    if not all(np.isfinite(value) for value in agreement.values()):
        raise ValueError('Invalid tiled registration agreement')
    diagnostics = {'method': 'tiled', 'matches': len(unique), 'inliers': count,
                   'inlier_percentage': round(percentage, 2), 'inlier_quadrants': len(quadrants),
                   'overlap_fraction': coverage, 'agreement': agreement,
                   'registration_settings': dict(REG), 'tiled_settings': dict(TILED_REG),
                   'gate': 'HUMAN_REVIEW_ONLY'}
    return homography, aligned, diagnostics

# Provisional settings. Override with the three original Notebook 01 config values.
YOLO_MODEL_PATH = Path(os.getenv('PAIRED_SCAN_YOLO_MODEL', str(Path(__file__).resolve().parents[2] / 'frozen/yolo_detector/best.pt')))
YOLO_CONF = float(os.getenv('PAIRED_SCAN_YOLO_CONF', '0.20'))
if not 0 < YOLO_CONF < 1:
    raise RuntimeError('Invalid YOLO draft confidence threshold')
MASK_VERSION = 'frozen-yolo-tiled-v1'
AM = {'confidence_threshold': YOLO_CONF, 'tile': 640, 'stride': 320}
_yolo_model = None

def yolo_model():
    global _yolo_model
    if not YOLO_MODEL_PATH.is_file():
        raise RuntimeError(f'Frozen YOLO checkpoint not found: {YOLO_MODEL_PATH}')
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO(str(YOLO_MODEL_PATH))
    return _yolo_model

def model_identity():
    if not YOLO_MODEL_PATH.is_file():
        raise RuntimeError(f'Frozen YOLO checkpoint not found: {YOLO_MODEL_PATH}')
    return digest(YOLO_MODEL_PATH.read_bytes())

from app.common import sha256_bytes as digest, utc_now as utc


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def ident(value: str) -> str:
    if not re.fullmatch(r'[a-f0-9]{32}', value):
        raise HTTPException(400, 'Invalid batch identifier')
    return value


def validate_intended_use(value: str) -> str:
    value = str(value or '').strip()
    if value not in INTENDED_USES:
        raise HTTPException(422, 'Select a valid intended use')
    return value


def filename_stem(name: str) -> str:
    name = Path(name.replace('\\', '/')).name
    if Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(400, f'Unsupported image type: {name}')
    stem = Path(name).stem.strip()
    return safe_key(stem)


def safe_key(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_. -]{0,100}', value) or value in ('.', '..'):
        raise HTTPException(400, 'Invalid page identity')
    return value


def grayscale(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(422, 'Empty image')
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None or a.ndim != 2 or a.size > MAX_PIXELS or min(a.shape) < 100:
        raise HTTPException(422, 'Unreadable, oversized or undersized image')
    return a


def png(image: np.ndarray) -> bytes:
    ok, data = cv2.imencode('.png', image)
    if not ok:
        raise HTTPException(500, 'Unable to encode image')
    return data.tobytes()


def _ink(im):
    return cv2.adaptiveThreshold(im, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 41, 15) > 0


def _agreement(clean, aligned, valid):
    # Symmetric distance of printed-ink-like pixels; annotations are outliers.
    a = _ink(clean) & valid
    b = _ink(aligned) & valid
    if min(a.sum(), b.sum()) < 1000:
        raise ValueError('Too little overlapping printed content')
    da = cv2.distanceTransform((~a).astype('uint8'), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype('uint8'), cv2.DIST_L2, 5)
    # Exclude a 30 px outer frame, which is susceptible to crop boundaries.
    interior = valid.copy()
    interior[:30] = False; interior[-30:] = False
    interior[:, :30] = False; interior[:, -30:] = False
    aa = a & interior; bb = b & interior
    return {'median_ink_distance_px': float(np.median(np.r_[da[bb], db[aa]])),
            'p90_ink_distance_px': float(np.percentile(np.r_[da[bb], db[aa]], 90)),
            'ink_overlap_within_2px': float(((da[bb] <= 2).sum() + (db[aa] <= 2).sum()) /
                                           max(int(bb.sum()+aa.sum()), 1))}


def candidate_mask(clean: np.ndarray, aligned: np.ndarray):
    """YOLO draft on the aligned annotated scan. Clean is NOT a detector input."""
    if clean.shape != aligned.shape:
        raise ValueError('Registered pair dimensions differ')
    from .. import yolo
    conf = yolo.confidence_map(aligned, yolo_model())
    if conf.shape != aligned.shape or not np.isfinite(conf).all():
        raise RuntimeError('YOLO confidence output invalid')
    if not np.logical_and(conf >= 0, conf <= 1).all():
        raise RuntimeError('YOLO confidence outside [0,1]')
    mask = np.where(conf >= YOLO_CONF, 255, 0).astype(np.uint8)
    strength = np.rint(np.clip(conf,0,1)*255).astype(np.uint8)
    return strength, mask

def review_preview(clean: np.ndarray, aligned: np.ndarray, mask: np.ndarray):
    rgb = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    rgb[mask > 0] = (60, 80, 225)
    return cv2.addWeighted(cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR), .55, rgb, .45, 0)


class RegistrationDecision(BaseModel):
    accepted: bool
    notes: str = Field(default='', max_length=2000)

class Review(BaseModel):
    approved: bool
    notes: str = Field(min_length=5, max_length=2000)


class Prepare(BaseModel):
    expected_pages: list[str]


class Publish(BaseModel):
    lock_id: str


def object_path(batch_id, relative):
    return f'{PREFIX}/batches/{ident(batch_id)}/{relative}'


def page_path(batch_id, page, filename):
    return object_path(batch_id, f'pages/{safe_key(page)}/{filename}')


def read_obj(path):
    try:
        return store.get_bytes(path)
    except ClientError as exc:
        if exc.response.get('Error', {}).get('Code') in ('NoSuchKey', '404', 'NotFound'):
            raise HTTPException(404, 'Object not found') from exc
        raise HTTPException(503, 'Object storage read failed') from exc


def write_obj(path, data, *, if_none=False, etag=None):
    args = {'Bucket': store.settings.bucket, 'Key': store.key(path), 'Body': data,
            'Metadata': {'sha256': digest(data)}}
    if if_none:
        args['IfNoneMatch'] = '*'
    if etag is not None:
        args['IfMatch'] = etag
    try:
        return store.client().put_object(**args)
    except ClientError as exc:
        if exc.response.get('ResponseMetadata', {}).get('HTTPStatusCode') == 412:
            raise HTTPException(409, 'Concurrent update or existing immutable object') from exc
        raise HTTPException(503, 'Object storage write failed') from exc


def write_verified(path, data, **kwargs):
    write_obj(path, data, **kwargs)
    if digest(read_obj(path)) != digest(data):
        raise HTTPException(503, 'S3 verification failed')


def load_manifest(batch_id):
    path = object_path(batch_id, 'manifest.json')
    try:
        response = store.client().get_object(Bucket=store.settings.bucket, Key=store.key(path))
        return json.loads(response['Body'].read()), response['ETag']
    except ClientError as exc:
        if exc.response.get('Error', {}).get('Code') in ('NoSuchKey', '404', 'NotFound'):
            raise HTTPException(404, 'Batch not found') from exc
        raise HTTPException(503, 'Manifest read failed') from exc


def save_manifest(batch_id, record, etag):
    write_verified(object_path(batch_id, 'manifest.json'), canonical(record), etag=etag)


def page_record(m, page):
    record = m['pages'].get(safe_key(page))
    if record is None:
        raise HTTPException(404, 'Page not found')
    return record


def candidate_outputs(batch_id, page, clean, aligned, record):
    """Write versioned candidates; do not touch authoritative mask or approvals."""
    strength, mask = candidate_mask(clean, aligned)
    settings = {'algorithm': MASK_VERSION, 'settings': AM, 'model_sha256': model_identity(),
                'clean_sha256': digest(png(clean)), 'aligned_sha256': digest(png(aligned))}
    version = digest(canonical(settings))[:16]
    base = f'candidate_versions/{version}'
    objects = {'candidate_mask.png': png(mask), 'strength.png': png(strength),
               'overlay.png': png(review_preview(clean, aligned, mask)),
               'candidate_diagnostics.json': canonical({**settings,
                   'candidate_pixels': int(np.count_nonzero(mask)),
                   'strength_nonzero_pixels': int(np.count_nonzero(strength)),
                   'created_utc': utc()})}
    # Preserve original candidate files for an existing batch. New versions are immutable.
    for filename, data in objects.items():
        path = page_path(batch_id, page, f'{base}/{filename}')
        try:
            old = read_obj(path)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            write_verified(path, data, if_none=True)
        else:
            if filename != 'candidate_diagnostics.json' and old != data:
                raise HTTPException(409, 'Candidate version hash conflict')
    record['candidate_version'] = version
    record['candidate_algorithm'] = MASK_VERSION
    record['candidate_settings'] = dict(AM)
    return version


async def uploaded_pages(uploads):
    """Expand uploaded PDFs into pages, preserving source identity and order."""
    if not uploads or len(uploads) > MAX_PAGES:
        raise HTTPException(422, 'Each set must contain 1 to 100 pages')
    pages = []
    for upload in uploads:
        name = Path((upload.filename or '').replace('\\', '/')).name
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED | {'.pdf'}:
            raise HTTPException(400, f'Unsupported file type: {name}')
        data = await upload.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            raise HTTPException(413, 'File exceeds 35 MB')
        if suffix == '.pdf':
            count = pdf_page_count(data)
            if len(pages) + count > MAX_PAGES:
                raise HTTPException(422, 'Each set must contain 1 to 100 pages')
            source_hash = digest(data)
            for number, image in iter_pdf_pages(data):
                array = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
                if array.size > MAX_PIXELS or min(array.shape) < 100:
                    raise HTTPException(422, 'Unreadable, oversized or undersized image')
                pages.append({'name': f'{name} - page {number}', 'stem': f'{Path(name).stem} - page {number}',
                              'data': png(array), 'source_name': name, 'source_page': number,
                              'source_sha256': source_hash})
        else:
            grayscale(data)
            pages.append({'name': name, 'stem': Path(name).stem.strip(), 'data': data})
        if len(pages) > MAX_PAGES:
            raise HTTPException(422, 'Each set must contain 1 to 100 pages')
    return pages


@router.post('/preview')
async def preview_uploads(clean: Annotated[list[UploadFile], File()],
                          returned: Annotated[list[UploadFile], File()]):
    result = {}
    for role, uploads in (('clean', clean), ('returned', returned)):
        pages = await uploaded_pages(uploads)
        result[role] = []
        for page in pages:
            image = grayscale(page['data'])
            scale = min(1, 200 / max(image.shape))
            height, width = image.shape
            thumb = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA)
            result[role].append({'name': page['name'], 'stem': page['stem'],
                                 'thumbnail': base64.b64encode(png(thumb)).decode('ascii')})
    return result


@router.post('/batches')
async def create_batch(name: Annotated[str, Form()], source_group: Annotated[str, Form()],
                       intended_use: Annotated[str, Form()],
                       clean: Annotated[list[UploadFile], File()],
                       returned: Annotated[list[UploadFile], File()],
                       edition: Annotated[str, Form()] = '',
                       pairs: Annotated[str, Form()] = ''):
    if not (1 <= len(name.strip()) <= 120 and 1 <= len(source_group.strip()) <= 120):
        raise HTTPException(422, 'Batch name and source group required')
    intended_use = validate_intended_use(intended_use)
    if not clean or not returned or len(clean) > MAX_PAGES or len(returned) > MAX_PAGES:
        raise HTTPException(422, 'Each set must contain 1 to 100 scans')
    sets = {}
    if pairs:
        clean_pages = await uploaded_pages(clean)
        returned_pages = await uploaded_pages(returned)
        try:
            mapping = json.loads(pairs)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, 'Invalid page pairing') from exc
        if (not isinstance(mapping, list) or len(mapping) != len(clean_pages)
                or len(mapping) != len(returned_pages)
                or any(not isinstance(i, int) or isinstance(i, bool) for i in mapping)
                or sorted(mapping) != list(range(len(returned_pages)))):
            raise HTTPException(422, 'Every clean and returned page must be paired exactly once')
        sets = {
            'clean': {f'page-{i + 1:04d}': page for i, page in enumerate(clean_pages)},
            'returned': {f'page-{i + 1:04d}': returned_pages[j] for i, j in enumerate(mapping)},
        }
    else:
        for role, uploads in (('clean', clean), ('returned', returned)):
            records = {}
            for upload in uploads:
                stem = filename_stem(upload.filename or '')
                if stem in records:
                    raise HTTPException(422, f'Duplicate {role} page stem: {stem}')
                data = await upload.read(MAX_FILE + 1)
                if len(data) > MAX_FILE:
                    raise HTTPException(413, 'File exceeds 35 MB')
                grayscale(data)
                records[stem] = {'name': upload.filename, 'data': data}
            sets[role] = records
        if set(sets['clean']) != set(sets['returned']):
            raise HTTPException(422, {'message': 'Filename stems must match exactly',
                'unmatched_clean': sorted(set(sets['returned']) - set(sets['clean'])),
                'unmatched_returned': sorted(set(sets['clean']) - set(sets['returned']))})
    batch_id = uuid4().hex
    pages = {}
    for stem in sorted(sets['clean']):
        record = {'status': 'UPLOADED', 'review': None, 'registration': None, 'registration_review': None, 'mask_revision': None,
                  'files': {}, 'pair_id': None}
        for role in ('clean', 'returned'):
            source = sets[role][stem]
            filename, data = source['name'], source['data']
            path = page_path(batch_id, stem, f'{role}_original.bin')
            write_verified(path, data, if_none=True)
            record['files'][role] = {'name': filename, 'sha256': digest(data),
                                    'bytes': len(data),
                                    'path': f'pages/{stem}/{role}_original.bin'}
            record['files'][role].update({k: source[k] for k in ('source_name', 'source_page', 'source_sha256') if k in source})
        pages[stem] = record
    m = {'batch_id': batch_id, 'name': name.strip(), 'source_group': source_group.strip(),
         'intended_use': intended_use,
         'edition': edition.strip()[:200], 'created_utc': utc(), 'state': 'DRAFT',
         'pages': pages, 'lock_id': None, 'storage_schema': 'paired-scans-s3-v1',
         'training_eligibility': 'NOT_REVIEWED'}
    write_verified(object_path(batch_id, 'manifest.json'), canonical(m), if_none=True)
    return {'batch_id': batch_id, 'pages': len(pages), 'state': 'DRAFT'}


@router.get('/batches')
def list_batches():
    try:
        paths = store.list_keys(f'{PREFIX}/batches')
    except Exception as exc:
        raise HTTPException(503, 'Unable to list S3 batches') from exc
    results = []
    for path in paths:
        if not re.fullmatch(re.escape(PREFIX) + r'/batches/[a-f0-9]{32}/manifest\.json', path):
            continue
        try:
            m = json.loads(read_obj(path))
            results.append({k: m[k] for k in ('batch_id', 'name', 'source_group',
                                               'state', 'created_utc')} |
                           {'intended_use': m.get('intended_use'), 'pages': len(m['pages'])})
        except (ValueError, KeyError):
            continue
    return {'batches': sorted(results, key=lambda x: x['created_utc'], reverse=True)}


@router.get('/batches/{batch_id}')
def get_batch(batch_id: str):
    m, _ = load_manifest(batch_id)
    return {k: m[k] for k in ('batch_id', 'name', 'source_group', 'edition', 'state', 'lock_id')} | {
        'intended_use': m.get('intended_use'),
        'processing_state': m.get('processing_state','DRAFT'), 'statistics': batch_statistics(m), 'pages': [{'page': p, **{k: r[k] for k in ('status', 'registration', 'review', 'pair_id')},
                   'candidate_version': r.get('candidate_version'), 'failure': r.get('failure'), 'files': r.get('files'),
                     'registration_review': r.get('registration_review'), 'mask_revision': r.get('mask_revision'),
                     'pending_tiled_proposal': r.get('pending_tiled_proposal')}
                  for p, r in sorted(m['pages'].items())]}


def _optional_object(path):
    try:
        return read_obj(path)
    except HTTPException as exc:
        if exc.status_code == 404:
            return None
        raise


def _immutable_page_object(batch_id, page, name, data):
    path = page_path(batch_id, page, name)
    old = _optional_object(path)
    if old is None:
        try:
            write_verified(path, data, if_none=True)
        except HTTPException as exc:
            if exc.status_code != 409 or read_obj(path) != data:
                raise
    elif old != data:
        raise HTTPException(409, f'{page}: existing {name} conflicts with computed evidence')
    return data


def _recover_registration(batch_id, page, clean, returned):
    """Recover complete persisted evidence without claiming original RANSAC diagnostics.

    Returns None only if no registration objects exist. Partial or conflicting
    evidence is never silently accepted or overwritten.
    """
    names = ('clean.png', 'returned_aligned.png', 'homography.json')
    raw = {name: _optional_object(page_path(batch_id, page, name)) for name in names}
    if all(v is None for v in raw.values()):
        return None
    if any(v is None for v in raw.values()):
        raise HTTPException(409, f'{page}: partial registration objects in S3; manual investigation required')
    try:
        saved_clean = grayscale(raw['clean.png'])
        aligned = grayscale(raw['returned_aligned.png'])
        H = np.asarray(json.loads(raw['homography.json']), dtype=np.float64)
        if H.shape != (3, 3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
            raise ValueError('Invalid homography')
        if saved_clean.shape != clean.shape or not np.array_equal(saved_clean, clean):
            raise ValueError('Clean input does not match stored registration')
        if aligned.shape != clean.shape:
            raise ValueError('Aligned image dimensions differ')
        replay = cv2.warpPerspective(returned, H, (clean.shape[1], clean.shape[0]),
                                     flags=cv2.INTER_CUBIC, borderValue=255)
        if not np.array_equal(replay, aligned):
            raise ValueError('Homography does not reproduce aligned image')
        valid = cv2.warpPerspective(np.full(returned.shape, 255, np.uint8), H,
                                    (clean.shape[1], clean.shape[0]),
                                    flags=cv2.INTER_NEAREST) > 0
        agreement = _agreement(clean, aligned, valid)
        if not all(np.isfinite(x) for x in agreement.values()):
            raise ValueError('Invalid registration agreement')
    except (ValueError, TypeError, KeyError, cv2.error, np.linalg.LinAlgError) as exc:
        raise HTTPException(409, f'{page}: stored registration cannot be verified: {exc}') from exc
    diagnostics = {
        'automatic_gate': 'REVIEW', 'recovered_from_s3': True,
        'registration_settings': REG, 'matches': None, 'inliers': None,
        'inlier_percentage': None, 'valid_coverage': float(valid.mean()),
        'agreement': agreement,
        'reason': 'Verified stored homography by exact replay; original RANSAC diagnostics unavailable'}
    return aligned, raw, diagnostics


def _resume_candidate(batch_id, page, clean, aligned, record):
    """Verify the deterministic version or create missing candidate objects."""
    strength, mask = candidate_mask(clean, aligned)
    settings = {'algorithm': MASK_VERSION, 'settings': AM, 'model_sha256': model_identity(),
                'clean_sha256': digest(png(clean)), 'aligned_sha256': digest(png(aligned))}
    version = digest(canonical(settings))[:16]
    base = f'candidate_versions/{version}'
    expected = {'candidate_mask.png': png(mask), 'strength.png': png(strength),
                'overlay.png': png(review_preview(clean, aligned, mask))}
    diagnostics_path = page_path(batch_id, page, f'{base}/candidate_diagnostics.json')
    existing_diagnostics = _optional_object(diagnostics_path)
    if existing_diagnostics is not None:
        try:
            diag = json.loads(existing_diagnostics)
            if any(diag.get(k) != v for k, v in settings.items()):
                raise ValueError('Candidate source/settings identity mismatch')
            if diag.get('candidate_pixels') != int(np.count_nonzero(mask)):
                raise ValueError('Candidate pixel count mismatch')
            if diag.get('strength_nonzero_pixels') != int(np.count_nonzero(strength)):
                raise ValueError('Candidate strength count mismatch')
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(409, f'{page}: candidate diagnostics conflict: {exc}') from exc
    for name, data in expected.items():
        _immutable_page_object(batch_id, page, f'{base}/{name}', data)
    if existing_diagnostics is None:
        diagnostics = canonical({**settings, 'candidate_pixels': int(np.count_nonzero(mask)),
                                 'strength_nonzero_pixels': int(np.count_nonzero(strength)),
                                 'created_utc': utc()})
        _immutable_page_object(batch_id, page, f'{base}/candidate_diagnostics.json', diagnostics)
    record['candidate_version'] = version
    record['candidate_algorithm'] = MASK_VERSION
    record['candidate_settings'] = dict(AM)
    return version


def _resume_batch(batch_id):
    """Compatibility endpoint: enqueue work; never align in the HTTP request."""
    return request_processing(batch_id)

@router.post('/batches/{batch_id}/resume')
def resume_batch(batch_id: str):
    return request_processing(batch_id)

@router.post('/batches/{batch_id}/align')
def align_batch(batch_id: str):
    return request_processing(batch_id)

@router.post('/batches/{batch_id}/pause')
def pause_batch(batch_id: str):
    return control_processing(batch_id, 'PAUSED')

@router.post('/batches/{batch_id}/cancel')
def cancel_batch(batch_id: str):
    return control_processing(batch_id, 'CANCELLED')

@router.get('/batches/{batch_id}/rescue')
def rescue_queue(batch_id: str):
    m, _ = load_manifest(batch_id)
    return {'batch_id': batch_id, 'pages': [rescue_entry(batch_id, page, r)
        for page, r in sorted(m['pages'].items()) if r['status'] in ('RESCUE_REQUIRED', 'REGISTRATION_FAILED')]}

@router.post('/batches/{batch_id}/candidate/rebuild')
def rebuild_candidates(batch_id: str):
    """Recompute candidates on existing aligned pages without SIFT or new uploads.

    Does not modify authoritative masks, review decisions, page status or releases.
    PREPARED/PUBLISHED batches cannot be altered.
    """
    with GUARD:
        m, etag = load_manifest(batch_id)
        if m['state'] != 'DRAFT':
            raise HTTPException(409, 'Only draft batches can regenerate candidates')
        changed = []
        for page, r in m['pages'].items():
            if r['status'] not in ('NEEDS_REVIEW', 'REGISTRATION_REVIEW', 'REVIEWED'):
                continue
            clean = grayscale(read_obj(page_path(batch_id, page, 'clean.png')))
            aligned = grayscale(read_obj(page_path(batch_id, page, 'returned_aligned.png')))
            version = candidate_outputs(batch_id, page, clean, aligned, r)
            save_manifest(batch_id, m, etag)
            m, etag = load_manifest(batch_id)
            changed.append({'page': page, 'candidate_version': version})
    return {'batch_id': batch_id, 'regenerated': changed,
            'review_decisions_unchanged': True, 'algorithm': MASK_VERSION, 'settings': AM}


@router.get('/batches/{batch_id}/pages/{page}/image/{kind}')
def image(batch_id: str, page: str, kind: str):
    m, _ = load_manifest(batch_id)
    r = page_record(m, page)
    mapping = {'clean': 'clean.png', 'returned': 'returned_aligned.png',
               'reviewed': 'authoritative_mask.png'}
    candidates = {'candidate': 'candidate_mask.png', 'overlay': 'overlay.png',
                  'strength': 'strength.png'}
    if kind in candidates:
        version = r.get('candidate_version')
        filename = (f'candidate_versions/{version}/{candidates[kind]}' if version
                    else candidates[kind])
    elif kind in mapping:
        filename = mapping[kind]
    else:
        raise HTTPException(404, 'Unknown image kind')
    return Response(read_obj(page_path(batch_id, page, filename)), media_type='image/png',
                    headers={'Cache-Control': 'no-store'})


def registration_accepted(r):
    """A manual decision is tied to exact aligned and homography bytes."""
    d = r.get('registration_review') or {}
    if not d.get('accepted'):
        return False
    return bool(d.get('aligned_sha256') and d.get('homography_sha256'))

@router.post('/batches/{batch_id}/pages/{page}/registration-review')
def registration_review(batch_id: str, page: str, decision: RegistrationDecision):
    with GUARD:
        m, etag = load_manifest(batch_id)
        r = page_record(m, page)
        if m['state'] != 'DRAFT' or r['status'] not in ('REGISTRATION_REVIEW', 'NEEDS_REVIEW', 'REVIEWED'):
            raise HTTPException(409, 'Page must be aligned in a draft batch')
        if not r.get('registration') or r['registration'].get('automatic_gate') == 'FAIL':
            raise HTTPException(409, 'Failed registration cannot be manually accepted')
        aligned_hash = digest(read_obj(page_path(batch_id, page, 'returned_aligned.png')))
        homography_hash = digest(read_obj(page_path(batch_id, page, 'homography.json')))
        r['registration_review'] = {'accepted': decision.accepted, 'notes': decision.notes,
                                    'reviewed_utc': utc(), 'aligned_sha256': aligned_hash,
                                    'homography_sha256': homography_hash}
        r['review'] = None
        r['status'] = 'NEEDS_REVIEW' if decision.accepted else 'REGISTRATION_REVIEW'
        save_manifest(batch_id, m, etag)
        return {'page': page, 'status': r['status'], 'registration_review': r['registration_review']}

@router.put('/batches/{batch_id}/pages/{page}/mask')
async def upload_mask(batch_id: str, page: str, mask: UploadFile = File(...)):
    with GUARD:
        m, etag = load_manifest(batch_id)
        r = page_record(m, page)
        if m['state'] != 'DRAFT' or r['status'] not in ('NEEDS_REVIEW', 'REGISTRATION_REVIEW', 'REVIEWED'):
            raise HTTPException(409, 'Align page in a draft batch first')
        if not registration_accepted(r):
            raise HTTPException(409, 'Registration must succeed before saving mask')
        if (digest(read_obj(page_path(batch_id,page,'returned_aligned.png'))) != r['registration_review']['aligned_sha256'] or
            digest(read_obj(page_path(batch_id,page,'homography.json'))) != r['registration_review']['homography_sha256']):
            raise HTTPException(409, 'Registration evidence changed since acceptance')
        data = await mask.read(MAX_FILE + 1)
        if len(data) > MAX_FILE:
            raise HTTPException(413, 'Mask exceeds size limit')
        raw = grayscale(data)
        clean = grayscale(read_obj(page_path(batch_id, page, 'clean.png')))
        if raw.shape != clean.shape:
            raise HTTPException(422, 'Mask dimensions do not match')
        # Exact binary PNG: white annotation, black background. No resizing.
        encoded = png(np.where(raw > 127, 255, 0).astype(np.uint8))
        revision = uuid4().hex
        revision_path = f'mask_revisions/{revision}.png'
        write_verified(page_path(batch_id, page, revision_path), encoded, if_none=True)
        # Existing canonical path is retained for downstream lock/release compatibility.
        write_verified(page_path(batch_id, page, 'authoritative_mask.png'), encoded)
        r['mask_revision'] = {'id': revision, 'path': revision_path, 'sha256': digest(encoded),
                              'saved_utc': utc(), 'state': 'DRAFT'}
        r['review'] = None
        r['status'] = 'NEEDS_REVIEW'
        save_manifest(batch_id, m, etag)
        return {'page': page, 'mask_sha256': digest(encoded), 'mask_revision': revision,
                'status': r['status']}

@router.post('/batches/{batch_id}/pages/{page}/review')
def review_page(batch_id: str, page: str, decision: Review):
    with GUARD:
        m, etag = load_manifest(batch_id)
        r = page_record(m, page)
        if m['state'] != 'DRAFT':
            raise HTTPException(409, 'Batch already prepared')
        if r['status'] not in ('NEEDS_REVIEW', 'REGISTRATION_REVIEW', 'REVIEWED'):
            raise HTTPException(409, 'Align page first')
        if decision.approved and not registration_accepted(r):
            raise HTTPException(409, 'Registration failed or evidence unavailable')
        if decision.approved and (digest(read_obj(page_path(batch_id,page,'returned_aligned.png'))) != r['registration_review']['aligned_sha256'] or digest(read_obj(page_path(batch_id,page,'homography.json'))) != r['registration_review']['homography_sha256']):
            raise HTTPException(409, 'Accepted registration evidence changed')
        mask_hash = None
        if decision.approved:
            try:
                mask_hash = digest(read_obj(page_path(batch_id, page, 'authoritative_mask.png')))
            except HTTPException as exc:
                if exc.status_code == 404:
                    raise HTTPException(409, 'Upload reviewed authoritative mask first') from exc
                raise
        if decision.approved and (not r.get('mask_revision') or r['mask_revision']['sha256'] != mask_hash):
            raise HTTPException(409, 'Current saved mask revision is missing or changed')
        r['review'] = {'approved': decision.approved, 'notes': decision.notes,
                       'reviewed_utc': utc(), 'mask_sha256': mask_hash}
        r['status'] = 'REVIEWED' if decision.approved else 'NEEDS_REVIEW'
        if decision.approved:
            r['mask_revision']['state'] = 'APPROVED'
        save_manifest(batch_id, m, etag)
        return {'page': page, 'status': r['status']}


def lock_payload(batch_id, m):
    intended_use = validate_intended_use(m.get('intended_use'))
    entries = []
    for page, r in sorted(m['pages'].items()):
        if r['status'] != 'REVIEWED' or not r['review'] or not r['review']['approved'] or not registration_accepted(r):
            raise HTTPException(409, f'Page {page} not approved')
        files = {}
        for filename in ('clean_original.bin', 'returned_original.bin', 'clean.png',
                         'returned_aligned.png', 'authoritative_mask.png', 'homography.json'):
            files[filename] = digest(read_obj(page_path(batch_id, page, filename)))
        if files['authoritative_mask.png'] != r['review']['mask_sha256']:
            raise HTTPException(409, f'Mask changed after review: {page}')
        if (files['returned_aligned.png'] != r['registration_review']['aligned_sha256'] or files['homography.json'] != r['registration_review']['homography_sha256']):
            raise HTTPException(409, f'Registration evidence changed: {page}')
        if not r.get('mask_revision') or r['mask_revision']['sha256'] != files['authoritative_mask.png']:
            raise HTTPException(409, f'Mask revision mismatch: {page}')
        entries.append({'page': page, 'files': files, 'registration': r['registration'],
                        'registration_review': r['registration_review'], 'mask_revision': r['mask_revision'],
                        'review': r['review']})
    return {'schema': 'paired-scans-v1', 'batch_id': batch_id,
            'source_group': m['source_group'], 'intended_use': intended_use,
            'edition': m['edition'],
            'pages': entries, 'registration_settings': REG}


@router.post('/batches/{batch_id}/prepare')
def prepare_batch(batch_id: str, request: Prepare):
    with GUARD:
        m, etag = load_manifest(batch_id)
        if m['state'] not in ('DRAFT', 'PREPARED'):
            raise HTTPException(409, 'Invalid state')
        if (len(request.expected_pages) != len(set(request.expected_pages)) or
                set(request.expected_pages) != set(m['pages'])):
            raise HTTPException(409, 'Page roster mismatch')
        payload = lock_payload(batch_id, m)
        lock_id = digest(canonical(payload))
        lock_path = object_path(batch_id, f'locks/{lock_id}.json')
        lock_bytes = canonical({'lock_id': lock_id, 'payload': payload})
        try:
            if read_obj(lock_path) != lock_bytes:
                raise HTTPException(409, 'Prepared lock conflict')
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            write_verified(lock_path, lock_bytes, if_none=True)
        m['lock_id'] = lock_id
        m['state'] = 'PREPARED'
        save_manifest(batch_id, m, etag)
        return {'state': 'PREPARED', 'lock_id': lock_id, 'pages': len(payload['pages'])}


@router.post('/batches/{batch_id}/publish')
def publish_batch(batch_id: str, request: Publish):

    with GUARD:
        m, etag = load_manifest(batch_id)
        if m['state'] != 'PREPARED' or request.lock_id != m['lock_id']:
            raise HTTPException(409, 'Exact prepared lock required')
        lock = json.loads(read_obj(object_path(batch_id, f'locks/{request.lock_id}.json')))
        payload = lock['payload']
        if digest(canonical(payload)) != request.lock_id or payload != lock_payload(batch_id, m):
            raise HTTPException(409, 'Prepared evidence changed')
        release = f'{PREFIX}/releases/{request.lock_id}'
        for entry in payload['pages']:
            page, files = entry['page'], entry['files']
            for filename, expected in files.items():
                source = read_obj(page_path(batch_id, page, filename))
                if digest(source) != expected:
                    raise HTTPException(409, 'Source evidence changed')
                dest = f'{release}/pages/{page}/{filename}'
                try:
                    current = read_obj(dest)
                    if digest(current) != expected:
                        raise HTTPException(409, 'Release object conflict')
                except HTTPException as exc:
                    if exc.status_code != 404:
                        raise
                    write_verified(dest, source, if_none=True)
            pair_id = digest(canonical({'page': page, 'files': files}))
            meta = {'pair_id': pair_id, 'page': page, 'source_group': m['source_group'],
                    'intended_use': m['intended_use'],
                    'edition': m['edition'], 'registration': entry['registration'],
                    'review': entry['review'],
                    'registration_review': entry.get('registration_review'),
                    'registration_path': entry.get('registration_path'),
                    'rescue_method': entry.get('rescue_method'),
                    'rescue_proposal_id': entry.get('rescue_proposal_id'),
                    'training_eligibility': 'PENDING_DATASET_BUILDER_AUDIT',
                    'role': 'paired_scan_evidence', 'files': files}
            metadata = canonical(meta)
            dest = f'{release}/pages/{page}/metadata.json'
            try:
                if read_obj(dest) != metadata:
                    raise HTTPException(409, 'Release metadata conflict')
            except HTTPException as exc:
                if exc.status_code != 404:
                    raise
                write_verified(dest, metadata, if_none=True)
            m['pages'][page]['pair_id'] = pair_id
        marker = canonical({'lock_id': request.lock_id, 'pages': len(payload['pages']),
                            'intended_use': m['intended_use'],
                            'dataset_release': False, 'model_training': False,
                            'schema': 'paired-scans-v1'})
        commit = f'{release}/COMMIT.json'
        try:
            if read_obj(commit) != marker:
                raise HTTPException(409, 'Commit marker conflict')
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
            write_verified(commit, marker, if_none=True)
        m['state'] = 'PUBLISHED'
        save_manifest(batch_id, m, etag)
        return {'state': 'PUBLISHED', 'lock_id': request.lock_id,
                'object_prefix': release, 'pages': len(payload['pages']),
                'dataset_release': False}



# Simplified workflow orchestration. Existing S3 objects and release contracts are retained.
@router.post('/batches/process')
async def import_and_process(name: Annotated[str, Form()], source_group: Annotated[str, Form()],
                             intended_use: Annotated[str, Form()],
                             clean: Annotated[list[UploadFile], File()],
                             returned: Annotated[list[UploadFile], File()],
                             edition: Annotated[str, Form()] = '',
                             pairs: Annotated[str, Form()] = ''):
    created = await create_batch(name, source_group, intended_use, clean, returned, edition, pairs)
    return request_processing(created['batch_id'])

@router.post('/batches/{batch_id}/pages/{page}/retry-alignment')
def retry_alignment(batch_id: str, page: str):
    def queue(m):
        r = page_record(m, page)
        if m['state'] != 'DRAFT' or r['status'] not in ('RESCUE_REQUIRED', 'REGISTRATION_FAILED'):
            raise HTTPException(409, 'Only failed pages in draft batches can be retried')
        if m.get('processing_state') in ('RUNNING', 'QUEUED'):
            raise HTTPException(409, 'Wait for the background worker to stop')
        if r.get('pending_tiled_proposal') or (r.get('failure') or {}).get('tiled_attempted'):
            raise HTTPException(409, 'Tiled registration has already been attempted')
        r['status'] = 'TILED_PENDING'
        m['processing_state'] = 'QUEUED'
        m['processing_updated_utc'] = utc()
    mutate(batch_id, queue)
    return {'batch_id': batch_id, 'page': page, 'processing_state': 'QUEUED'}

@router.post('/batches/{batch_id}/finish')
def finish_batch(batch_id: str):
    with GUARD:
        m, _ = load_manifest(batch_id)
        if m['state'] == 'PUBLISHED':
            raise HTTPException(409, 'Batch already published')
        if m['state'] == 'DRAFT':
            prepared = prepare_batch(batch_id, Prepare(expected_pages=list(m['pages'])))
            lock_id = prepared['lock_id']
        elif m['state'] == 'PREPARED':
            lock_id = m['lock_id']
        else:
            raise HTTPException(409, 'Invalid batch state')
        return publish_batch(batch_id, Publish(lock_id=lock_id))

# Background ingestion execution is owned by a dedicated S3-fenced worker.
from .paired_scan_worker import (request_processing, control_processing, mutate,
                                 rescue_entry, batch_statistics, IngestionWorker)


# Rescue proposals are explicitly requested by operators; never invoked by the worker.
from .paired_scan_rescue import propose as rescue_propose, METHODS as RESCUE_METHODS


def create_tiled_proposal(batch_id, page, clean, returned, originals):
    matrix, aligned, diagnostics = tiled_alignment(clean, returned)
    proposal_id = uuid4().hex
    preview = png(aligned)
    evidence = {'proposal_id': proposal_id, 'batch_id': batch_id, 'page': page, 'created_utc': utc(),
                'source_sha256': {role: digest(originals[role]) for role in ('clean', 'returned')},
                'method': 'tiled', 'matrix': matrix.tolist(), 'diagnostics': diagnostics,
                'aligned_sha256': digest(preview), 'decision': 'PENDING',
                'scientific_acceptance': 'NOT_VALIDATED'}
    base = f'rescue/{proposal_id}'
    write_verified(page_path(batch_id, page, base + '/preview.png'), preview, if_none=True)
    write_verified(page_path(batch_id, page, base + '/proposal.json'), canonical(evidence), if_none=True)
    return proposal_id, diagnostics

class RescueProposal(BaseModel):
    method: str
    dx: float = 0
    dy: float = 0
    rotation: float = 0
    scale: float = 1
    base_proposal_id: str | None = None

class RescueDecision(BaseModel):
    proposal_id: str
    decision: str
    notes: str = ''

@router.get('/batches/{batch_id}/pages/{page}/rescue/source/{kind}')
def rescue_source(batch_id: str, page: str, kind: str):
    m,_=load_manifest(batch_id); r=page_record(m,page)
    if r['status'] not in ('RESCUE_REQUIRED','REGISTRATION_FAILED'):
        raise HTTPException(409,'Page is not awaiting rescue')
    if kind not in ('clean','returned'):raise HTTPException(404,'Unknown source')
    filename='clean_original.bin' if kind=='clean' else 'returned_original.bin'
    data=read_obj(page_path(batch_id,page,filename))
    return Response(png(grayscale(data)),media_type='image/png',headers={'Cache-Control':'no-store'})

@router.post('/batches/{batch_id}/pages/{page}/rescue/propose')
def rescue_proposal(batch_id: str, page: str, request: RescueProposal):
    if request.method not in RESCUE_METHODS:raise HTTPException(422,'Unknown method')
    m,_=load_manifest(batch_id); r=page_record(m,page)
    if m['state']!='DRAFT' or r['status'] not in ('RESCUE_REQUIRED','REGISTRATION_FAILED'):
        raise HTTPException(409,'Page is not eligible for rescue')
    if m.get('processing_state') in ('RUNNING','QUEUED'):
        raise HTTPException(409,'Wait until batch worker has finished or paused')
    raw_clean=read_obj(page_path(batch_id,page,'clean_original.bin'))
    raw_returned=read_obj(page_path(batch_id,page,'returned_original.bin'))
    clean=grayscale(raw_clean); returned=grayscale(raw_returned)
    base_matrix=None
    if request.method == 'refine':
        if not request.base_proposal_id: raise HTTPException(422,'Select an ECC proposal first')
        ident(request.base_proposal_id)
        previous=json.loads(read_obj(page_path(batch_id,page,f'rescue/{request.base_proposal_id}/proposal.json')))
        if previous.get('method') not in ('affine','euclidean','translation','staff_affine','staff_euclidean'):
            raise HTTPException(422,'Refinement must start from an ECC proposal')
        if previous['source_sha256'] != {'clean':digest(raw_clean),'returned':digest(raw_returned)}:
            raise HTTPException(409,'ECC proposal source hashes differ')
        base_matrix=previous['matrix']
    try:
        args=request.model_dump(exclude={'base_proposal_id'})
        matrix,aligned,diagnostics=rescue_propose(clean,returned,**args,base_matrix=base_matrix)
    except (ValueError,cv2.error) as exc:raise HTTPException(422,str(exc)) from exc
    proposal_id=uuid4().hex
    base=f'rescue/{proposal_id}'
    evidence={'proposal_id':proposal_id,'batch_id':batch_id,'page':page,'created_utc':utc(),
              'source_sha256':{'clean':digest(raw_clean),'returned':digest(raw_returned)},
              'method':request.method,'parameters':request.model_dump(),
              'matrix':matrix.tolist(),'base_proposal_id':request.base_proposal_id,'base_matrix':base_matrix,'manual_adjustments':{'dx':request.dx,'dy':request.dy,'rotation':request.rotation,'scale':request.scale},'diagnostics':diagnostics,'aligned_sha256':digest(png(aligned)),
              'decision':'PENDING','scientific_acceptance':'NOT_VALIDATED'}
    write_verified(page_path(batch_id,page,base+'/proposal.json'),canonical(evidence),if_none=True)
    write_verified(page_path(batch_id,page,base+'/preview.png'),png(aligned),if_none=True)
    return {'proposal_id':proposal_id,**diagnostics,'matrix':matrix.tolist()}

@router.get('/batches/{batch_id}/pages/{page}/rescue/{proposal_id}/preview')
def rescue_preview(batch_id:str,page:str,proposal_id:str):
    ident(proposal_id)
    return Response(read_obj(page_path(batch_id,page,f'rescue/{proposal_id}/preview.png')),
                    media_type='image/png',headers={'Cache-Control':'no-store'})

def _rescue_commit(batch_id, page, proposal):
    """Idempotent promotion of an explicitly accepted proposal."""
    source = proposal['source_sha256']
    raw_clean = read_obj(page_path(batch_id, page, 'clean_original.bin'))
    raw_returned = read_obj(page_path(batch_id, page, 'returned_original.bin'))
    if digest(raw_clean) != source['clean'] or digest(raw_returned) != source['returned']:
        raise HTTPException(409, 'Rescue source images changed')
    clean, returned = grayscale(raw_clean), grayscale(raw_returned)
    matrix = np.asarray(proposal['matrix'], dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise HTTPException(409, 'Invalid rescue matrix')
    if proposal.get('method') == 'tiled' and matrix.shape == (3, 3):
        H = matrix
        aligned = cv2.warpPerspective(returned, H, (clean.shape[1], clean.shape[0]),
                                      flags=cv2.INTER_CUBIC, borderValue=255)
    elif proposal.get('method') != 'tiled' and matrix.shape == (2, 3):
        H = np.vstack([matrix, [0., 0., 1.]])
        aligned = cv2.warpAffine(returned, matrix, (clean.shape[1], clean.shape[0]),
                                 flags=cv2.INTER_LINEAR, borderValue=255)
    else:
        raise HTTPException(409, 'Invalid rescue matrix')
    aligned_bytes = png(aligned)
    if digest(aligned_bytes) != proposal['aligned_sha256']:
        raise HTTPException(409, 'Rescue preview does not match recorded transformation')
    saved_preview = read_obj(page_path(batch_id, page, f"rescue/{proposal['proposal_id']}/preview.png"))
    if saved_preview != aligned_bytes:
        raise HTTPException(409, 'Stored preview bytes differ from registered image')
    objects = {'clean.png': png(clean), 'returned_aligned.png': aligned_bytes,
               'homography.json': canonical(H.tolist())}
    for name, data in objects.items():
        _immutable_page_object(batch_id, page, name, data)
    return clean, aligned, objects


@router.post('/batches/{batch_id}/pages/{page}/rescue/decision')
def rescue_decision(batch_id: str, page: str, request: RescueDecision):
    ident(request.proposal_id)
    if request.decision not in ('ACCEPT', 'REJECT'):
        raise HTTPException(422, 'Invalid decision')
    with GUARD:
        m, etag = load_manifest(batch_id)
        r = page_record(m, page)
        if m['state'] != 'DRAFT' or r['status'] not in ('RESCUE_REQUIRED', 'REGISTRATION_FAILED', 'NEEDS_REVIEW'):
            raise HTTPException(409, 'Rescue no longer eligible')
        if m.get('processing_state') in ('RUNNING', 'QUEUED'):
            raise HTTPException(409, 'Wait for the background worker to stop')
        proposal = json.loads(read_obj(page_path(batch_id, page, f'rescue/{request.proposal_id}/proposal.json')))
        if proposal.get('batch_id') != batch_id or proposal.get('page') != page:
            raise HTTPException(409, 'Proposal mismatch')
        if request.decision == 'ACCEPT' and float(proposal.get('diagnostics', {}).get('overlap_fraction', 0)) < .5:
            raise HTTPException(422, 'Less than 50% page overlap. Adjust registration before accepting.')
        decision_path = page_path(batch_id, page, f'rescue/{request.proposal_id}/decision.json')
        prior = _optional_object(decision_path)
        if prior is None:
            if r['status'] == 'NEEDS_REVIEW':
                raise HTTPException(409, 'Page already registered')
            path = 'REGISTERED_TILED_RESCUE' if proposal['method'] == 'tiled' else 'REGISTERED_MANUAL_RESCUE'
            decision = {'proposal_id': request.proposal_id, 'decision': request.decision,
                        'notes': request.notes[:2000], 'decided_utc': utc(),
                        'registration_path': path if request.decision == 'ACCEPT' else None,
                        'acceptance_basis': 'EXPLICIT_OPERATOR_VISUAL_ACCEPTANCE',
                        'original_ransac_gate': 'UNCHANGED'}
            write_verified(decision_path, canonical(decision), if_none=True)
        else:
            decision = json.loads(prior)
            if decision.get('decision') != request.decision:
                raise HTTPException(409, 'Conflicting immutable rescue decision')
        if request.decision == 'REJECT':
            if r.get('pending_tiled_proposal') == request.proposal_id:
                r['pending_tiled_proposal'] = None
                save_manifest(batch_id, m, etag)
            return {**decision, 'status': r['status']}
        if r['status'] == 'NEEDS_REVIEW':
            if r.get('rescue_proposal_id') != request.proposal_id:
                raise HTTPException(409, 'Another rescue was already committed')
            return {**decision, 'status': 'NEEDS_REVIEW', 'candidate_version': r.get('candidate_version')}
        # A recorded ACCEPT may be safely resumed if YOLO or manifest persistence failed.
        # Refuse promotion if a different proposal has already been accepted.
        for other in (r.get('rescue_proposal_id'),):
            if other and other != request.proposal_id:
                raise HTTPException(409, 'Another rescue is in progress')
        clean, aligned, objects = _rescue_commit(batch_id, page, proposal)
        version = _resume_candidate(batch_id, page, clean, aligned, r)
        old_failure = r.get('failure')
        r.update(status='NEEDS_REVIEW', rescue_proposal_id=request.proposal_id,
                 registration_path=decision['registration_path'], pending_tiled_proposal=None,
                 registration={'automatic_gate': 'FAIL', 'rescue_method': proposal['method'],
                               'rescue_proposal_id': request.proposal_id,
                               'rescue_diagnostics': proposal['diagnostics'],
                               'original_failure': old_failure},
                 registration_review={'accepted': True, 'automatic': False,
                                      'notes': decision['notes'], 'reviewed_utc': decision['decided_utc'],
                                      'acceptance_basis': 'EXPLICIT_OPERATOR_VISUAL_ACCEPTANCE',
                                      'aligned_sha256': digest(objects['returned_aligned.png']),
                                      'homography_sha256': digest(objects['homography.json'])},
                 review=None, mask_revision=None, candidate_version=version)
        save_manifest(batch_id, m, etag)
        return {**decision, 'status': 'NEEDS_REVIEW', 'candidate_version': version}
