"""Read-only, operator-protected Doyen C.2 coordinate/label audit.

Uses the existing verified image index from MART's assessment implementation.
No user-supplied S3 keys or image manifests. Never writes to S3.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import zipfile
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import Response

from app.final_evidence_upload import get_s3_client, HF_EVIDENCE_BUCKET
from app.pprint_training import pprint_cohorts as cohorts
from app.pprint_training.pprint_assessment_image_index import make_verified_image_index

router = APIRouter(prefix='/api/pprint/diagnostics', tags=['pprint-diagnostics'])
RUN_ID = '0794c7d751b496641a111905d221510e48ec370d658e41b95cdfdf63ce284651'
HEX = re.compile(r'^[a-f0-9]{64}$')
_image_index = make_verified_image_index(get_s3_client, HF_EVIDENCE_BUCKET)


def verified(s3, key, expected):
    if not HEX.fullmatch(str(expected)):
        raise ValueError('Missing committed SHA-256 for ' + key)
    obj = s3.get_object(Bucket=HF_EVIDENCE_BUCKET, Key=key)
    if int(obj.get('ContentLength', 0)) > 250_000_000:
        raise ValueError('S3 object exceeds 250 MB')
    raw = obj['Body'].read(250_000_001)
    if len(raw) > 250_000_000 or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Committed SHA-256 mismatch: ' + key)
    return raw


def select_samples(frame):
    """25 per disagreement/control quadrant, spread over pages deterministically."""
    groups = [
        ('label0_high', 0, True), ('label1_low', 1, False),
        ('label1_high_control', 1, True), ('label0_low_control', 0, False),
    ]
    chosen = []
    for category, label, high in groups:
        q = frame[(frame.label == label) &
                  ((frame.raw_print >= .995) if high else (frame.raw_print <= .005))].copy()
        q = q.sort_values(['raw_print', 'dataset_id', 'page', 'y', 'x'],
                          ascending=[not high, True, True, True, True], kind='mergesort')
        by_page = {p: list(g.index) for p, g in q.groupby('page', sort=True)}
        # Round robin avoids selecting every error from a single page.
        while len([r for r in chosen if r[0] == category]) < 25 and any(by_page.values()):
            for page in sorted(by_page):
                if by_page[page]:
                    chosen.append((category, by_page[page].pop(0)))
                    if len([r for r in chosen if r[0] == category]) == 25:
                        break
    return [(cat, frame.loc[i]) for cat, i in chosen]


def png(image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('PNG encoding failed')
    return encoded.tobytes()


def decode(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2:
        raise ValueError('Invalid native image')
    return image


def build_audit():
    s3 = get_s3_client()
    prefix = cohorts.RUNS + RUN_ID + '/'
    commit = json.loads(s3.get_object(Bucket=HF_EVIDENCE_BUCKET, Key=prefix+'COMMIT.json')['Body'].read())
    if commit.get('schema') != 'pprint-development-run-v1':
        raise ValueError('Unexpected C.2 run commit schema')
    files = commit.get('files', {})
    name = 'tables/oof_predictions.parquet'
    if name not in files:
        raise ValueError('Committed OOF table missing')
    frame = pd.read_parquet(io.BytesIO(verified(s3, prefix+name, files[name])))
    required = {'dataset_id', 'page', 'source_group', 'y', 'x', 'label', 'raw_print', 'fold'}
    if required - set(frame.columns):
        raise ValueError('OOF columns missing: ' + str(required-set(frame.columns)))
    frame = frame.loc[frame.source_group.eq('Doyen')].copy()
    if frame.empty:
        raise ValueError('No Doyen rows in committed OOF table')
    if frame[list(required)].isna().any().any():
        raise ValueError('Null Doyen audit fields')
    if not frame.label.isin([0, 1, 2]).all() or not frame.raw_print.between(0, 1).all():
        raise ValueError('Invalid Doyen labels or raw scores')
    if frame.duplicated(['dataset_id', 'page', 'y', 'x']).any():
        raise ValueError('Duplicate Doyen coordinates')
    samples = select_samples(frame)
    if not samples:
        raise ValueError('No audit samples selected')
    results = []
    page_statuses = []
    outputs = {}
    by_page = defaultdict(list)
    for category, row in samples:
        by_page[(str(row.dataset_id), str(row.page))].append((category, row))
    for (dataset_id, page), entries in sorted(by_page.items()):
        status = {'dataset_id': dataset_id, 'page': page, 'samples': len(entries)}
        try:
            records = _image_index(dataset_id, page)
            observed = decode(verified(s3, records['observed']['key'], records['observed']['sha256']))
            mask = decode(verified(s3, records['reviewed_seed']['key'], records['reviewed_seed']['sha256']))
            if mask.shape != observed.shape:
                raise ValueError('Native mask dimensions differ')
            # Clean truth is read from the same verified paired-scan release.
            from app.a5_dataset_release import a5_native_pipeline as native
            source_key = records['observed']['key']
            source_prefix, marker = source_key.rsplit('/pages/', 1)
            lock = source_prefix.rstrip('/').split('/')[-1]
            meta = native.metadata(s3, HF_EVIDENCE_BUCKET, lock, page)
            native.approved(meta, page)
            clean_key = source_prefix + '/pages/' + page + '/clean.png'
            clean = decode(verified(s3, clean_key, meta['files']['clean.png']))
            if clean.shape != observed.shape:
                raise ValueError('Clean reference dimensions differ')
            h, w = observed.shape
            # Verify observable channel shape against the same committed dataset.
            release = cohorts.committed(s3, HF_EVIDENCE_BUCKET, dataset_id)
            archive = f'observable_channel_cache/{page}/observable_channels.npz'
            raw = verified(s3, cohorts.DATASETS+dataset_id+'/'+archive, release['files'][archive])
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                if z['obs'].shape != observed.shape or not np.array_equal(z['obs'], observed):
                    raise ValueError('Native observed image does not equal committed obs channel')
            overlay = cv2.cvtColor(observed, cv2.COLOR_GRAY2BGR)
            for category, row in entries:
                y, x = int(row.y), int(row.x)
                record = {'category': category, 'dataset_id': dataset_id, 'page': page,
                          'fold': int(row.fold), 'y': y, 'x': x, 'label': int(row.label),
                          'raw_print': float(row.raw_print), 'native_width': w, 'native_height': h,
                          'observed_sha256': records['observed']['sha256'],
                          'mask_sha256': records['reviewed_seed']['sha256']}
                if not (0 <= x < w and 0 <= y < h):
                    record['status'] = 'OUT_OF_BOUNDS'
                else:
                    record['status'] = 'VERIFIED_NATIVE_COORDINATE'
                    colour = (0, 0, 255) if category in ('label0_high','label1_low') else (0, 160, 0)
                    cv2.circle(overlay, (x, y), 13, colour, 2)
                    cv2.drawMarker(overlay, (x, y), colour, cv2.MARKER_CROSS, 9, 1)
                    pad = 48
                    x0, x1 = max(0, x-pad), min(w, x+pad+1)
                    y0, y1 = max(0, y-pad), min(h, y+pad+1)
                    crop = cv2.cvtColor(observed[y0:y1,x0:x1], cv2.COLOR_GRAY2BGR)
                    cv2.drawMarker(crop, (x-x0,y-y0), colour, cv2.MARKER_CROSS, 9, 1)
                    ident = len(results)+1
                    clean_crop = cv2.cvtColor(clean[y0:y1,x0:x1], cv2.COLOR_GRAY2BGR)
                    cv2.drawMarker(clean_crop, (x-x0,y-y0), colour, cv2.MARKER_CROSS, 9, 1)
                    outputs[f'crops/sample_{ident:03d}_observed.png'] = png(crop)
                    outputs[f'crops/sample_{ident:03d}_clean.png'] = png(clean_crop)
                    record['observed_crop'] = f'crops/sample_{ident:03d}_observed.png'
                    record['clean_crop'] = f'crops/sample_{ident:03d}_clean.png'
                results.append(record)
            outputs[f'pages/{dataset_id[:12]}_{page}.png'] = png(overlay)
            status.update({'status': 'VERIFIED', 'width': w, 'height': h})
        except Exception as exc:
            # Fail closed: no guessed markers. Include explicit failure in report.
            status.update({'status': 'UNRESOLVED', 'error': str(exc)[:500]})
            for category, row in entries:
                results.append({'category': category, 'dataset_id': dataset_id, 'page': page,
                                'y': int(row.y), 'x': int(row.x), 'label': int(row.label),
                                'raw_print': float(row.raw_print), 'status': 'UNRESOLVED',
                                'reason': status['error']})
        page_statuses.append(status)
    csvbuf = io.StringIO()
    columns = sorted({k for r in results for k in r})
    writer = csv.DictWriter(csvbuf, fieldnames=columns)
    writer.writeheader(); writer.writerows(results)
    outputs['audit_samples.csv'] = csvbuf.getvalue().encode()
    outputs['audit_summary.json'] = json.dumps({'run_id': RUN_ID, 'selected': len(samples),
        'verified_samples': sum(r['status']=='VERIFIED_NATIVE_COORDINATE' for r in results),
        'page_statuses': page_statuses,
        'method': 'native coordinates only; exact SHA-256 and obs-array match; no scaling guessed',
        'scientific_conclusion': 'NOT_YET_HUMAN_REVIEWED'}, indent=2).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, raw in sorted(outputs.items()):
            z.writestr(name, raw)
    return buffer.getvalue()


@router.post('/doyen-coordinate-audit')
def doyen_coordinate_audit(x_mart_diagnostic_token: str | None = Header(default=None)):
    import hmac
    expected = os.environ.get('MART_DIAGNOSTIC_TOKEN', '')
    if not expected or not x_mart_diagnostic_token or not hmac.compare_digest(expected, x_mart_diagnostic_token):
        raise HTTPException(403, 'Operator diagnostic token required')
    try:
        content = build_audit()
    except Exception as exc:
        raise HTTPException(422, 'Doyen audit could not complete: ' + str(exc)[:500]) from exc
    return Response(content, media_type='application/zip', headers={
        'Content-Disposition': 'attachment; filename="MART_Doyen_C2_audit.zip"',
        'Cache-Control': 'no-store'})
