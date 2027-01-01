"""Verified S3 staging for MART B0-B5. No inferred S3 keys or truth fabrication."""
from __future__ import annotations
import hashlib, json, re, io
import numpy as np
from PIL import Image
from pathlib import Path
from app.dataset_ingestion.config import settings
from app.a5_dataset_release import a5_native_pipeline as native
HEX = re.compile(r"^[0-9a-f]{64}$")

def verified_read(s3, bucket, record):
    if not isinstance(record, dict) or not isinstance(record.get('key'),str) or not HEX.fullmatch(str(record.get('sha256',''))):
        raise ValueError('Explicit S3 key and 64-character SHA-256 required')
    key=record['key']
    prefix = f'{settings.prefix}/' if settings.prefix else ''
    if not key.startswith(f'{prefix}paired_scan_evidence/v1/') or '..' in key.split('/'):
        raise ValueError('S3 key outside approved evidence namespace')
    data=s3.get_object(Bucket=bucket,Key=key)['Body'].read()
    if hashlib.sha256(data).hexdigest()!=record['sha256']:
        raise ValueError('S3 evidence hash mismatch: '+key)
    return data


def _image_array(data):
    return np.asarray(Image.open(io.BytesIO(data)).convert('L'), dtype=np.uint8)

def _array_hash(arr):
    a=np.ascontiguousarray(arr)
    h=hashlib.sha256()
    h.update(str(a.dtype).encode('utf-8'))
    h.update(str(tuple(a.shape)).encode('utf-8'))
    h.update(a.tobytes())
    return h.hexdigest()

def stage(s3, bucket, requests, root):
    """Stage verified paired-scan inputs; fresh YOLO evidence is generated later.
    """
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    pages=[]
    for i, item in enumerate(requests):
        lock=item['lock_id']; page=item['page']; source=item['source']
        if not HEX.fullmatch(lock) or not native.valid_page(page):
            raise ValueError('Invalid lock/page identity')
        native.committed(s3,bucket,lock)
        meta=native.metadata(s3,bucket,lock,page)
        native.approved(meta,page)
        if not source or source != meta.get('source_group'):
            raise ValueError('Requested source group does not match the published page')
        files=native.verified_files(s3,bucket,lock,page,meta)
        folder=root / ('page_%03d'%i); folder.mkdir()
        roles={'observed':('observed.png',files['returned_aligned.png']),
               'clean':('clean.png',files['clean.png']),
               'seed':('seed.png',files['authoritative_mask.png'])}
        for role,(name,data) in roles.items():
            expected=meta['files'][{'observed':'returned_aligned.png','clean':'clean.png','seed':'authoritative_mask.png'}[role]]
            if hashlib.sha256(data).hexdigest()!=expected: raise ValueError('Paired-scan hash mismatch')
        row={'source':source,'page':page,'artifact_id':'page_%03d'%i}
        for role,(name,data) in roles.items():
            target=folder/name;target.write_bytes(data)
            row[role]={'path':str(target.relative_to(root)),'sha256':hashlib.sha256(data).hexdigest()}
        pages.append(row)
    manifest={'schema':'mart-b05-local-evidence-v1','verified_paired_scan_truth':True,'pages':pages}
    path=root/'manifest.json';path.write_text(json.dumps(manifest,indent=2))
    return path
