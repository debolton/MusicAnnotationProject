"""S3-backed, read-only page and truth loaders for P_PRINT Step 5.

The caller supplies a verified committed-release resolver because the release
manifest's exact image-key schema is not established by this module.
"""
from __future__ import annotations
import hashlib
import io
from functools import lru_cache
from typing import Callable

import cv2
import numpy as np
import pandas as pd


def _read_verified(s3, bucket: str, key: str, sha256: str) -> bytes:
    if not key or not sha256 or len(sha256) != 64:
        raise ValueError('Committed object key and SHA-256 are required')
    raw = s3.get_object(Bucket=bucket, Key=key)['Body'].read()
    if hashlib.sha256(raw).hexdigest() != sha256.lower():
        raise RuntimeError(f'S3 committed evidence hash mismatch: {key}')
    return raw


def make_loaders(s3_factory: Callable, bucket: str,
                 resolve_release: Callable):
    """Create page_loader and truth_loader.

    resolve_release(dataset_id) must return a VERIFIED mapping:
      {'pages': {page: {'observed': {'key': ..., 'sha256': ...},
                          'reviewed_seed': {'key': ..., 'sha256': ...}}},
       'eligible': {'key': ..., 'sha256': ...}}

    Keys are full S3 object keys. Do not prepend a second evidence prefix.
    The resolver must check dataset COMMIT.json and all file identities.
    """
    @lru_cache(maxsize=16)
    def page_loader(dataset_id: str, page: str):
        release = resolve_release(str(dataset_id))
        info = release['pages'][str(page)]
        s3 = s3_factory()
        images = []
        for field in ('observed', 'reviewed_seed'):
            obj = info[field]
            raw = _read_verified(s3, bucket, obj['key'], obj['sha256'])
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if image is None or image.ndim != 2 or image.dtype != np.uint8:
                raise RuntimeError(f'{dataset_id}/{page}: invalid {field} image')
            images.append(image)
        if images[0].shape != images[1].shape:
            raise RuntimeError(f'{dataset_id}/{page}: observed and seed shapes differ')
        return tuple(images)

    @lru_cache(maxsize=16)
    def truth_loader(dataset_id: str):
        release = resolve_release(str(dataset_id))
        obj = release['eligible']
        raw = _read_verified(s3_factory(), bucket, obj['key'], obj['sha256'])
        frame = pd.read_parquet(io.BytesIO(raw))
        if 'label' not in frame and 'truth' in frame:
            frame = frame.rename(columns={'truth': 'label'})
        required = {'page', 'y', 'x', 'label'}
        if required - set(frame.columns):
            raise ValueError(f'{dataset_id}: missing truth columns {required - set(frame.columns)}')
        if 'dataset_id' in frame and not frame.dataset_id.astype(str).eq(str(dataset_id)).all():
            raise ValueError(f'{dataset_id}: manifest identity mismatch')
        frame = frame.copy()
        frame['dataset_id'] = str(dataset_id)
        if frame.duplicated(['dataset_id', 'page', 'y', 'x']).any():
            raise ValueError(f'{dataset_id}: duplicate truth coordinates')
        if not frame.label.isin([0, 1, 2]).all():
            raise ValueError(f'{dataset_id}: invalid truth class')
        return frame[['dataset_id', 'page', 'y', 'x', 'label']]

    return page_loader, truth_loader
