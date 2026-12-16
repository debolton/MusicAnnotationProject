"""Read-only provenance lookup for P_PRINT Step 5.

Uses the existing P_PRINT committed-release verifier, paired-scan native
pipeline, and frozen mask preparation. Does not mutate frozen files or S3.
The paired-scan metadata schema must be verified on the live application.
"""
from __future__ import annotations
import hashlib
import io
import re
from functools import lru_cache
import numpy as np
import cv2
from . import pprint_cohorts as cohort
from app.a5_dataset_release import a5_native_pipeline as native
from frozen.v8_9.v8_9_2_operator import prepare_mask

HEX = re.compile(r'^[0-9a-f]{64}$')
SOURCE_PREFIX = 'music_annotation_evidence/paired_scan_evidence/v1/releases/'


def _read(s3, bucket, key, expected):
    if not HEX.fullmatch(str(expected)):
        raise ValueError('Missing verified SHA-256: ' + str(key))
    data = s3.get_object(Bucket=bucket, Key=key)['Body'].read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError('SHA-256 mismatch: ' + str(key))
    return data


def _decode(data):
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if a is None or a.ndim != 2 or a.dtype != np.uint8:
        raise ValueError('Invalid grayscale image')
    return a


def _candidates(s3, bucket, page):
    """List source release IDs by exact page metadata path, not fuzzy filenames."""
    paginator = s3.get_paginator('list_objects_v2')
    locks = set()
    for response in paginator.paginate(Bucket=bucket, Prefix=SOURCE_PREFIX):
        for obj in response.get('Contents', []):
            key = obj['Key']
            parts = key[len(SOURCE_PREFIX):].split('/')
            if (len(parts) == 4 and HEX.fullmatch(parts[0])
                    and parts[1] == 'pages' and parts[2] == page
                    and parts[3] == 'metadata.json'):
                locks.add(parts[0])
    return sorted(locks)


def _source_records(s3, bucket, lock, page):
    """Resolve original images using the native verification API.

    Fail closed unless verified_files returns explicit full S3 keys and hashes.
    This deliberately does not infer the metadata schema or invent key paths.
    """
    meta = native.metadata(s3, bucket, lock, page)
    verified = native.verified_files(s3, bucket, lock, page, meta)
    if not isinstance(verified, dict):
        raise ValueError('Unexpected native.verified_files result type')
    # Support known semantic role aliases, but never fabricate a missing record.
    aliases = {'observed': ('returned_aligned', 'observed'),
               'reviewed_seed': ('authoritative_mask', 'reviewed_seed')}
    out = {}
    for role, names in aliases.items():
        item = next((verified[n] for n in names if n in verified), None)
        if not isinstance(item, dict):
            raise ValueError('Native verified_files must provide key/hash records for '+role)
        key = item.get('key')
        digest = item.get('sha256')
        if not isinstance(key, str) or not key.startswith(SOURCE_PREFIX):
            raise ValueError('Invalid verified source key for '+role)
        if not HEX.fullmatch(str(digest)):
            raise ValueError('Missing verified source digest for '+role)
        out[role] = {'key': key, 'sha256': digest}
    return out


def _equal_observed(observed, ref):
    if ref.dtype == np.uint8:
        return np.array_equal(observed, ref)
    if ref.dtype == np.float32:
        # Builder stores native uint8 obs; this branch is compatibility only.
        return np.array_equal(observed.astype(np.float32)/255.0, ref)
    raise ValueError('Unexpected observed channel dtype')


def make_verified_image_index(s3_factory, bucket):
    """Return verified_image_index(dataset_id, page) without custom callbacks."""
    @lru_cache(maxsize=128)
    def verified_image_index(dataset_id, page):
        dataset_id, page = str(dataset_id), str(page)
        if not HEX.fullmatch(dataset_id) or not page or '/' in page or '..' in page:
            raise ValueError('Invalid dataset/page')
        s3 = s3_factory()
        release = cohort.committed(s3, bucket, dataset_id)
        name = f'observable_channel_cache/{page}/observable_channels.npz'
        if name not in release['files']:
            raise ValueError('Page not in committed P_PRINT release')
        key = cohort.DATASETS + dataset_id + '/' + name
        raw = _read(s3, bucket, key, release['files'][name])
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            if 'obs' not in z.files or 'mask' not in z.files:
                raise ValueError('Committed channels lack obs/mask')
            observed_ref, mask_ref = z['obs'].copy(), z['mask'].copy()
        if observed_ref.ndim != 2 or observed_ref.shape != mask_ref.shape:
            raise ValueError('Invalid observable shape')
        matches = []
        locks = _candidates(s3, bucket, page)
        for lock in locks:
            # Invalid metadata is an error, not proof of a nonmatch.
            records = _source_records(s3, bucket, lock, page)
            observed = _decode(_read(s3, bucket, **_object_args(records['observed'])))
            seed = _decode(_read(s3, bucket, **_object_args(records['reviewed_seed'])))
            if observed.shape != observed_ref.shape or seed.shape != observed.shape:
                continue
            if not _equal_observed(observed, observed_ref):
                continue
            prepared = np.asarray(prepare_mask(seed))
            if prepared.shape != mask_ref.shape:
                continue
            if np.array_equal(prepared > 0, mask_ref > 0):
                matches.append(records)
        if len(matches) != 1:
            raise RuntimeError(f'{dataset_id}/{page}: expected exactly one verified '
                               f'source match; found {len(matches)} among {len(locks)} candidates')
        return matches[0]
    return verified_image_index


def _object_args(record):
    return {'key': record['key'], 'expected': record['sha256']}
