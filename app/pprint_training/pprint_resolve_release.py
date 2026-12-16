"""Verified committed P_PRINT release resolver for Step 5.

The P_PRINT release itself commits eligible truth and observable channels, but
not necessarily observed PNG and reviewed undilated seed PNG. Those must be
provided by an independently verified source-image index. Never infer their
identity from a page name or a later A5 release.
"""
from __future__ import annotations
import json,re
from functools import lru_cache
from . import pprint_cohorts as cohort

HEX=re.compile(r'^[0-9a-f]{64}$')


def make_resolve_release(s3_factory,bucket,*,image_index=None):
    """Return resolve_release(dataset_id) for pprint_assessment_loaders.make_loaders.

    image_index: callable(dataset_id, page) -> dict with
      observed: {key: FULL_S3_KEY, sha256: 64-character digest}
      reviewed_seed: {key: FULL_S3_KEY, sha256: 64-character digest}

    The image index must be derived from verified original committed evidence,
    not from the P_PRINT observable NPZ or an assumed filename.
    """
    @lru_cache(maxsize=128)
    def resolve_release(dataset_id):
        if not HEX.fullmatch(str(dataset_id)):
            raise ValueError('Invalid dataset ID')
        s3=s3_factory()
        release=cohort.committed(s3,bucket,str(dataset_id))
        base=cohort.DATASETS+str(dataset_id)+'/'
        files=release['files']
        eligible_name='eligible_pixel_manifest.parquet'
        if eligible_name not in files:
            raise ValueError('Committed release lacks eligible truth manifest')
        pages={}
        for page in sorted(release['eligible'].page.astype(str).unique()):
            channel_name=f'observable_channel_cache/{page}/observable_channels.npz'
            if channel_name not in files:
                raise ValueError(f'{page}: committed channel archive missing')
            if image_index is None:
                raise RuntimeError(
                    'Committed P_PRINT release contains truth and observable channels, '
                    'but no verified observed/undilated-seed image mapping was '
                    'established. Supply image_index from original committed evidence.'
                )
            item=image_index(str(dataset_id),page)
            if not isinstance(item,dict):raise ValueError('Invalid image-index record')
            for role in ('observed','reviewed_seed'):
                record=item.get(role)
                if not isinstance(record,dict) or not isinstance(record.get('key'),str) \
                        or not HEX.fullmatch(str(record.get('sha256',''))):
                    raise ValueError(f'{page}: unverified {role} identity')
                if not record['key'].startswith('music_annotation_evidence/'):
                    raise ValueError(f'{page}: {role} key outside evidence namespace')
            pages[page]={role:dict(item[role]) for role in ('observed','reviewed_seed')}
        return {'dataset_id':str(dataset_id),
                'commit_sha256':release['commit_sha256'],
                'pages':pages,
                'eligible':{'key':base+eligible_name,
                            'sha256':files[eligible_name]}}
    return resolve_release


def make_truth_only_resolver(s3_factory,bucket):
    """Resolve authoritative truth now, without pretending image evidence exists."""
    @lru_cache(maxsize=128)
    def resolve(dataset_id):
        release=cohort.committed(s3_factory(),bucket,str(dataset_id))
        name='eligible_pixel_manifest.parquet'
        return {'dataset_id':str(dataset_id), 'commit_sha256':release['commit_sha256'],
                'eligible':{'key':cohort.DATASETS+str(dataset_id)+'/'+name,
                            'sha256':release['files'][name]}, 'pages':{}}
    return resolve
