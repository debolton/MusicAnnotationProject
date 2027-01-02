"""Reference-only S3 cohorts of committed p_remove datasets; no data is copied."""
import io
import json
import re

import pandas as pd
import pyarrow.parquet as pq

from . import premove_spec as spec

DATASETS = 'music_annotation_evidence/v89_p_remove/datasets/'
COHORTS = 'music_annotation_evidence/v89_p_remove/cohorts/'
HEX = re.compile('^[a-f0-9]{64}$')
LABEL_NAMES = {0: 'REMOVE', 1: 'PROTECT', 2: 'RECONSTRUCT', 3: 'UNCERTAIN'}
REQUIRED_FILES = ('dataset_manifest.json', 'observable_lock.json', 'candidate_predictors.parquet',
                  'incumbent_audit.parquet', 'candidate_labels.parquet')
MIN_GROUPS = 3
OOF_GROUPS = 10
MAX_OBJECT = 250_000_000


from app.common import canonical_json as canonical, sha256_bytes as sha


def get(s3, bucket, key, expected=None):
    obj = s3.get_object(Bucket=bucket, Key=key)
    if obj.get('ContentLength', 0) > MAX_OBJECT:
        raise ValueError('Oversized S3 object')
    raw = obj['Body'].read(MAX_OBJECT + 1)
    if len(raw) > MAX_OBJECT or (expected and sha(raw) != expected):
        raise ValueError('SHA mismatch ' + key)
    return raw


def committed(s3, bucket, dataset_id):
    if not HEX.fullmatch(dataset_id):
        raise ValueError('Invalid dataset ID')
    base = DATASETS + dataset_id + '/'
    raw = get(s3, bucket, base + 'COMMIT.json')
    commit = json.loads(raw)
    files = commit.get('files', {})
    if commit.get('schema') != 'a5-build-only-v1' or any(n not in files for n in REQUIRED_FILES):
        raise ValueError('Missing committed inputs')
    manifest = json.loads(get(s3, bucket, base + 'dataset_manifest.json', files['dataset_manifest.json']))
    if (manifest.get('schema') != 'v89-premove-dataset-v1' or
            manifest.get('status') != 'BUILD_COMPLETE_TRAINING_BLOCKED' or
            manifest.get('development_only') is not True or
            not isinstance(manifest.get('source_group_intended_uses'), dict) or
            not manifest['source_group_intended_uses'] or
            any(value != 'model_training'
                for value in manifest['source_group_intended_uses'].values())):
        raise ValueError('Dataset is not a trainable p_remove build')
    pprint_run_id = manifest.get('pprint_run_id')
    if pprint_run_id is not None and (
            not isinstance(pprint_run_id, str) or not HEX.fullmatch(pprint_run_id)):
        raise ValueError('Invalid p_print challenger identity in p_remove dataset')
    lock = json.loads(get(s3, bucket, base + 'observable_lock.json', files['observable_lock.json']))
    if lock.get('truth_read') is not False or manifest.get('observable_lock_sha256') != files['observable_lock.json']:
        raise ValueError('Observable lock is inconsistent')
    if lock.get('pprint_run_id') != pprint_run_id:
        raise ValueError('p_print challenger identity differs between p_remove dataset and lock')
    if (not isinstance(lock.get('pages'), list) or not lock['pages']
            or len({row.get('page') for row in lock['pages'] if isinstance(row, dict)})
            != len(lock['pages'])
            or any(not isinstance(row, dict)
                   or not isinstance(row.get('source_group'), str)
                   or row.get('intended_use') != 'model_training'
                   or manifest['source_group_intended_uses'].get(row.get('source_group')) != 'model_training'
                   for row in lock['pages'])):
        raise ValueError('Source-purpose provenance is missing or invalid')
    if lock.get('spec_lock_id') != spec.spec_lock_id():
        raise ValueError('Dataset was built under a different p_remove specification')
    predictors = get(s3, bucket, base + 'candidate_predictors.parquet', files['candidate_predictors.parquet'])
    get(s3, bucket, base + 'incumbent_audit.parquet', files['incumbent_audit.parquet'])
    columns = set(pq.read_schema(io.BytesIO(predictors)).names)
    spec.validate_predictors(columns - {'page', 'source_group', 'y', 'x', 'component_id', 'candidate_id'})
    labels = pd.read_parquet(io.BytesIO(get(s3, bucket, base + 'candidate_labels.parquet',
                                            files['candidate_labels.parquet'])))
    needed = {'candidate_id', 'page', 'source_group', 'y', 'x', 'label'}
    if not needed.issubset(labels.columns) or labels[list(needed)].isna().any().any():
        raise ValueError('Missing label fields')
    if labels.duplicated(['page', 'y', 'x']).any() or not labels.label.isin(list(LABEL_NAMES)).all():
        raise ValueError('Duplicate coordinates or invalid label')
    if len(labels) != manifest.get('candidates'):
        raise ValueError('Label count differs from candidate manifest')
    if labels.groupby('page').source_group.nunique().gt(1).any():
        raise ValueError('Page belongs to multiple source groups')
    locked_groups = {row['page']: row['source_group'] for row in lock['pages']}
    for page, group in labels[['page', 'source_group']].drop_duplicates().itertuples(index=False, name=None):
        if locked_groups.get(str(page)) != str(group):
            raise ValueError('Source-purpose provenance does not match candidate labels')
    return {'dataset_id': dataset_id, 'commit_sha256': sha(raw), 'lock_sha256': files['observable_lock.json'],
            'manifest': manifest, 'observable_lock': lock, 'labels': labels}


def summary(labels):
    counts = labels.label.value_counts().to_dict()
    return {'pages': int(labels.page.nunique()), 'source_groups': int(labels.source_group.nunique()),
            'source_group_names': sorted(labels.source_group.astype(str).unique().tolist()),
            'candidates': len(labels),
            'label_counts': {name: int(counts.get(code, 0)) for code, name in LABEL_NAMES.items()}}


def inspect_dataset(s3, bucket, dataset_id):
    release = committed(s3, bucket, dataset_id)
    result = summary(release['labels'])
    counts = result['label_counts']
    return {'dataset_id': dataset_id, **result,
            'operator_source_sha256': release['manifest'].get('operator_source_sha256'),
            'cohort_eligible': counts['REMOVE'] > 0 and sum(v for k, v in counts.items() if k != 'REMOVE') > 0,
            'training_authorised': False}


def observed_hashes(release):
    for row in release['observable_lock'].get('pages', []):
        digest = row.get('observed_sha256')
        if not isinstance(digest, str) or not HEX.fullmatch(digest):
            raise ValueError(f"{release['dataset_id']}/{row.get('page')}: observed image identity missing")
        yield row['page'], digest


def assemble(s3, bucket, ids):
    if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or len(ids) != len(set(ids)):
        raise ValueError('Distinct datasets required')
    releases = [committed(s3, bucket, i) for i in sorted(ids)]
    identities = {(r['manifest']['operator_source_sha256'], r['observable_lock']['operator_bundle_id'],
                   r['observable_lock']['p_print_bundle_id'], r['observable_lock']['remove_bundle_id'],
                   r['manifest'].get('pprint_run_id'))
                  for r in releases}
    if len(identities) != 1:
        raise ValueError('Datasets were built with different frozen operator or bundle identities')
    seen = {}
    for r in releases:
        for page, digest in observed_hashes(r):
            if digest in seen:
                raise ValueError(f'Duplicate observed page content: {seen[digest]} and {r["dataset_id"]}/{page}')
            seen[digest] = f'{r["dataset_id"]}/{page}'
    labels = pd.concat([r['labels'].assign(dataset_id=r['dataset_id']) for r in releases], ignore_index=True)
    result = summary(labels)
    if result['source_groups'] < MIN_GROUPS:
        raise ValueError(f"At least {MIN_GROUPS} distinct source groups are required; selected datasets "
                         f"contain {result['source_groups']}. Different datasets can share a source group.")
    present = {n for n, c in result['label_counts'].items() if c}
    if 'REMOVE' not in present or len(present) < 2:
        raise ValueError('REMOVE and at least one non-REMOVE label are required')
    operator, bundle, print_bundle, remove_bundle, pprint_run_id = next(iter(identities))
    definition = {'schema': 'premove-cohort-v1', 'spec_lock_id': spec.spec_lock_id(),
                  'datasets': [{'dataset_id': r['dataset_id'], 'commit_sha256': r['commit_sha256'],
                                'observable_lock_sha256': r['lock_sha256']} for r in releases],
                  'operator': {'source_sha256': operator, 'bundle_id': bundle,
                               'p_print_bundle_id': print_bundle, 'remove_bundle_id': remove_bundle},
                  'pprint_run_id': pprint_run_id,
                  **{k: v for k, v in result.items() if k != 'source_group_names'},
                  'enough_groups_for_grouped_oof': result['source_groups'] >= OOF_GROUPS,
                  'role': 'DEVELOPMENT_ONLY', 'no_array_copy': True}
    if pprint_run_id is not None:
        definition['pprint_run_id'] = pprint_run_id
    return sha(canonical(definition)), definition, labels


def create(s3, bucket, ids):
    cid, definition, _ = assemble(s3, bucket, ids)
    key = COHORTS + cid + '/cohort.json'
    raw = canonical(definition)
    try:
        if get(s3, bucket, key) != raw:
            raise ValueError('Cohort mismatch')
    except Exception as exc:
        if getattr(exc, 'response', {}).get('Error', {}).get('Code') not in ('NoSuchKey', '404'):
            raise
        s3.put_object(Bucket=bucket, Key=key, Body=raw, IfNoneMatch='*')
    return {'cohort_id': cid, **definition}


def load(s3, bucket, cid):
    if not HEX.fullmatch(cid):
        raise ValueError('Invalid cohort')
    stored = json.loads(get(s3, bucket, COHORTS + cid + '/cohort.json'))
    got, rebuilt, labels = assemble(s3, bucket, [d['dataset_id'] for d in stored['datasets']])
    if got != cid or rebuilt != stored:
        raise ValueError('Cohort changed')
    return {'cohort_id': cid, **stored, 'source_group_names': summary(labels)['source_group_names']}
