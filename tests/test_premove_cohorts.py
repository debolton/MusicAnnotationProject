import hashlib
import io
import json

import pandas as pd
import pytest

from app.premove_training import premove_cohorts as cohorts
from app.premove_training import premove_spec as spec


class Missing(Exception):
    response = {'Error': {'Code': 'NoSuchKey'}}


class FakeS3:
    def __init__(self):
        self.objects = {}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise Missing(Key)
        raw = self.objects[Key]
        return {'ContentLength': len(raw), 'Body': io.BytesIO(raw)}

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.objects[Key] = Body


def parquet(frame):
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    return buffer.getvalue()


def put_dataset(s3, seed, groups, operator='op', observed=None, pprint_run_id=None):
    """Publish a minimal committed dataset; returns its ID."""
    rows = []
    for index, group in enumerate(groups):
        page = f'{seed}-p{index}'
        rows += [{'candidate_id': len(rows) + k, 'page': page, 'source_group': group, 'y': k, 'x': 0,
                  'label': k % 2} for k in range(4)]
    labels = pd.DataFrame(rows)
    predictors = labels[['page', 'source_group', 'y', 'x']].assign(candidate_id=labels.candidate_id,
                                                                    p_print=0.5, component_id=1)
    pages = [{'page': f'{seed}-p{i}', 'source_group': group,
              'intended_use': 'model_training',
              'observed_sha256': (observed or {}).get(i, hashlib.sha256(f'{seed}{i}'.encode()).hexdigest())}
             for i, group in enumerate(groups)]
    lock = {'truth_read': False, 'spec_lock_id': spec.spec_lock_id(), 'operator_bundle_id': 'b',
            'p_print_bundle_id': 'p', 'remove_bundle_id': 'r', 'pages': pages,
            'pprint_run_id': pprint_run_id}
    files = {'observable_lock.json': json.dumps(lock).encode(),
             'candidate_predictors.parquet': parquet(predictors),
             'incumbent_audit.parquet': parquet(labels[['page', 'y', 'x']]),
             'candidate_labels.parquet': parquet(labels)}
    digest = lambda raw: hashlib.sha256(raw).hexdigest()
    manifest = {'schema': 'v89-premove-dataset-v1', 'status': 'BUILD_COMPLETE_TRAINING_BLOCKED',
                'development_only': True, 'candidates': len(labels), 'operator_source_sha256': operator,
                'source_group_intended_uses': {group: 'model_training' for group in groups},
                'observable_lock_sha256': digest(files['observable_lock.json']),
                'pprint_run_id': pprint_run_id}
    files['dataset_manifest.json'] = json.dumps(manifest).encode()
    dataset_id = hashlib.sha256(seed.encode()).hexdigest()
    base = cohorts.DATASETS + dataset_id + '/'
    for name, raw in files.items():
        s3.objects[base + name] = raw
    s3.objects[base + 'COMMIT.json'] = json.dumps(
        {'schema': 'a5-build-only-v1', 'files': {n: digest(r) for n, r in files.items()}}).encode()
    return dataset_id


def test_cohort_is_created_and_reloaded_by_content_hash():
    s3 = FakeS3()
    ids = [put_dataset(s3, 'a', ['g1', 'g2']), put_dataset(s3, 'b', ['g3'])]
    cohort = cohorts.create(s3, 'bucket', ids)
    assert cohort['source_groups'] == 3 and cohort['label_counts']['REMOVE'] == 6
    assert cohorts.load(s3, 'bucket', cohort['cohort_id'])['cohort_id'] == cohort['cohort_id']


@pytest.mark.parametrize('case', ['groups', 'duplicate', 'operator'])
def test_cohort_rejections(case):
    s3 = FakeS3()
    if case == 'groups':
        ids = [put_dataset(s3, 'a', ['g1']), put_dataset(s3, 'b', ['g2'])]
    elif case == 'duplicate':
        same = {0: 'f' * 64}
        ids = [put_dataset(s3, 'a', ['g1', 'g2'], observed=same), put_dataset(s3, 'b', ['g3'], observed=same)]
    else:
        ids = [put_dataset(s3, 'a', ['g1', 'g2']), put_dataset(s3, 'b', ['g3'], operator='other')]
    with pytest.raises(ValueError):
        cohorts.create(s3, 'bucket', ids)


def test_cohort_rejects_different_pprint_lineages():
    s3 = FakeS3()
    ids = [
        put_dataset(s3, 'a', ['g1', 'g2'], pprint_run_id='a' * 64),
        put_dataset(s3, 'b', ['g3'], pprint_run_id='b' * 64),
    ]
    with pytest.raises(ValueError, match='different frozen operator or bundle identities'):
        cohorts.create(s3, 'bucket', ids)
