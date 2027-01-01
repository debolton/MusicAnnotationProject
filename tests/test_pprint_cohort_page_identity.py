import hashlib
import io
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from app.pprint_training import pprint_cohorts as cohorts


class MissingKey(Exception):
    response = {'Error': {'Code': 'NoSuchKey'}}


class PreconditionFailed(Exception):
    response = {'Error': {'Code': 'PreconditionFailed'}}


class Storage:
    def __init__(self):
        self.objects = {}

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise MissingKey(Key)
        raw = self.objects[Key]
        return {'Body': io.BytesIO(raw), 'ContentLength': len(raw)}

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch):
        assert IfNoneMatch == '*'
        if Key in self.objects:
            raise PreconditionFailed(Key)
        self.objects[Key] = Body


def image_digest(value):
    image = np.full((2, 2), value, dtype=np.uint8)
    digest = hashlib.sha256()
    digest.update(str(image.dtype).encode())
    digest.update(str(image.shape).encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


@pytest.fixture
def releases(monkeypatch):
    result = {}
    for index, letter in enumerate('abc'):
        dataset_id = letter * 64
        group = f'group-{index}'
        rows = pd.DataFrame([
            {'page': 'page-0001', 'source_group': group, 'y': 0, 'x': label, 'label': label}
            for label in (0, 1)
        ])
        result[dataset_id] = {
            'dataset_id': dataset_id, 'stable': rows, 'eligible': rows.copy(),
            'commit_sha256': f'commit-{letter}', 'lock_sha256': f'lock-{letter}',
            'observable_lock': {'pages': [{
                'page': 'page-0001', 'source_group': group,
                'intended_use': 'model_training',
                'observable_semantic_hashes': {'obs': image_digest(index)},
            }]},
            'source_group_purposes': {group: 'model_training'},
        }
    monkeypatch.setattr(cohorts, 'committed', lambda s3, bucket, dataset_id: result[dataset_id])
    return result


def test_same_page_names_with_different_contents_create_and_reload(releases):
    s3 = Storage()
    result = cohorts.create(s3, 'bucket', list(releases))
    assert result['pages'] == 3
    assert set(result['source_group_intended_uses'].values()) == {'model_training'}
    definition, _, stable, eligible = cohorts.load(s3, 'bucket', result['cohort_id'])
    assert definition['pages'] == 3
    assert len(stable[['dataset_id', 'page']].drop_duplicates()) == 3
    assert len(eligible[['dataset_id', 'page']].drop_duplicates()) == 3


def test_identical_contents_with_different_names_are_rejected(releases):
    first, second = list(releases.values())[:2]
    second['stable'].loc[:, 'page'] = 'another-name'
    second['eligible'].loc[:, 'page'] = 'another-name'
    record = second['observable_lock']['pages'][0]
    record['page'] = 'another-name'
    record['observable_semantic_hashes']['obs'] = first['observable_lock']['pages'][0]['observable_semantic_hashes']['obs']
    with pytest.raises(ValueError, match='Duplicate observed page content.*page-0001.*another-name'):
        cohorts.create(Storage(), 'bucket', list(releases))


def test_identical_contents_within_one_dataset_are_rejected(releases):
    release = next(iter(releases.values()))
    for frame_name in ('stable', 'eligible'):
        extra = release[frame_name].copy()
        extra.loc[:, 'page'] = 'another-name'
        release[frame_name] = pd.concat([release[frame_name], extra], ignore_index=True)
    record = release['observable_lock']['pages'][0]
    release['observable_lock']['pages'].append({**record, 'page': 'another-name'})
    with pytest.raises(ValueError, match='Duplicate observed page content'):
        cohorts.create(Storage(), 'bucket', list(releases))


@pytest.mark.parametrize('bad_digest', [None, '', 'not-a-digest'])
def test_missing_or_invalid_content_identity_is_rejected(releases, bad_digest):
    next(iter(releases.values()))['observable_lock']['pages'][0]['observable_semantic_hashes']['obs'] = bad_digest
    with pytest.raises(ValueError, match='observed image identity missing'):
        cohorts.create(Storage(), 'bucket', list(releases))


def test_preexisting_cohort_with_duplicate_contents_still_loads(releases):
    s3 = Storage()
    for index, release in enumerate(releases.values()):
        page = f'legacy-page-{index}'
        release['stable'].loc[:, 'page'] = page
        release['eligible'].loc[:, 'page'] = page
        record = release['observable_lock']['pages'][0]
        record['page'] = page
        record['observable_semantic_hashes']['obs'] = image_digest(0)
    cid, definition, *_ = cohorts.assemble(s3, 'bucket', list(releases), check_duplicate_content=False)
    s3.objects[cohorts.COHORTS + cid + '/cohort.json'] = json.dumps(definition).encode()

    loaded, *_ = cohorts.load(s3, 'bucket', cid)
    assert loaded == definition
    with pytest.raises(ValueError, match='Duplicate observed page content'):
        cohorts.create(s3, 'bucket', list(releases))


def test_cohort_reads_and_verifies_committed_content_identities(monkeypatch):
    s3 = Storage()
    trainer = types.ModuleType('app.pprint_training.pprint_trainer')
    trainer.CHANNELS = ('obs',)
    monkeypatch.setitem(sys.modules, 'app.pprint_training.pprint_trainer', trainer)
    ids = []
    for index, letter in enumerate('abc'):
        dataset_id = letter * 64
        ids.append(dataset_id)
        base = cohorts.DATASETS + dataset_id + '/'
        group = f'group-{index}'
        rows = pd.DataFrame([
            {'page': 'page-0001', 'source_group': group, 'y': 0, 'x': label, 'label': label}
            for label in (0, 1)
        ])
        lock = {'patch': 33, 'channels': ['obs'], 'pages': [{
            'page': 'page-0001', 'source_group': group,
            'observable_semantic_hashes': {'obs': image_digest(index)},
        }]}
        if index:
            lock['pages'][0]['intended_use'] = 'model_training'
        manifest = {'status': 'BUILD_COMPLETE_TRAINING_BLOCKED', 'eligible': 2, 'development_only': True}
        buffer = io.BytesIO()
        rows.to_parquet(buffer)
        files = {
            'dataset_manifest.json': json.dumps(manifest).encode(),
            'observable_lock.json': json.dumps(lock).encode(),
            'stable_training_sample.parquet': buffer.getvalue(),
            'eligible_pixel_manifest.parquet': buffer.getvalue(),
            'observable_channel_cache/page-0001/observable_channels.npz': b'archive',
        }
        for name, raw in files.items():
            s3.objects[base + name] = raw
        commit = {'schema': 'a5-build-only-v1',
                  'files': {name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()}}
        s3.objects[base + 'COMMIT.json'] = json.dumps(commit).encode()

    with pytest.raises(ValueError, match='invalid source-purpose provenance'):
        cohorts.create(s3, 'bucket', ids)
    assert cohorts.discoverable_details(s3, 'bucket', ids[0])['undesignated_source_groups'] == ['group-0']
    with pytest.raises(ValueError, match='valid, consistent'):
        cohorts.designate(s3, 'bucket', ids[0], {'group-0': 'unknown'})
    with pytest.raises(ValueError, match='valid, consistent'):
        cohorts.designate(s3, 'bucket', ids[0], {'other': 'model_training'})
    uses = {'group-0': 'model_training'}
    cohorts.designate(s3, 'bucket', ids[0], uses)
    cohorts.designate(s3, 'bucket', ids[0], uses)
    with pytest.raises(ValueError, match='different designation'):
        cohorts.designate(s3, 'bucket', ids[0], {'group-0': 'pprint_comparison'})
    assert cohorts.discoverable_details(s3, 'bucket', ids[0])['source_group_intended_uses'] == uses
    created = cohorts.create(s3, 'bucket', ids)
    assert created['datasets'][0]['source_designation_sha256'] == hashlib.sha256(
        s3.objects[cohorts.DESIGNATIONS + ids[0] + '.json']).hexdigest()
    assert cohorts.load(s3, 'bucket', created['cohort_id'])[0]['pages'] == 3
    designation_key = cohorts.DESIGNATIONS + ids[0] + '.json'
    original = s3.objects[designation_key]
    changed = json.loads(original)
    changed['observable_lock_sha256'] = '0' * 64
    s3.objects[designation_key] = json.dumps(changed).encode()
    with pytest.raises(ValueError, match='Invalid source designation'):
        cohorts.load(s3, 'bucket', created['cohort_id'])
    s3.objects[designation_key] = original
    lock_key = cohorts.DATASETS + ids[0] + '/observable_lock.json'
    s3.objects[lock_key] += b' '
    with pytest.raises(ValueError, match='SHA mismatch'):
        cohorts.create(s3, 'bucket', ids)


def test_designation_cannot_override_existing_source_purpose():
    lock = {'pages': [
        {'page': 'one', 'source_group': 'group', 'intended_use': 'pprint_comparison'},
        {'page': 'two', 'source_group': 'group'},
    ]}
    s3 = Storage()
    dataset_id = 'a' * 64
    base = cohorts.DATASETS + dataset_id + '/'
    raw = json.dumps(lock).encode()
    s3.objects[base + 'observable_lock.json'] = raw
    s3.objects[base + 'COMMIT.json'] = json.dumps({
        'schema': 'a5-build-only-v1',
        'files': {'observable_lock.json': hashlib.sha256(raw).hexdigest()},
    }).encode()
    with pytest.raises(ValueError, match='valid, consistent'):
        cohorts.designate(s3, 'bucket', dataset_id, {'group': 'model_training'})
    cohorts.designate(s3, 'bucket', dataset_id, {'group': 'pprint_comparison'})
    with pytest.raises(ValueError, match='reserved'):
        cohorts.assert_training_purposes({'source_group_intended_uses': {'group': 'pprint_comparison'}})
