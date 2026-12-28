import hashlib
import io
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

from app.pprint_training import pprint_cohorts as cohorts
from app.pprint_training import pprint_final_training as final
from app.pprint_training import pprint_v82f_assessment


DEV = 'c' * 64
AUX = 'd' * 64
RUN = 'e' * 64


class Storage:
    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        assert not Key.startswith(final.GOLD_STANDARD_PREFIX)
        if kwargs.get('IfNoneMatch') == '*' and Key in self.objects:
            raise RuntimeError('Object already exists')
        self.objects[Key] = Body

    def get_object(self, *, Bucket, Key):
        assert not Key.startswith(final.GOLD_STANDARD_PREFIX)
        body = self.objects[Key]
        return {'Body': io.BytesIO(body), 'ContentLength': len(body)}


@pytest.mark.parametrize('groups,accepted', [
    (['a', 'a', 'b'], False),
    (['a', 'b', 'c'], True),
])
def test_cohort_counts_source_groups_not_datasets(monkeypatch, groups, accepted):
    ids = ['a' * 64, 'b' * 64, 'c' * 64]
    releases = {}
    for index, (dataset_id, group) in enumerate(zip(ids, groups)):
        rows = pd.DataFrame([{'page': f'p{index}', 'source_group': group,
                              'y': 0, 'x': label, 'label': label}
                             for label in (0, 1)])
        releases[dataset_id] = {'dataset_id': dataset_id, 'stable': rows, 'eligible': rows,
                                'commit_sha256': 'commit', 'lock_sha256': 'lock',
                                'observable_lock': {'pages': [{
                                    'page': f'p{index}', 'source_group': group,
                                    'observable_semantic_hashes': {
                                        'obs': hashlib.sha256(f'p{index}'.encode()).hexdigest()
                                    }
                                }]}}
    monkeypatch.setattr(cohorts, 'committed', lambda s3, bucket, dataset_id: releases[dataset_id])
    if accepted:
        _, definition, *_ = cohorts.assemble(None, 'bucket', ids)
        assert definition['source_groups'] == 3
    else:
        with pytest.raises(ValueError, match='selected datasets contain 2'):
            cohorts.assemble(None, 'bucket', ids)


def test_dataset_inspection_lists_stable_source_groups(monkeypatch):
    from app.pprint_training import pprint_training_service as service
    stable = pd.DataFrame([{'page': 'p1', 'source_group': 'b', 'label': 0},
                           {'page': 'p2', 'source_group': 'a', 'label': 1},
                           {'page': 'p3', 'source_group': 'b', 'label': 1}])
    monkeypatch.setattr(service, 'dataset_info', lambda *args: (None, None, None, None, stable))
    result = service.inspect(None, 'bucket', 'dataset')
    assert result['source_groups'] == 2
    assert result['source_group_names'] == ['a', 'b']


@pytest.fixture
def inputs(monkeypatch):
    s3 = Storage()
    releases = []
    frames = {}
    for ds, cid, groups in [('a' * 64, DEV, ['devA', 'devB', 'devC']),
                            ('b' * 64, AUX, ['calA', 'calB', 'select'])]:
        rows = [{'dataset_id': ds, 'page': group, 'source_group': group,
                 'y': 0, 'x': x, 'label': label}
                for group in groups for x, label in enumerate([1] * 32 + [0, 2])]
        eligible = pd.DataFrame(rows)
        stable = eligible[eligible.label.isin([0, 1])].copy()
        pages = [{'page': group, 'source_group': group,
                  'observable_semantic_hashes': {'obs': hashlib.sha256(group.encode()).hexdigest()}}
                 for group in groups]
        lock = json.dumps({'pages': pages}).encode()
        files = {'observable_lock.json': hashlib.sha256(lock).hexdigest()}
        s3.objects[cohorts.DATASETS + ds + '/observable_lock.json'] = lock
        release = {'dataset_id': ds, 'files': files, 'eligible': eligible.drop(columns='dataset_id')}
        releases.append(release)
        frames[cid] = ({'role': 'DEVELOPMENT_ONLY'}, [release], stable, eligible)
    monkeypatch.setattr(cohorts, 'load', lambda s3, bucket, cid: frames[cid])
    monkeypatch.setattr(pprint_v82f_assessment, 'verify_oof_frame', lambda *args: args[-1])
    base = cohorts.RUNS + RUN + '/'
    summary = json.dumps({'run_id': RUN, 'cohort_id': DEV, 'status': 'DEVELOPMENT_OOF_SCORED'}).encode()
    oof = io.BytesIO()
    pd.DataFrame({'x': [0]}).to_parquet(oof)
    files = {'development_summary.json': hashlib.sha256(summary).hexdigest(),
             'tables/oof_predictions.parquet': hashlib.sha256(oof.getvalue()).hexdigest()}
    s3.objects[base + 'development_summary.json'] = summary
    s3.objects[base + 'tables/oof_predictions.parquet'] = oof.getvalue()
    s3.objects[base + 'COMMIT.json'] = json.dumps({'schema': 'pprint-development-run-v1', 'files': files}).encode()
    return s3, frames, releases


def test_preflight_separates_all_roles(inputs):
    s3, _, _ = inputs
    report, _, train, calibration, selection = final.inspect_inputs(
        s3, 'bucket', DEV, AUX, ['calA', 'calB'], ['select'], RUN)
    assert set(train.source_group) == {'devA', 'devB', 'devC'}
    assert set(calibration.source_group) == {'calA', 'calB'}
    assert set(calibration.label) == {0, 1}
    assert set(selection.source_group) == {'select'}
    assert 2 in selection.label.values
    assert report['gold_standard_used'] is False


def test_preflight_rejects_overlaps_and_incomplete_assignment(inputs):
    s3, _, _ = inputs
    with pytest.raises(ValueError, match='overlap'):
        final.inspect_inputs(s3, 'bucket', DEV, AUX, ['calA'], ['calA', 'select'], RUN)
    with pytest.raises(ValueError, match='Assign every'):
        final.inspect_inputs(s3, 'bucket', DEV, AUX, ['calA'], ['select'], RUN)


def test_preflight_rejects_same_observation_under_different_group(inputs):
    s3, _, releases = inputs
    source = cohorts.DATASETS + releases[0]['dataset_id'] + '/observable_lock.json'
    target = cohorts.DATASETS + releases[1]['dataset_id'] + '/observable_lock.json'
    lock = json.loads(s3.objects[target])
    lock['pages'][0]['observable_semantic_hashes']['obs'] = json.loads(s3.objects[source])['pages'][0]['observable_semantic_hashes']['obs']
    raw = json.dumps(lock).encode()
    s3.objects[target] = raw
    releases[1]['files']['observable_lock.json'] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match='Identical observed page'):
        final.inspect_inputs(s3, 'bucket', DEV, AUX, ['calA', 'calB'], ['select'], RUN)


@pytest.mark.parametrize('separable,expected,cancel', [(True, 'FINAL_DEVELOPMENT_SCORED', False),
                                                       (False, 'FINAL_NO_FEASIBLE_THRESHOLD', False),
                                                       (True, None, True)])
def test_final_training_commits_one_model_and_separate_policy(inputs, monkeypatch, separable, expected, cancel):
    s3, _, _ = inputs
    import app.pprint_training as package
    fake_trainer = types.ModuleType('app.pprint_training.pprint_trainer')
    fake_trainer.CHANNELS = ('obs',)
    fake_trainer.padded = fake_trainer.patches = lambda *args: None
    fake_trainer.save_model = lambda model: b'checkpoint'
    fake_trainer.replay_model = lambda model, data, frame, provider, device, batch, **kwargs: np.zeros(len(frame))
    trained = []

    def train_fold(frame, provider, device, epochs, batch, **kwargs):
        trained.append(set(frame.source_group))
        return set(frame.source_group), [{'epoch': 1, 'mean_loss': .2}]

    def predict(model, frame, provider, device, batch, **kwargs):
        assert not model.intersection(frame.source_group)
        if kwargs.get('on_batch'):
            kwargs['on_batch'](len(frame), len(frame))
        if not separable:
            return np.full(len(frame), .5)
        return np.where(frame.label == 1, .9, np.where(frame.label == 0, .1, .5))

    fake_trainer.train_fold = train_fold
    fake_trainer.predict = predict
    fake_torch = types.ModuleType('torch')
    fake_torch.__version__ = 'test'
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    prepare = types.ModuleType('app.pprint_training.pprint_prepare')
    prepare.ready = lambda *args: {'ready': True}
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'app.pprint_training.pprint_trainer', fake_trainer)
    monkeypatch.setitem(sys.modules, 'app.pprint_training.pprint_prepare', prepare)
    monkeypatch.setattr(package, 'pprint_prepare', prepare, raising=False)

    class Provider:
        def __init__(self, *args, **kwargs):
            self.closed = False
        def close(self):
            self.closed = True

    monkeypatch.setattr('app.pprint_training.pprint_streaming_provider.StreamingPageProvider', Provider)
    if cancel:
        from app.pprint_training.pprint_jobs import TrainingCancelled
        cancelled = [False]
        def progress(**fields):
            if fields.get('stage') == 'calibrating_final':
                cancelled[0] = True
        with pytest.raises(TrainingCancelled):
            final.train_final(s3, 'bucket', DEV, auxiliary_cohort_id=AUX,
                              calibration_groups=['calA', 'calB'], threshold_groups=['select'],
                              development_run_id=RUN, epochs=1, batch=16,
                              progress=progress, should_cancel=lambda: cancelled[0])
        assert not any(key.startswith(final.FINAL_RUNS) for key in s3.objects)
        return
    result = final.train_final(s3, 'bucket', DEV, auxiliary_cohort_id=AUX,
                               calibration_groups=['calA', 'calB'], threshold_groups=['select'],
                               development_run_id=RUN, epochs=1, batch=16)
    assert trained == [{'devA', 'devB', 'devC'}]
    assert result['status'] == expected
    assert result['gold_standard_used'] is False
    assert result['promotion_authorised'] is False
    assert result['threshold_selection']['threshold'] is not None if separable else result['threshold_selection']['threshold'] is None
    saved = final.inspect_run(s3, 'bucket', result['run_id'])
    assert saved['status'] == expected
    prefix = final.FINAL_RUNS + result['run_id'] + '/'
    commit = json.loads(s3.objects[prefix + 'COMMIT.json'])
    assert {'model.pt', 'calibrator.joblib', 'threshold.json', 'replay.parquet',
            'threshold_predictions.parquet', 'summary.json'} <= set(commit['files'])
    scores = pd.read_parquet(io.BytesIO(s3.objects[prefix + 'threshold_predictions.parquet']))
    assert set(scores.source_group) == {'select'}
    if not separable:
        assert scores.decision.eq('UNCERTAIN').all()
