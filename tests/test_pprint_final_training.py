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
from app.pprint_training import pprint_final_assessment


DEV = 'c' * 64
AUX = 'd' * 64
RUN = 'e' * 64
EVALUATION = 'f' * 64
FINAL_RUN = '1' * 64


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
                                'source_group_purposes': {group: 'model_training'},
                                'observable_lock': {'pages': [{
                                    'page': f'p{index}', 'source_group': group,
                                    'intended_use': 'model_training',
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
        uses = ({group: 'pprint_final_cnn' for group in groups} if cid == DEV else
                {group: ('pprint_calibration' if group.startswith('cal') else 'pprint_threshold')
                 for group in groups})
        pages = [{'page': group, 'source_group': group, 'intended_use': uses[group],
                  'observable_semantic_hashes': {'obs': hashlib.sha256(group.encode()).hexdigest()}}
                 for group in groups]
        lock = json.dumps({'pages': pages}).encode()
        files = {'observable_lock.json': hashlib.sha256(lock).hexdigest()}
        s3.objects[cohorts.DATASETS + ds + '/observable_lock.json'] = lock
        release = {'dataset_id': ds, 'files': files, 'eligible': eligible.drop(columns='dataset_id')}
        releases.append(release)
        frames[cid] = ({'role': 'DEVELOPMENT_ONLY', 'source_group_intended_uses': uses},
                       [release], stable, eligible)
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


def test_combined_workflow_preflight_does_not_require_a_preexisting_oof_run(inputs):
    s3, _, _ = inputs
    report, _, train, calibration, selection = final.inspect_inputs(
        s3, 'bucket', DEV, AUX, ['calA', 'calB'], ['select'], None)
    assert report['development_run_id'] is None
    assert set(train.source_group) == {'devA', 'devB', 'devC'}
    assert set(calibration.source_group) == {'calA', 'calB'}
    assert set(selection.source_group) == {'select'}


def test_preflight_rejects_overlaps_and_incomplete_assignment(inputs):
    s3, _, _ = inputs
    with pytest.raises(ValueError, match='overlap'):
        final.inspect_inputs(s3, 'bucket', DEV, AUX, ['calA'], ['calA', 'select'], RUN)
    with pytest.raises(ValueError, match='Assign every'):
        final.inspect_inputs(s3, 'bucket', DEV, AUX, ['calA'], ['select'], RUN)


def test_preflight_requires_calibration_and_threshold_ingestion_purposes(inputs):
    s3, frames, _ = inputs
    aux_definition = frames[AUX][0]
    aux_definition['source_group_intended_uses']['calA'] = 'pprint_threshold'
    with pytest.raises(ValueError, match='Calibration groups must be designated'):
        final.inspect_inputs(s3, 'bucket', DEV, AUX, ['calA', 'calB'], ['select'], RUN)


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
        kwargs['on_diagnostics']({'phase': 'epoch_profile', 'epoch': 1, 'gpu_compute_seconds': 1.25})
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
                               development_run_id=RUN, epochs=1, batch=16, job_id='a' * 64)
    assert trained == [{'devA', 'devB', 'devC'}]
    assert result['status'] == expected
    timing_key = next(key for key in s3.objects if '/timings/' in key)
    timing = json.loads(s3.objects[timing_key])
    assert timing['training_phase'] == 'whole_model' and timing['gpu_compute_seconds'] == 1.25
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


@pytest.fixture
def final_assessment(inputs):
    s3, frames, _ = inputs
    dataset_id = '9' * 64
    rows = pd.DataFrame([
        {'dataset_id': dataset_id, 'page': 'test', 'source_group': 'evaluation',
         'y': 0, 'x': x, 'label': label}
        for x, label in enumerate([1, 1, 0, 2])
    ])
    lock = json.dumps({'pages': [{
        'page': 'test', 'source_group': 'evaluation',
        'intended_use': 'pprint_comparison',
        'observable_semantic_hashes': {'obs': hashlib.sha256(b'test').hexdigest()},
    }]}).encode()
    s3.objects[cohorts.DATASETS + dataset_id + '/observable_lock.json'] = lock
    release = {'dataset_id': dataset_id, 'files': {'observable_lock.json': hashlib.sha256(lock).hexdigest()},
               'eligible': rows.drop(columns='dataset_id')}
    frames[EVALUATION] = ({'role': 'DEVELOPMENT_ONLY',
                           'source_group_intended_uses': {'evaluation': 'pprint_comparison'}},
                          [release], rows[rows.label != 2], rows)
    summary = {'schema': 'pprint-final-development-v1', 'run_id': FINAL_RUN,
               'status': 'FINAL_DEVELOPMENT_SCORED', 'development_cohort_id': DEV,
               'auxiliary_cohort_id': AUX, 'training_groups': ['devA', 'devB', 'devC'],
               'calibration_groups': ['calA', 'calB'], 'threshold_groups': ['select']}

    def save(artifacts=None):
        files = {'summary.json': json.dumps(summary).encode(), **(artifacts or {})}
        prefix = final.FINAL_RUNS + FINAL_RUN + '/'
        s3.objects.update({prefix + name: data for name, data in files.items()})
        s3.objects[prefix + 'COMMIT.json'] = json.dumps({
            'schema': 'pprint-final-run-v1', 'run_id': FINAL_RUN,
            'files': {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        }).encode()

    save()
    return s3, frames, summary, save


def test_final_assessment_rejects_source_and_observation_overlap(final_assessment):
    s3, frames, _, _ = final_assessment
    result = pprint_final_assessment.inspect_inputs(s3, 'bucket', FINAL_RUN, EVALUATION)
    assert len(result[-1]) == 4
    with pytest.raises(ValueError, match='must differ'):
        pprint_final_assessment.inspect_inputs(s3, 'bucket', FINAL_RUN, AUX)
    eval_rows = frames[EVALUATION][-1]
    eval_rows.loc[:, 'source_group'] = 'calA'
    with pytest.raises(ValueError, match='source groups must not overlap'):
        pprint_final_assessment.inspect_inputs(s3, 'bucket', FINAL_RUN, EVALUATION)
    eval_rows.loc[:, 'source_group'] = 'evaluation'
    dev_release = frames[DEV][1][0]
    eval_release = frames[EVALUATION][1][0]
    dev_lock = json.loads(s3.objects[cohorts.DATASETS + dev_release['dataset_id'] + '/observable_lock.json'])
    key = cohorts.DATASETS + eval_release['dataset_id'] + '/observable_lock.json'
    lock = json.loads(s3.objects[key])
    lock['pages'][0]['observable_semantic_hashes']['obs'] = dev_lock['pages'][0]['observable_semantic_hashes']['obs']
    raw = json.dumps(lock).encode()
    s3.objects[key] = raw
    eval_release['files']['observable_lock.json'] = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match='Identical observed page'):
        pprint_final_assessment.inspect_inputs(s3, 'bucket', FINAL_RUN, EVALUATION)


def test_final_assessment_scores_saved_policy_and_checks_replay(final_assessment, monkeypatch):
    from pathlib import Path
    import joblib
    import sklearn
    from sklearn.isotonic import IsotonicRegression
    from app.pprint_training import pprint_streaming_provider
    from app.pprint_training import pprint_page_evidence

    s3, frames, summary, save = final_assessment
    sources = {}
    for name in ('pprint_trainer.py', 'pprint_streaming_provider.py', 'pprint_threshold.py'):
        path = Path(pprint_final_assessment.__file__).parent / name
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    policy = {'schema': 'pprint-final-threshold-v1', 'run_id': FINAL_RUN,
              'threshold': .6, 'minimum_component_pixels': 2, 'connectivity': 8,
              'target_precision': .995}
    summary.update(channels=['obs'], patch=33, checkpoint_replay_exact=True, threshold_selection=policy,
                   software={'source_sha256': sources, 'scikit_learn': sklearn.__version__})
    calibration = frames[AUX][-1]
    calibration = calibration[calibration.source_group.isin(['calA', 'calB']) & calibration.label.isin([0, 1])]
    calibration = calibration.sort_values(['source_group', 'dataset_id', 'page', 'y', 'x']).head(64)
    replay = calibration[['dataset_id', 'page', 'y', 'x']].copy()
    replay['raw_print'] = np.where(calibration.label.to_numpy() == 0, .1, .9)
    replay_file = io.BytesIO()
    replay.to_parquet(replay_file, index=False)
    calibrator = IsotonicRegression(out_of_bounds='clip').fit([0, 1], [0, 1])
    calibrator_file = io.BytesIO()
    joblib.dump(calibrator, calibrator_file)
    artifacts = {'model.pt': b'model', 'calibrator.joblib': calibrator_file.getvalue(),
                 'threshold.json': json.dumps(policy).encode(), 'replay.parquet': replay_file.getvalue()}
    save(artifacts)

    class Model:
        def load_state_dict(self, state, strict):
            assert state == 'checkpoint' and strict

    fake_trainer = types.ModuleType('app.pprint_training.pprint_trainer')
    fake_trainer.CHANNELS = ('obs',)
    fake_trainer.TopologyCNN = Model
    fake_trainer.padded = fake_trainer.patches = lambda *args: None
    fake_trainer.predict = lambda model, frame, provider, device, batch, **kwargs: np.where(frame.label == 0, .1, .9)
    monkeypatch.setitem(sys.modules, 'app.pprint_training.pprint_trainer', fake_trainer)
    monkeypatch.setitem(sys.modules, 'torch', types.SimpleNamespace(load=lambda *args, **kwargs: 'checkpoint'))

    class Provider:
        def __init__(self, *args, **kwargs):
            pass
        def close(self):
            pass

    monkeypatch.setattr(pprint_streaming_provider, 'StreamingPageProvider', Provider)
    audit_pages = [{
        'dataset_id': EVALUATION, 'page': 'test', 'outside_mask_drift': 0, 'nonprint_drift': 0,
        'changed_not_observed': 0, 'frozen_operator_replay_exact': True,
    }]
    monkeypatch.setattr(pprint_page_evidence, 'audit_pages', lambda frame, progress=None: audit_pages)
    monkeypatch.setattr(pprint_page_evidence, 'audit_components', lambda *args: {
        'components': [], 'components_complete': True,
    })
    def incumbent(frame):
        out = frame[['dataset_id', 'page', 'y', 'x']].copy()
        out['incumbent_print'] = [True, False, True, False]
        return out

    def truth(frame):
        return frame[['dataset_id', 'page', 'y', 'x', 'label']].rename(columns={'label': 'truth'})

    result = pprint_final_assessment.assess_final(s3, 'bucket', FINAL_RUN, EVALUATION, incumbent, truth)
    assert result['challenger']['true_print'] == 2
    assert result['challenger']['false_annotation'] == 0
    assert result['incumbent']['false_annotation'] == 1
    assert result['independent_validation'] == 'NOT_TESTED'
    assert result['promotion_authorised'] is False
    assert result['threshold_selection_target_precision'] == .995
    assert len(result['promotion_gateway']['development']['gates']) == 12
    assert len(result['promotion_gateway']['independent']['gates']) == 12
    assert result['promotion_gateway']['development']['gates'][0]['status'] == 'PASS'
    assert result['promotion_gateway']['development']['gates'][1]['status'] == 'PASS'
    assert result['promotion_gateway']['independent']['status'] == 'INSUFFICIENT_EVIDENCE'
    assert result['promotion_gateway']['independent']['pending_gates'] == [f'I{i}' for i in range(1, 13)]
    diagnostic = result['promotion_gateway']['independent_diagnostic']
    assert diagnostic['status'] == 'PROVISIONAL_NOT_AUTHENTICATED'
    assert diagnostic['gates'][2]['status'] == 'PASS'
    assert diagnostic['gates'][3]['status'] == 'PASS'
    assert diagnostic['gates'][4]['status'] == 'FAIL'
    assert diagnostic['gates'][6]['status'] == 'FAIL'
    assert diagnostic['gates'][9]['status'] == 'PASS'
    for stage in ('development', 'independent', 'independent_diagnostic'):
        gate_record = result['promotion_gateway'][stage]
        payload = {key: value for key, value in gate_record.items() if key != 'sha256'}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        assert gate_record['sha256'] == digest
    monkeypatch.setattr(pprint_page_evidence, 'audit_components', lambda *args: {
        'components': [], 'components_complete': False,
    })
    incomplete_components = pprint_final_assessment.assess_final(
        s3, 'bucket', FINAL_RUN, EVALUATION, incumbent, truth)
    provisional = incomplete_components['promotion_gateway']['independent_diagnostic']
    assert provisional['gates'][2]['status'] == 'PENDING'
    assert provisional['gates'][5]['status'] == 'PENDING'
    assert provisional['gates'][7]['checks']['group_ratio_and_catastrophe_safety'] is None
    monkeypatch.setattr(pprint_page_evidence, 'audit_components', lambda *args: {
        'components': [], 'components_complete': True,
    })
    audit_pages[0]['outside_mask_drift'] = 1
    drift_result = pprint_final_assessment.assess_final(s3, 'bucket', FINAL_RUN, EVALUATION, incumbent, truth)
    assert drift_result['promotion_gateway']['development']['gates'][1]['status'] == 'FAIL'
    audit_pages[0]['outside_mask_drift'] = 0
    no_policy = {**policy, 'threshold': None}
    summary['status'] = 'FINAL_NO_FEASIBLE_THRESHOLD'
    summary['threshold_selection'] = no_policy
    artifacts['threshold.json'] = json.dumps(no_policy).encode()
    save(artifacts)
    no_selection = pprint_final_assessment.assess_final(s3, 'bucket', FINAL_RUN, EVALUATION, incumbent, truth)
    assert no_selection['challenger']['true_print'] == 0
    assert no_selection['challenger']['false_annotation'] == 0
    summary['status'] = 'FINAL_DEVELOPMENT_SCORED'
    summary['threshold_selection'] = policy
    artifacts['threshold.json'] = json.dumps(policy).encode()
    save(artifacts)
    model_key = final.FINAL_RUNS + FINAL_RUN + '/model.pt'
    s3.objects[model_key] = b'tampered model'
    with pytest.raises(ValueError, match='SHA mismatch'):
        pprint_final_assessment.assess_final(s3, 'bucket', FINAL_RUN, EVALUATION, incumbent, truth)
    s3.objects[model_key] = artifacts['model.pt']
    replay['raw_print'] = .5
    replay_file = io.BytesIO()
    replay.to_parquet(replay_file, index=False)
    artifacts['replay.parquet'] = replay_file.getvalue()
    save(artifacts)
    with pytest.raises(ValueError, match='replay does not match'):
        pprint_final_assessment.assess_final(s3, 'bucket', FINAL_RUN, EVALUATION, incumbent, truth)


def test_final_assessment_job_routes(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.pprint_training import pprint_v82f_routes as routes

    calls = []
    def assess(s3, bucket, run_id, cohort_id, incumbent, truth, progress):
        calls.append((run_id, cohort_id))
        progress('SCORING_FINAL_MODEL', 4, 4, None)
        return {'run_id': run_id, 'promotion_authorised': False}

    monkeypatch.setattr(pprint_final_assessment, 'assess_final', assess)
    monkeypatch.setattr(routes._POOL, 'submit', lambda fn, *args: fn(*args))
    monkeypatch.setattr(routes, '_JOBS', {})
    app = FastAPI()
    app.include_router(routes.make_router(lambda: None, 'bucket', lambda frame: frame, lambda frame: frame))
    with TestClient(app) as client:
        assert client.post('/pprint-assessment/final/jobs', json={
            'final_run_id': 'invalid', 'evaluation_cohort_id': EVALUATION,
        }).status_code == 422
        response = client.post('/pprint-assessment/final/jobs', json={
            'final_run_id': FINAL_RUN, 'evaluation_cohort_id': EVALUATION,
        })
        assert response.status_code == 202
        job = client.get('/pprint-assessment/jobs/status/' + response.json()['job_id']).json()
        assert job['state'] == 'SUCCEEDED'
        assert job['result']['promotion_authorised'] is False
        assert calls == [(FINAL_RUN, EVALUATION)]
