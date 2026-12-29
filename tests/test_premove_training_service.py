import numpy as np
import pandas as pd

from app.premove_training import premove_spec as spec
from app.premove_training import premove_training_service as service


def synthetic(groups=10, per_group=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(groups):
        for k in range(per_group):
            remove = k % 3 != 0
            row = {name: rng.normal() for name in spec.PREDICTOR_ALLOWLIST}
            row['p_print'] = rng.uniform(0, .1) if remove else rng.uniform(.9, 1)
            rows.append({**row, 'page': f'p{g}', 'source_group': f'g{g}', 'y': k // 6, 'x': k % 6,
                         'label': 0 if remove else 1, 'safe_remove': int(remove)})
    return pd.DataFrame(rows)


def test_folds_never_split_a_source_group():
    frame = synthetic()
    folds = service.fold_assignment(frame.source_group, 5)
    assert frame.groupby('source_group').apply(lambda d: folds[d.index].tolist().count(folds[d.index[0]]) == len(d)).all()


def test_oof_policy_removes_only_runs_and_reports_false_removes():
    frame = synthetic()
    folds, raw, calibrated = service.grouped_oof(frame, 5)
    assert set(folds) == set(range(5)) and calibrated.min() >= 0 and calibrated.max() <= 1
    evaluation = service.evaluate(frame, calibrated)
    pooled = evaluation['challenger_b1']['pooled']
    assert pooled['correct_remove'] > 300 and pooled['false_remove'] <= 3
    assert evaluation['challenger_b1']['status'] == 'EVALUATED'
    assert evaluation['incumbent_b0']['status'] == 'FROZEN_INCUMBENT_EVALUATED'
    assert evaluation['thresholds_frozen'] is False and set(evaluation['challenger_b1']['by_group']) == set(frame.source_group)


def test_grouped_oof_reuses_saved_folds_without_refitting():
    frame = synthetic()
    folds, raw, calibrated = service.grouped_oof(frame, 5)
    saved = {fold: raw[folds == fold] for fold in range(5)}
    models = []
    def should_not_fit(train, test):
        raise AssertionError('A verified fold should not be refit')
    resumed_folds, resumed_raw, resumed_calibrated = service.grouped_oof(
        frame, 5, fit_predict=should_not_fit, resume_raw=saved, models=models)
    assert np.array_equal(resumed_folds, folds)
    assert np.array_equal(resumed_raw, raw)
    assert np.array_equal(resumed_calibrated, calibrated)
    assert models == [None] * 5


def test_b1_records_only_new_fold_fit_timings():
    frame = synthetic()
    folds = service.fold_assignment(frame.source_group, 5)
    observed = []
    service.grouped_oof(frame, 5, fit_predict=lambda train, test: np.full(len(test), .5),
                        resume_raw={0: np.full(sum(folds == 0), .5)},
                        fit_timing=lambda fold, seconds: observed.append((fold, seconds)))
    assert [fold for fold, _ in observed] == [1, 2, 3, 4]
    assert all(seconds >= 0 for _, seconds in observed)


def test_b1_training_persists_fold_and_whole_model_timing(monkeypatch):
    import io
    from botocore.exceptions import ClientError
    from app import training_timing

    frame = synthetic().assign(dataset_id='d', candidate_id=lambda d: np.arange(len(d)))
    monkeypatch.setattr(service, 'load_frame', lambda *args: (
        {'enough_groups_for_grouped_oof': True}, frame))
    monkeypatch.setattr(service, 'saved', lambda *args: None)
    monkeypatch.setattr(service, '_read_fold', lambda *args: None)
    monkeypatch.setattr(service, '_save_fold', lambda *args: None)
    monkeypatch.setattr(service, 'publish', lambda *args: None)
    def fit_predict(frame, models):
        def fit(train, test):
            models.append(object())
            return np.full(len(test), .5)
        return fit
    monkeypatch.setattr(service, 'b1_fit_predict', fit_predict)
    monkeypatch.setattr(service, 'new_model', lambda: type('Model', (), {
        'fit': lambda self, x, y: self})())

    class Storage:
        def __init__(self):
            self.objects = {}
        def get_object(self, *, Bucket, Key):
            if Key not in self.objects:
                raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
            raw = self.objects[Key]
            return {'Body': io.BytesIO(raw), 'ContentLength': len(raw)}
        def put_object(self, *, Bucket, Key, Body, **kwargs):
            self.objects[Key] = Body
        def list_objects_v2(self, *, Bucket, Prefix, MaxKeys):
            return {'Contents': [{'Key': key} for key in self.objects if key.startswith(Prefix)],
                    'IsTruncated': False}

    s3 = Storage()
    updates = []
    result = service.train_oof(s3, 'bucket', 'a' * 64, report=lambda **fields: updates.append(fields))
    records = training_timing.read(s3, 'bucket', service.RUNS + result['run_id'] + '/timings/')['records']
    assert len(records) == 11
    assert {record['fold'] for record in records if record['training_phase'] == 'oof'} == set(range(1, 11))
    assert records[-1]['training_phase'] == 'whole_model'
    assert len({record['attempt_id'] for record in records}) == 1
    assert len([update for update in updates if 'training_timing_last_epoch' in update]) == 11


def test_singleton_candidates_are_not_removed():
    frame = pd.DataFrame({'page': 'p', 'source_group': 'g', 'y': [0, 5, 9, 9], 'x': [0, 5, 3, 4],
                          'label': 0, 'safe_remove': 0})
    removed, region = service.region_policy(frame, np.ones(4), 0.9)
    assert removed.tolist() == [False, False, True, True] and region[2] == region[3]


def test_patches_are_centred_and_padded_with_paper():
    frame = pd.DataFrame({'dataset_id': 'd', 'page': 'p', 'y': [0, 4], 'x': [0, 5], 'p_print': [1.0, 0.0],
                          'label': 0, 'source_group': 'g'})
    page = np.zeros((10, 10), np.uint8)
    stacks = service.page_stacks(frame, {('d', 'p'): page})
    patches = service.gather(frame, stacks, np.array([0, 1]))
    c = service.PATCH // 2
    assert patches.shape == (2, 3, 33, 33)
    assert patches[0, 1, c, c] == 1 and patches[0, 2, c, c] == 1 and patches[1, 1, c, c] == 1
    assert patches[0, 0, 0, 0] == 1 and patches[0, 0, c, c] == 0


def test_t1_runs_end_to_end():
    import pytest
    pytest.importorskip('torch')
    frame = synthetic(groups=4, per_group=40).assign(dataset_id='d')
    pages = {('d', f'p{g}'): np.full((20, 20), 255, np.uint8) for g in range(4)}
    scores = service.t1_fit_predict(frame, pages, epochs=1)(np.arange(80), np.arange(80, 160))
    assert scores.shape == (80,) and ((scores >= 0) & (scores <= 1)).all()


def test_wilson_upper_is_above_the_observed_rate():
    assert service.wilson_upper(0, 0) is None
    assert 0.01 < service.wilson_upper(1, 100) < 0.06


def test_gates_fail_on_false_removes_and_flag_unevaluated_gates():
    def m(removed, bad, regions, pages):
        return {'pages': pages, 'removed': removed, 'false_remove': bad, 'correct_remove': removed - bad,
                'remove_coverage': 0.5, 'catastrophic_regions': regions}
    evaluation = {'challenger_b1': {'pooled': m(1000, 20, 3, 9), 'by_group': {'a': m(500, 20, 3, 5), 'b': m(500, 0, 0, 2)}}}
    scored = service.score_gates(evaluation)
    assert scored['overall'] == 'FAIL' and 'catastrophic_regions' in scored['failed']
    status = {r['gate']: r['status'] for r in scored['results']}
    assert status['sparse_hard_negative_false_rate'] == 'NOT_EVALUATED' and status['false_to_true_ratio_per_group'] == 'PASS'


def test_cancelled_oof_stops_before_fitting():
    import pytest
    with pytest.raises(RuntimeError, match='Cancelled'):
        service.grouped_oof(synthetic(), 5, cancelled=lambda: True)


def test_oof_reports_fold_progress():
    seen = []
    service.grouped_oof(synthetic(), 5, report=lambda **f: seen.append(f))
    folds = [f['fold'] for f in seen if f.get('stage') == 'training_fold']
    assert folds == [1, 2, 3, 4, 5] and seen[-1]['stage'] == 'calibrating'


def test_catastrophic_regions_ignore_single_stray_pixels():
    import pandas as pd
    # Region A: 40 pixels, 1 false (stray). Region B: 40 pixels, 5 false (catastrophic).
    frame = pd.DataFrame({'page': 'p', 'source_group': 'g', 'y': 0, 'x': np.arange(100),
                          'label': [0] * 100})
    labels = np.zeros(100, int)
    labels[0] = 1
    labels[50:55] = 1
    frame['label'] = labels
    region = np.full(100, -1)
    region[:40], region[50:90] = 1, 2
    removed = region > 0
    out = service.metrics(frame, removed, region)
    assert out['regions_with_false_remove'] == 2 and out['catastrophic_regions'] == 1
    worst = service.worst_regions(frame, removed, region)
    assert [w['false_pixels'] for w in worst] == [5, 1] and worst[0]['catastrophic'] and not worst[1]['catastrophic']


def test_label_diagnostics_reports_shares_and_reference():
    frame = synthetic()
    report = service.label_diagnostics(frame)
    assert report['candidates'] == len(frame) and abs(sum(report['shares'].values()) - 1) < 1e-9
    assert 0 < report['incumbent_population_remove_share'] < 1


def test_t1_run_id_depends_on_budget():
    assert service.run_id('c', 't1') != service.run_id('c', 't1', 100_000, 3)
    assert service.run_id('c', 'b1') == service.run_id('c', 'b1', 100_000, 3)


def test_publish_stores_predictions_models_calibrators_and_manifest_before_result():
    frame = synthetic(groups=5).assign(dataset_id='d', candidate_id=lambda d: np.arange(len(d)))
    models, calibrators = [], []
    folds, raw, calibrated = service.grouped_oof(frame, 5, fit_predict=service.b1_fit_predict(frame, models),
                                                 calibrators=calibrators)
    stored = {}

    class S3:
        def put_object(self, Bucket, Key, Body):
            stored[Key] = Body
    result = {'run_id': 'r', 'cohort_id': 'c', 'spec_lock_id': 's', 'model': 'm'}
    whole_model = service.new_model().fit(
        frame[spec.PREDICTOR_ALLOWLIST].to_numpy(dtype=float),
        (frame.label.to_numpy() == 0).astype(int))
    from sklearn.isotonic import IsotonicRegression
    whole_calibrator = IsotonicRegression(out_of_bounds='clip').fit(raw, (frame.label.to_numpy() == 0).astype(int))
    service.publish(S3(), 'b', result, frame, folds, raw, calibrated, models, calibrators, 'b1',
                    whole_model, whole_calibrator)
    names = [k.split('/', 4)[-1] for k in stored]
    assert names[-1] == 'result.json' and 'oof_predictions.parquet' in names and 'run_manifest.json' in names
    assert sum(n.startswith('models/') for n in names) == 6 and sum(n.startswith('calibrators/') for n in names) == 6
    assert 'models/whole.joblib' in names and 'calibrators/whole.joblib' in names
    import io
    saved = pd.read_parquet(io.BytesIO(stored[service.RUNS + 'r/oof_predictions.parquet']))
    assert len(saved) == len(frame) and {'fold', 'raw_score', 'calibrated_score', 'region_id'} <= set(saved.columns)
    assert 'result.json' in result['artifacts']


def test_partial_premove_run_with_saved_fold_can_be_deleted():
    import io
    import json
    from botocore.exceptions import ClientError

    run_id, cohort_id, bucket = 'a' * 64, 'b' * 64, 'test'
    base = service.RUNS + run_id + '/'

    class Storage:
        def __init__(self):
            self.objects = {
                base + 'run_started.json': json.dumps({
                    'run_id': run_id, 'cohort_id': cohort_id,
                }).encode(),
                base + 'fold_evidence/fold_0_COMMIT.json': b'fold',
                base + 'models/fold_0.joblib': b'model',
                base + 'timings/' + 'c' * 32 + '.json': b'timing',
            }
        def get_object(self, *, Bucket, Key):
            if Key not in self.objects:
                raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
            body = self.objects[Key]
            return {'Body': io.BytesIO(body), 'ContentLength': len(body)}
        def list_objects_v2(self, *, Bucket, Prefix, MaxKeys, **kwargs):
            return {'Contents': [{'Key': key} for key in self.objects if key.startswith(Prefix)],
                    'IsTruncated': False}
        def put_object(self, *, Bucket, Key, Body, **kwargs):
            self.objects[Key] = Body if isinstance(Body, bytes) else Body.encode()
        def delete_objects(self, *, Bucket, Delete):
            for item in Delete['Objects']:
                self.objects.pop(item['Key'], None)
            return {'Errors': []}

    s3 = Storage()
    s3.objects[base + 'status.json'] = json.dumps({'state': 'running'}).encode()
    import pytest
    with pytest.raises(ValueError, match='may still own'):
        service.delete_partial_run(s3, bucket, run_id, run_id)
    del s3.objects[base + 'status.json']
    result = service.delete_partial_run(s3, bucket, run_id, run_id)
    assert result == {'deleted': True, 'run_id': run_id, 'objects': 4}
    assert not any(key.startswith(base) for key in s3.objects)
    audit = next(value for key, value in s3.objects.items()
                 if key.startswith(service.RUNS + 'deletion_audit/' + run_id + '/'))
    assert json.loads(audit)['schema'] == 'premove-partial-run-deletion-v1'
