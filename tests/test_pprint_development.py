import numpy as np
import pandas as pd
import pytest

from app.pprint_training.pprint_fold_plan import build, calibration_groups
from app.pprint_training.pprint_gate_evidence_v2 import enrich_assessment, enrich_confidence_bounds, paired_confidence_bounds
from app.pprint_training.pprint_promotion_bridge import attach_gateway
from app.pprint_training.pprint_release1_diagnostics import assess_frame
from app.pprint_training.pprint_threshold import apply_page_policy, select_page_policy
from app.pprint_training.pprint_v82f_assessment import paired


def frame(rows):
    return pd.DataFrame(rows, columns=['dataset_id', 'page', 'y', 'x', 'label', 'p_print'])


def test_threshold_replays_connected_policy_below_one():
    rows = [('d', 'p', 0, x, 1, 0.91) for x in range(30)]
    rows += [('d', 'p', 10, 10, 0, 0.99), ('d', 'p', 0, 30, 0, 0.5)]
    data = frame(rows)
    result = select_page_policy(data)
    selected = apply_page_policy(data, result['threshold'])
    assert result['threshold'] == 0.91
    assert result['pooled_precision'] == 1
    assert result['selected'] == 30
    assert selected.sum() == 30
    assert not selected[30]


def test_uncertain_truth_connects_pixels_but_not_precision_or_support():
    data = frame([('d', 'p', 0, 0, 1, .9), ('d', 'p', 0, 1, 2, .9),
                  ('d', 'p', 0, 2, 1, .9)])
    result = select_page_policy(data, min_predicted=2)
    assert result['selected'] == 2
    assert apply_page_policy(data, result['threshold']).tolist() == [True, True, True]
    assert select_page_policy(data, min_predicted=3)['status'] == 'NO_FEASIBLE_THRESHOLD'
    assert not apply_page_policy(data, None).any()


def test_page_threshold_matches_exhaustive_search_with_ties():
    rng = np.random.default_rng(42)
    for _ in range(15):
        labels = rng.integers(0, 3, 18)
        scores = rng.choice([.2, .5, .8], 18)
        data = frame([('d', f'p{i // 9}', (i % 9) // 3, i % 3, int(labels[i]), float(scores[i]))
                      for i in range(18)])
        expected = None
        for threshold in sorted(set(scores), reverse=True):
            selected = apply_page_policy(data, threshold)
            tp = int((selected & (labels == 1)).sum())
            fp = int((selected & (labels == 0)).sum())
            if tp + fp >= 2 and tp / (tp + fp) >= .7:
                expected = (threshold, tp, fp)
        result = select_page_policy(data, target_precision=.7, min_predicted=2)
        if expected is None:
            assert result['threshold'] is None
        else:
            assert (result['threshold'], result['tp'], result['fp']) == expected


def test_fold_calibration_group_is_disjoint_and_ten_folds_can_have_more_groups():
    stable = pd.DataFrame([{'source_group': f'g{i:02}', 'label': label}
                           for i in range(12) for label in (0, 1)])
    mapping, plan = build(stable)
    groups = calibration_groups(stable, mapping)
    assert len(mapping) == 12 and plan['folds'] == 10
    assert len(groups) == 10
    for fold, calibration_group in groups.items():
        assert mapping[calibration_group] != fold


def test_fold_calibration_requires_both_classes_in_reserved_group():
    stable = pd.DataFrame([{'source_group': f'g{i:02}', 'label': i % 2} for i in range(10)])
    mapping, _ = build(stable)
    with pytest.raises(ValueError, match='calibration source group'):
        calibration_groups(stable, mapping)


def test_diagnostics_replays_page_policy_including_uncertain_truth():
    data = frame([('d', 'p', 0, 0, 1, .8), ('d', 'p', 0, 1, 2, .8),
                  ('d', 'p', 3, 3, 0, .9)])
    data['source_group'] = 'g'
    data['fold'] = 1
    data['raw_print'] = data.p_print
    data['decision'] = ['PRINT_CANDIDATE', 'PRINT_CANDIDATE', 'UNCERTAIN']
    report = assess_frame(data, threshold=.8, page_policy=True)
    assert report['decision_replay_matches']
    assert report['pages'][0]['truth_counts'] == {'0': 1, '1': 1, '2': 1}


def test_paired_bootstrap_with_nonzero_incumbent_print():
    challenger = pd.DataFrame([
        {'dataset_id': 'd', 'page': page, 'y': 0, 'x': x,
         'source_group': page, 'decision': 'PRINT_CANDIDATE', 'p_print': .9}
        for page in ('p1', 'p2') for x in range(3)])
    incumbent = challenger[['dataset_id', 'page', 'y', 'x']].copy()
    incumbent['incumbent_print'] = incumbent.x.eq(0)
    truth = incumbent[['dataset_id', 'page', 'y', 'x']].copy()
    truth['truth'] = 1
    result = paired(challenger, incumbent, truth)
    result['run_id'] = 'test'
    result = attach_gateway(result, challenger)
    counts = [{'dataset_id': 'd', 'page': page, 'eligible': 3,
               'PRINT': 3, 'ANNOTATION': 0, 'UNCERTAIN': 0} for page in ('p1', 'p2')]
    result = enrich_confidence_bounds(paired_confidence_bounds(enrich_assessment(result, decision_counts=counts)))
    assert result['incumbent_print'] == 2
    assert result['challenger_only'] == 4
    assert result['development_audit']['D4_D5_D6_bootstrap']['pages'] == 2
    assert result['release2_diagnostics']['paired_confidence']['source_group_clusters'] == 2
    assert result['promotion_authorised'] is False


def test_training_reserves_group_and_publishes_policy(monkeypatch):
    import importlib
    import io
    import json
    import sys
    import types

    trainer = types.ModuleType('app.pprint_training.pprint_trainer')
    trainer.CHANNELS = ('obs',)
    trainer.TopologyCNN = object
    trainer.patches = trainer.smoke = trainer.padded = lambda *args: None
    trainer.save_model = lambda model: b'model'

    used_providers = []
    def train_fold(training, provider, device, epochs, batch, **kwargs):
        used_providers.append(provider)
        kwargs['on_diagnostics']({'phase': 'epoch_profile', 'epoch': 1, 'collate_cpu_seconds': .5,
                                  'gpu_compute_seconds': 1.0})
        return set(training.source_group), []

    def predict(model_groups, rows, provider, device, batch, **kwargs):
        assert not model_groups.intersection(rows.source_group)
        return np.where(rows.label == 1, .8, np.where(rows.label == 0, .2, .5))

    trainer.train_fold = train_fold
    trainer.predict = predict
    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'app.pprint_training.pprint_trainer', trainer)
    monkeypatch.delitem(sys.modules, 'app.pprint_training.pprint_training_service', raising=False)
    monkeypatch.delitem(sys.modules, 'app.pprint_training.pprint_prepare', raising=False)
    service = importlib.import_module('app.pprint_training.pprint_training_service')
    monkeypatch.setenv('PPRINT_TENSOR_CACHE', '1')
    monkeypatch.setenv('PPRINT_CACHE_ENABLED', '1')
    monkeypatch.setattr(service.pprint_prepare, 'ready', lambda *args: {'ready': True})

    eligible = pd.DataFrame([
        {'dataset_id': 'd', 'page': f'p{i}', 'source_group': f'g{i:02}',
         'y': 0, 'x': x, 'label': label}
        for i in range(12) for x, label in enumerate([1, 1, 1, 1, 0, 2])])
    stable = eligible[eligible.label.isin([0, 1])].copy()
    monkeypatch.setattr(service.cohort, 'load', lambda *args: (
        {'pages': 12, 'source_groups': 12}, [{'dataset_id': 'd', 'files': {}}], stable, eligible))

    class Storage:
        def __init__(self):
            self.objects = {}

        def put_object(self, *, Bucket, Key, Body, **kwargs):
            self.objects[Key] = Body

        def get_object(self, *, Bucket, Key):
            if Key not in self.objects:
                from botocore.exceptions import ClientError
                raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
            body = self.objects[Key]
            return {'Body': io.BytesIO(body), 'ContentLength': len(body)}

    storage = Storage()
    summary = service.train_oof(storage, 'bucket', 'c' * 64, epochs=1, batch=16, job_id='a' * 64)
    assert len(used_providers) == 10
    timings = [json.loads(value) for key, value in storage.objects.items() if '/timings/' in key]
    assert {timing['fold'] for timing in timings} == set(range(1, 11))
    assert all(timing['training_phase'] == 'oof' and timing['gpu_compute_seconds'] == 1 for timing in timings)
    assert all(isinstance(p, service.StreamingPageProvider) for p in used_providers)
    assert not used_providers[0].folder.exists()
    prefix = service.RUNS + summary['run_id'] + '/'
    policy = json.loads(storage.objects[prefix + 'threshold/pooled_oof_selection.json'])
    predictions = pd.read_parquet(io.BytesIO(storage.objects[prefix + 'tables/oof_predictions.parquet']))
    assert summary['folds'] == 10
    assert policy['pooled_precision'] == 1
    assert policy['selected'] == 48
    assert predictions.decision.eq('PRINT_CANDIDATE').sum() == 48
    for fold in range(1, 11):
        evidence = json.loads(storage.objects[prefix + f'fold_evidence/fold{fold}_provenance.json'])
        calibration = json.loads(storage.objects[prefix + f'calibrators/fold{fold}_diagnostics.json'])
        assert not set(evidence['training_groups']) & set(evidence['calibration_groups'])
        assert not set(evidence['heldout_groups']) & (set(evidence['calibration_groups']) | set(evidence['training_groups']))
        assert calibration['rows'] == sum(calibration['truth_counts'].values())
    from app.pprint_training.pprint_release1_diagnostics import from_s3
    diagnostic = from_s3(storage, 'bucket', summary['run_id'])
    assert diagnostic['decision_replay_matches']
    assert len(diagnostic['calibration']) == 10
    storage.objects[prefix + 'tables/oof_predictions.parquet'] = b'corrupt'
    with pytest.raises(ValueError, match='SHA mismatch'):
        from_s3(storage, 'bucket', summary['run_id'])
    failed_providers = []
    def fail_training(training, provider, device, epochs, batch, **kwargs):
        failed_providers.append(provider)
        raise RuntimeError('training failed')
    monkeypatch.setattr(service, 'train_fold', fail_training)
    with pytest.raises(RuntimeError, match='training failed'):
        service.train_oof(storage, 'bucket', 'c' * 64, epochs=1, batch=16)
    assert not failed_providers[0].folder.exists()
    monkeypatch.delitem(sys.modules, 'app.pprint_training.pprint_training_service', raising=False)
    monkeypatch.delitem(sys.modules, 'app.pprint_training.pprint_prepare', raising=False)
