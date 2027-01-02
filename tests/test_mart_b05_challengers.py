from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from app import mart_b05_benchmark as benchmark
from app.premove_training.premove_spec import PREDICTOR_ALLOWLIST


def test_quick_review_runs_only_combined_selected_challengers():
    selected = {'pprint_run_id': 'print', 'premove_run_id': 'remove', 'n88_run_id': 'n88',
                'premove_pprint_run_id': 'print', 'n88_pprint_run_id': 'print',
                'n88_premove_run_id': 'remove', 'n88_baseline_run_id': 'baseline',
                'n88_baseline_pprint_run_id': 'print'}
    assert benchmark.challenger_variants(selected, advanced=False) == [
        ('C4_COMBINED', True, True, True)]
    variants = benchmark.challenger_variants(selected)
    assert ('C2_PREMOVE', True, True, False) in variants
    assert ('C3_N88', True, True, True) in variants
    assert ('C3_N88_BASELINE', True, False, 'baseline') in variants
    assert ('C4_NO_PREMOVE', True, False, 'baseline') in variants
    assert benchmark.challenger_variants({}, advanced=False) == []


def test_review_rejects_mismatched_source_group(tmp_path, monkeypatch):
    from app import mart_b05_s3
    monkeypatch.setattr(mart_b05_s3.native, 'committed', lambda *args: None)
    monkeypatch.setattr(mart_b05_s3.native, 'metadata', lambda *args: {'source_group': 'actual'})
    monkeypatch.setattr(mart_b05_s3.native, 'approved', lambda *args: None)
    with pytest.raises(ValueError, match='source group'):
        mart_b05_s3.stage(None, None, [{'lock_id': 'a' * 64, 'page': 'page', 'source': 'other'}],
                          tmp_path / 'evidence')


def test_quick_review_passes_premove_probabilities_to_n88(tmp_path, monkeypatch):
    from app import a1_operator

    observed = np.full((2, 2), 100, np.uint8)
    seed = np.full_like(observed, 255)
    original = observed.copy()
    original[0, 0] = 99
    cv2.imwrite(str(tmp_path / 'page_000_B0.png'), original)
    cv2.imwrite(str(tmp_path / 'page_000_CURRENT_INCUMBENT.png'), observed)
    monkeypatch.setattr(benchmark, 'load_asset', lambda record, base, kind='gray':
                        np.ones(observed.shape, np.float32) if kind == 'array' else
                        seed if record == 'seed' else observed)
    class Operator:
        def __init__(self, **kwargs):
            self.v89 = self
            self.v89_operator_sha256 = 'operator'
            self.r_policy = {'remove_probability_threshold': .995, 'minimum_remove_run': 2}

        def run_page(self, obs, seed, page):
            routes = dict.fromkeys(('ambiguous', 'paper', 'horizontal', 'vertical', 'compact'),
                                   np.ones_like(obs))
            return SimpleNamespace(
                a1=obs, authoritative_mask=seed.astype(bool), baseline_routes=routes,
                p_print=np.ones(obs.shape), p_remove=np.array([[np.nan, .8], [.3, np.nan]]),
                audit={'operator_bundle_id': 'bundle'})

    class Runner:
        config = SimpleNamespace(clean_threshold=.995, minimum_clean_run=2)

        def run(self, **kwargs):
            np.testing.assert_array_equal(kwargs['p_remove_available'], [[False, True], [True, False]])
            np.testing.assert_allclose(kwargs['p_remove_value'], [[0, .8], [.3, 0]])
            return {'output': observed, 'fold_files': ['fold']}

    monkeypatch.setattr(a1_operator, 'A1Operator', Operator)
    descriptor = {'pprint_run_id': None, 'premove_run_id': 'run', 'premove_arm': 'b1',
                  'n88_run_id': 'n88', 'n88_premove_run_id': 'run',
                  'challenger_operator_sha256': 'hash'}
    challengers = {'descriptor': descriptor, 'operator_path': 'operator', 'premove_model': object(),
                   'premove_calibrator': object(), 'n88_runner': Runner(), 'pprint_threshold': None,
                   'baseline_provenance': {'v89_bundle_id': 'bundle', 'v89_operator_sha256': 'hash',
                                           'n88_fold_files': 'fold', 'p_remove_threshold': .995,
                                           'p_remove_minimum_run': 2, 'n88_cleanup_threshold': .995,
                                           'n88_minimum_clean_run': 2,
                                           'original_pack_id': 'original',
                                           'current_pack_id': 'current'}}
    page = {'artifact_id': 'page_000', 'source': 'source', 'page': 'page',
            'observed': 'observed', 'clean': 'clean', 'seed': 'seed', 'p_annotation': 'confidence'}
    rows, current_matches, original_matches = benchmark.run_challenger_page(
        page, tmp_path, tmp_path, Runner(), challengers, advanced=False)
    assert [row['mode'] for row in rows] == ['B0', 'C0_INCUMBENTS', 'C4_COMBINED']
    assert current_matches and not original_matches


def test_original_pack_is_pinned_to_frozen_assets():
    identity = benchmark.verify_original_pack()
    assert identity['pack_id'] == '0f653b3fa8dac90cf73d441088bb2631f0ea57800ca1119a286177dcf3de5f9b'


def test_csv_writer_unions_page_result_fields(tmp_path):
    path = tmp_path / 'results.csv'
    benchmark.write_rows(path, [{'mode': 'B0', 'pack_id': 'original'},
                                {'mode': 'CURRENT_INCUMBENT', 'current_vs_original': 2}])
    import csv
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [
        {'mode': 'B0', 'pack_id': 'original', 'current_vs_original': ''},
        {'mode': 'CURRENT_INCUMBENT', 'pack_id': '', 'current_vs_original': '2'},
    ]


def test_challenger_delta_counts_and_map_show_brightening_and_darkening(tmp_path):
    incumbent = np.full((2, 3), 100, dtype=np.uint8)
    challenger = incumbent.copy()
    challenger[0, 1] = 125
    challenger[1, 2] = 75
    assert benchmark.difference_metrics(incumbent, challenger) == {
        'changed_vs_c0_pixels': 2,
        'brighter_vs_c0_pixels': 1,
        'darker_vs_c0_pixels': 1,
        'net_intensity_delta_vs_c0': 0,
    }
    path = tmp_path / 'delta.png'
    benchmark.write_difference_map(incumbent, challenger, path)
    difference = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert tuple(difference[0, 1]) == (0, 164, 0, 255)
    assert tuple(difference[1, 2]) == (164, 0, 164, 255)
    assert tuple(difference[0, 0]) == (0, 0, 0, 0)


def test_t1_checkpoint_and_page_patches_match_training(tmp_path, monkeypatch):
    import torch
    from app.premove_training import premove_training_service as training

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    observed = np.arange(36, dtype=np.uint8).reshape(6, 6)
    frame = pd.DataFrame({
        'dataset_id': ['dataset'] * 4, 'page': ['page'] * 4,
        'y': [0, 0, 3, 5], 'x': [0, 1, 4, 5],
        'p_print': [0.1, 0.8, 0.5, 1.0], 'label': [0, 1, 0, 1],
    })
    pages = {('dataset', 'page'): observed}
    models = []
    indexes = np.arange(len(frame))
    expected = training.t1_fit_predict(frame, pages, epochs=1, models=models)(indexes, indexes)
    checkpoint = tmp_path / 'whole.pt'
    torch.save(models[0], checkpoint)
    model = benchmark._t1_model()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    actual = benchmark._T1Predictor(model, observed).predict_proba(frame[['y', 'x', 'p_print']])
    np.testing.assert_allclose(actual[:, 1], expected, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(actual.sum(axis=1), 1.0)


@pytest.mark.parametrize('arm', ['b1', 't1'])
def test_premove_challenger_uses_training_inputs(tmp_path, monkeypatch, arm):
    from app import a1_operator

    observed = np.full((4, 4), 100, np.uint8)
    seed = np.full_like(observed, 255)
    cv2.imwrite(str(tmp_path / 'page_000_B0.png'), observed)
    cv2.imwrite(str(tmp_path / 'page_000_CURRENT_INCUMBENT.png'), observed)
    monkeypatch.setattr(benchmark, 'load_asset', lambda record, base, kind='gray':
                        np.ones(observed.shape, np.float32) if kind == 'array' else
                        seed if record == 'seed' else observed)

    class ScalarModel:
        def predict_proba(self, inputs):
            assert list(inputs.columns) == PREDICTOR_ALLOWLIST
            return np.tile([0.3, 0.7], (len(inputs), 1))

    if arm == 't1':
        import torch

        class PatchModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def forward(self, inputs):
                assert inputs.shape == (1, 3, 33, 33)
                assert inputs[0, 1, 16, 16] == 1
                return self.weight.expand(len(inputs), 1)

        premove_model = PatchModel()
    else:
        premove_model = ScalarModel()

    class Operator:
        def __init__(self, **kwargs):
            self.v89 = self
            self.v89_operator_sha256 = 'operator'
            self.r_policy = {'remove_probability_threshold': .9, 'minimum_remove_run': 2}
            self.r_model = SimpleNamespace(predict_proba=lambda inputs: np.array([[.3, .7]]))
            self.predictors = ['component_id']

        def run_page(self, obs, seed, page):
            features = pd.DataFrame([{**dict.fromkeys(PREDICTOR_ALLOWLIST, 0.5),
                                      'y': 1, 'x': 2, 'component_id': 9}])
            self.r_model.predict_proba(features[self.predictors])
            routes = dict.fromkeys(('ambiguous', 'paper', 'horizontal', 'vertical', 'compact'),
                                   np.ones_like(obs))
            result = SimpleNamespace(a1=obs, authoritative_mask=seed.astype(bool),
                                     baseline_routes=routes, audit={'operator_bundle_id': 'bundle'})
            return result

    class Runner:
        config = SimpleNamespace(clean_threshold=.5, minimum_clean_run=2)

        def run(self, **kwargs):
            return {'output': observed, 'fold_files': ['fold']}

    monkeypatch.setattr(a1_operator, 'A1Operator', Operator)
    descriptor = {'pprint_run_id': 'print', 'premove_run_id': 'run', 'premove_arm': arm,
                  'challenger_operator_sha256': 'hash'}
    challengers = {'descriptor': descriptor, 'operator_path': 'operator',
                   'pprint_model': object(), 'pprint_calibrator': object(), 'pprint_threshold': 1.,
                   'premove_model': premove_model,
                   'premove_calibrator': object(), 'n88_runner': None,
                   'baseline_provenance': {'v89_bundle_id': 'bundle', 'v89_operator_sha256': 'hash',
                                           'n88_fold_files': 'fold', 'p_remove_threshold': .9,
                                           'p_remove_minimum_run': 2, 'n88_cleanup_threshold': .5,
                                           'n88_minimum_clean_run': 2,
                                           'original_pack_id': 'original',
                                           'current_pack_id': 'current'}}
    page = {'artifact_id': 'page_000', 'source': 'source', 'page': 'page',
            'observed': 'observed', 'clean': 'clean', 'seed': 'seed', 'p_annotation': 'confidence'}
    rows, current_matches, original_matches = benchmark.run_challenger_page(
        page, tmp_path, tmp_path, Runner(), challengers)
    assert current_matches and original_matches
    assert [row['mode'] for row in rows] == ['B0', 'C0_INCUMBENTS', 'C1_PPRINT',
                                             'C2_PREMOVE', 'C4_COMBINED']
    assert (tmp_path / 'page_000_C2_PREMOVE.png').is_file()
    assert (tmp_path / 'page_000_C4_COMBINED.png').is_file()
