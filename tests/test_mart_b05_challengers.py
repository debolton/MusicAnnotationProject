from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from app import mart_b05_benchmark as benchmark
from app.premove_training.premove_spec import PREDICTOR_ALLOWLIST


@pytest.mark.parametrize('arm', ['b1', 't1'])
def test_premove_challenger_uses_training_inputs(tmp_path, monkeypatch, arm):
    import torch
    from app import a1_operator

    observed = np.full((4, 4), 100, np.uint8)
    seed = np.full_like(observed, 255)
    cv2.imwrite(str(tmp_path / 'page_000_B0.png'), observed)
    monkeypatch.setattr(benchmark, 'load_asset', lambda record, base, kind='gray':
                        np.ones(observed.shape, np.float32) if kind == 'array' else
                        seed if record == 'seed' else observed)

    class ScalarModel:
        def predict_proba(self, inputs):
            assert list(inputs.columns) == PREDICTOR_ALLOWLIST
            return np.tile([0.3, 0.7], (len(inputs), 1))

    class PatchModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, inputs):
            assert inputs.shape == (1, 3, 33, 33)
            assert inputs[0, 1, 16, 16] == 1
            return self.weight.expand(len(inputs), 1)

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
                   'premove_model': ScalarModel() if arm == 'b1' else PatchModel(),
                   'premove_calibrator': object(), 'n88_runner': None,
                   'baseline_provenance': {'v89_bundle_id': 'bundle', 'v89_operator_sha256': 'hash',
                                           'n88_fold_files': 'fold', 'p_remove_threshold': .9,
                                           'p_remove_minimum_run': 2}}
    page = {'artifact_id': 'page_000', 'source': 'source', 'page': 'page',
            'observed': 'observed', 'clean': 'clean', 'seed': 'seed', 'p_annotation': 'confidence'}
    rows, matches = benchmark.run_challenger_page(page, tmp_path, tmp_path, Runner(), challengers)
    assert matches
    assert [row['mode'] for row in rows] == ['C0_INCUMBENTS', 'C1_PPRINT',
                                             'C2_PREMOVE', 'C4_COMBINED']
    assert (tmp_path / 'page_000_C2_PREMOVE.png').is_file()
    assert (tmp_path / 'page_000_C4_COMBINED.png').is_file()
