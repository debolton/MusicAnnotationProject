import json

import cv2
import numpy as np
import pandas as pd

from app.a5_dataset_release import v89_p_remove_dataset_builder as builder
from app.premove_training.premove_spec import PREDICTOR_ALLOWLIST
from app.a5_dataset_release.v89_p_remove_dataset_builder import LABELS, truth_labels


def test_truth_labels_cover_all_four_classes():
    clean = np.full((60, 60), 255, np.uint8)
    clean[20:40, 20:40] = 0
    observed = np.full(clean.shape, 255, np.uint8)
    observed[28:32, 28:32] = 0
    candidates = np.zeros(clean.shape, bool)
    for y, x in [(2, 2), (30, 30), (24, 24), (20, 20)]:
        candidates[y, x] = True
    labels = truth_labels(clean, observed, candidates)
    assert labels[2, 2] == LABELS['REMOVE']
    assert labels[30, 30] == LABELS['PROTECT']
    assert labels[24, 24] == LABELS['RECONSTRUCT']
    assert labels[20, 20] == LABELS['UNCERTAIN']
    assert (labels[~candidates] == -1).all()


def test_premove_dataset_uses_challenger_pprint_scores(tmp_path):
    source = tmp_path / 'pages'
    page = source / 'page1'
    page.mkdir(parents=True)
    observed = np.full((60, 60), 255, np.uint8)
    seed = np.zeros_like(observed)
    seed[2, 2] = 255
    clean = np.full_like(observed, 255)
    for name, image in (('observed.png', observed), ('reviewed_seed.png', seed),
                        ('clean.png', clean)):
        assert cv2.imwrite(str(page / name), image)
    (page / 'metadata.json').write_text(json.dumps({
        'page': 'page1', 'source_group': 'group', 'role': 'development',
        'intended_use': 'model_training',
    }))
    operator_source = tmp_path / 'operator.py'
    operator_source.write_text('frozen source')
    output = tmp_path / 'output'
    run_id = 'f' * 64

    class Operator:
        def run_page(self, observed_page, seed_page, page):
            features = {name: [0.0] for name in PREDICTOR_ALLOWLIST}
            features['p_print'] = [0.42]
            features.update({
                'page': [page], 'y': [2], 'x': [2], 'component_id': [1],
                'safe_remove': [False], 'raw_remove_score': [0.25], 'p_remove': [0.3],
            })
            candidates = np.zeros_like(observed_page, dtype=bool)
            candidates[2, 2] = True
            return type('Result', (), {
                'features': pd.DataFrame(features),
                'm3_mask': candidates,
                'audit': {
                    'uses_clean_truth': False, 'operator_bundle_id': 'v89',
                    'p_print_bundle_id': 'print', 'remove_bundle_id': 'remove',
                },
            })()

    operator = Operator()
    result = builder.build(
        source, output, operator_source, 'print', 'remove',
        operator_override=operator,
        pprint_identity={'pprint_run_id': run_id, 'pprint_threshold': 0.8},
    )
    predictors = pd.read_parquet(output / 'candidate_predictors.parquet')
    lock = json.loads((output / 'observable_lock.json').read_text())
    assert predictors.p_print.tolist() == [0.42]
    assert result['pprint_run_id'] == lock['pprint_run_id'] == run_id
