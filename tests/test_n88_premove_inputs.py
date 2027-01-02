import io
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.a5_dataset_release import n88_premove_inputs as inputs


@pytest.fixture
def evidence(monkeypatch):
    run_id = 'a' * 64
    dataset_id = 'b' * 64
    frame = pd.DataFrame([
        {'dataset_id': dataset_id, 'candidate_id': 0, 'page': 'one',
         'source_group': 'A', 'y': 0, 'x': 1, 'label': 0},
        {'dataset_id': dataset_id, 'candidate_id': 1, 'page': 'two',
         'source_group': 'B', 'y': 1, 'x': 0, 'label': 1},
    ])
    frame['p_print'] = [0.2, np.nan]
    scores = frame.assign(fold=[0, 1], calibrated_score=[0.7, 0.3])
    output = io.BytesIO()
    scores.to_parquet(output, index=False)
    result = {'run_id': run_id, 'cohort_id': 'cohort', 'role': 'DEVELOPMENT_ONLY',
              'oof_status': 'COMPLETED', 'whole_model_status': 'TRAINED'}
    manifest = {'schema': 'premove-run-artifacts-v1', 'run_id': run_id,
                'cohort_id': 'cohort', 'files': {'oof_predictions.parquet': {'sha256': 'digest'}}}
    locked = {'pages': [
        {'page': 'one', 'source_group': 'A', 'observed_sha256': 'image-one'},
        {'page': 'two', 'source_group': 'B', 'observed_sha256': 'image-two'},
    ]}
    objects = {
        inputs.premove_training_service.RUNS + run_id + '/run_manifest.json': json.dumps(manifest).encode(),
        inputs.premove_training_service.RUNS + run_id + '/oof_predictions.parquet': output.getvalue(),
        inputs.premove_cohorts.DATASETS + dataset_id + '/COMMIT.json':
            json.dumps({'files': {'source_identity.json': 'digest'}}).encode(),
        inputs.premove_cohorts.DATASETS + dataset_id + '/source_identity.json':
            json.dumps({'source_lock': 'lock', 'selected_pages': ['one', 'two']}).encode(),
    }
    monkeypatch.setattr(inputs.premove_training_service, 'saved', lambda *args: result)
    monkeypatch.setattr(inputs.premove_training_service, 'load_frame', lambda *args: (
        {'datasets': [{'dataset_id': dataset_id}], 'operator': {'source_sha256': 'operator'}}, frame))
    monkeypatch.setattr(inputs.premove_cohorts, 'get', lambda s3, bucket, key, expected=None: objects[key])
    monkeypatch.setattr(inputs.premove_cohorts, 'committed', lambda *args: {'observable_lock': locked})
    refs = {
        ('n88', 'one'): {'source_lock': 'lock', 'source_group': 'A', 'observed_sha256': 'image-one',
                         'v89_operator_sha256': 'operator'},
        ('n88', 'two'): {'source_lock': 'lock', 'source_group': 'B', 'observed_sha256': 'image-two',
                         'v89_operator_sha256': 'operator'},
    }
    pages = SimpleNamespace(get=lambda dataset, page: {
        'observed': np.zeros((2, 2), np.uint8),
        'p_print_value': np.array([[0, .2], [0, 0]], np.float32),
        'p_print_available': np.array([[0, 1], [0, 0]], np.uint8),
    })
    return run_id, refs, pages


def test_aligns_oof_scores_and_marks_unavailable_pixels(evidence):
    run_id, refs, pages = evidence
    maps, result = inputs.load_scores(None, None, run_id, refs, pages)
    np.testing.assert_array_equal(maps['n88', 'one']['p_remove_available'], [[0, 1], [0, 0]])
    assert maps['n88', 'one']['p_remove_value'][0, 1] == pytest.approx(0.7)
    assert result['run_id'] == run_id


def test_rejects_mismatched_page_identity(evidence):
    run_id, refs, pages = evidence
    refs['n88', 'one']['observed_sha256'] = 'other-image'
    with pytest.raises(ValueError, match='source identities differ'):
        inputs.load_scores(None, None, run_id, refs, pages)


def test_rejects_scores_from_wrong_source_group_folds(evidence, monkeypatch):
    run_id, refs, pages = evidence
    monkeypatch.setattr(inputs.premove_training_service, 'fold_assignment',
                        lambda *args: np.array([1, 0]))
    with pytest.raises(ValueError, match='OOF folds'):
        inputs.load_scores(None, None, run_id, refs, pages)


def test_rejects_incompatible_print_inputs(evidence):
    run_id, refs, pages = evidence
    original = pages.get
    def different_print(*args):
        channels = original(*args)
        channels['p_print_value'][0, 1] = 0.9
        return channels
    pages.get = different_print
    with pytest.raises(ValueError, match='p_print inputs differ'):
        inputs.load_scores(None, None, run_id, refs, pages)


def test_rejects_different_pprint_lineage(evidence, monkeypatch):
    run_id, refs, pages = evidence
    for ref in refs.values():
        ref['pprint_run_id'] = 'f' * 64
    original = inputs.premove_training_service.load_frame
    monkeypatch.setattr(inputs.premove_training_service, 'load_frame', lambda *args: (
        {**original(None, None, 'cohort')[0], 'pprint_run_id': 'e' * 64},
        original(None, None, 'cohort')[1]))
    with pytest.raises(ValueError, match='different p_print runs'):
        inputs.load_scores(None, None, run_id, refs, pages)


def test_writes_disk_backed_probability_maps(evidence, tmp_path):
    run_id, refs, pages = evidence
    maps, _ = inputs.load_scores(None, None, run_id, refs, pages, cache_dir=tmp_path)
    probability = np.load(maps['n88', 'one']['p_remove_value'], mmap_mode='r')
    availability = np.load(maps['n88', 'one']['p_remove_available'], mmap_mode='r')
    assert probability[0, 1] == pytest.approx(0.7)
    np.testing.assert_array_equal(availability, [[0, 1], [0, 0]])
