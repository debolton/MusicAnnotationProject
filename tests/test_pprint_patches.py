import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def trainer(monkeypatch):
    torch = types.ModuleType('torch')
    nn = types.ModuleType('torch.nn')
    nn.Module = object
    torch.nn = nn
    torch.from_numpy = lambda array: array
    utils = types.ModuleType('torch.utils')
    data = types.ModuleType('torch.utils.data')
    data.Dataset = object
    data.DataLoader = object
    for name, module in [('torch', torch), ('torch.nn', nn),
                         ('torch.utils', utils), ('torch.utils.data', data)]:
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / 'app/pprint_training/pprint_trainer.py'
    spec = importlib.util.spec_from_file_location('app.pprint_training._test_trainer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pprint_window_patches_match_reference_and_keep_order(trainer):
    rng = np.random.default_rng(42)
    arrays = {name: rng.random((7, 9), dtype=np.float32) for name in trainer.CHANNELS}
    arrays['obs'] *= 255
    arrays['norm'] *= 255
    padded = trainer.padded(arrays)
    ys = np.array([6, 0, 3, 0, 6])
    xs = np.array([8, 0, 4, 0, 0])
    expected = np.stack([
        np.stack([padded[name][y:y + 33, x:x + 33] for name in trainer.CHANNELS])
        for y, x in zip(ys, xs)
    ])
    actual = trainer.patches(padded, ys, xs)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32
    assert trainer.patches(padded, [], []).shape == (0, 11, 33, 33)


def test_pprint_window_patches_preserve_coordinate_and_finiteness_checks(trainer):
    arrays = {name: np.ones((35, 36), dtype=np.float32) for name in trainer.CHANNELS}
    with pytest.raises(ValueError, match='outside padded page'):
        trainer.patches(arrays, [-1], [0])
    with pytest.raises(ValueError, match='outside padded page'):
        trainer.patches(arrays, [0], [4])
    arrays['obs'][0, 0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite patch'):
        trainer.patches(arrays, [0], [0])
