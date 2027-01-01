import numpy as np
import pytest


def test_reviewed_seed_drives_training_compatible_runtime_channels(monkeypatch):
    torch = pytest.importorskip('torch')
    import cv2
    from app import a5_n88_operator as operator
    from app.a5_dataset_release.n88_dataset_builder import background, support

    observed = np.full((41, 41), 255, dtype=np.uint8)
    observed[10:31, 18:23] = 0
    seed = np.zeros_like(observed)
    seed[15:26, 15:26] = 255
    authority = cv2.dilate(
        seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ambiguous = np.zeros_like(seed, dtype=bool)
    ambiguous[20, 20] = True

    class Model(torch.nn.Module):
        def forward(self, batch):
            return torch.zeros((len(batch), 2), device=batch.device)

    class Calibrator:
        def predict(self, values):
            return np.zeros_like(values)

    runner = object.__new__(operator.A5N88Runner)
    runner.config = operator.A5N88Config(device='cpu')
    runner.bundle = 'test-bundle'
    runner.channel_names = operator.DEFAULT_CHANNELS
    runner.device = 'cpu'
    runner.models = {1: Model()}
    runner.calibrators = {1: Calibrator()}
    runner.fold_files = {1: 'fold1:model|calibrator'}

    captured = {}
    original = operator._build_channels

    def capture(observed_page, channel_mask, ambiguous_mask, paper, horizontal,
                vertical, compact, p_annotation, p_print_value,
                p_print_available, channel_names, depth_divisor=None):
        captured.update(mask=channel_mask.copy(), paper=paper.copy(),
                        horizontal=horizontal.copy(), vertical=vertical.copy(),
                        compact=compact.copy())
        channels = original(
            observed_page, channel_mask, ambiguous_mask, paper, horizontal,
            vertical, compact, p_annotation, p_print_value,
            p_print_available, channel_names, depth_divisor)
        captured['channels'] = channels
        captured['depth_divisor'] = depth_divisor
        return channels

    monkeypatch.setattr(operator, '_build_channels', capture)
    runner.run(
        observed=observed,
        a1_output=observed,
        authoritative_mask=authority,
        ambiguous_mask=ambiguous,
        paper_estimate=observed,
        horizontal_support=np.zeros_like(ambiguous),
        vertical_support=np.zeros_like(ambiguous),
        compact_support=np.zeros_like(ambiguous),
        p_annotation=np.zeros(observed.shape, np.float32),
        reviewed_mask=seed,
    )

    expected_horizontal, expected_vertical, expected_compact = support(observed, seed)
    np.testing.assert_array_equal(captured['mask'], seed > 0)
    np.testing.assert_array_equal(captured['paper'], background(observed, seed > 0))
    np.testing.assert_array_equal(captured['horizontal'], expected_horizontal)
    np.testing.assert_array_equal(captured['vertical'], expected_vertical)
    np.testing.assert_array_equal(captured['compact'], expected_compact)
    np.testing.assert_array_equal(captured['channels']['reviewed_mask'], seed > 0)
    expected_depth = cv2.distanceTransform((seed > 0).astype(np.uint8), cv2.DIST_L2, 5) / 16
    np.testing.assert_allclose(captured['channels']['mask_depth'], np.clip(expected_depth, 0, 1))
    assert captured['depth_divisor'] == 16.0

    legacy_channels = original(
        observed, authority, ambiguous, observed, np.zeros_like(ambiguous),
        np.zeros_like(ambiguous), np.zeros_like(ambiguous),
        np.zeros(observed.shape, np.float32), np.zeros(observed.shape, np.float32),
        np.zeros(observed.shape, np.float32), operator.DEFAULT_CHANNELS)
    assert legacy_channels['mask_depth'].max() == pytest.approx(1.0)


def test_premove_channels_require_explicit_valid_availability(monkeypatch):
    try:
        import torch
    except ModuleNotFoundError:
        import importlib.util
        import sys
        import types
        from pathlib import Path
        torch = types.ModuleType('torch')
        torch.nn = types.SimpleNamespace(Module=object)
        monkeypatch.setitem(sys.modules, 'torch', torch)
        spec = importlib.util.spec_from_file_location(
            'isolated_n88_operator', Path(__file__).resolve().parents[1] / 'app/a5_n88_operator.py')
        operator = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, operator)
        spec.loader.exec_module(operator)
    else:
        from app import a5_n88_operator as operator

    shape = (3, 3)
    observed = np.full(shape, 200, np.uint8)
    mask = np.ones(shape, bool)
    zeros = np.zeros(shape, np.float32)
    names = (*operator.DEFAULT_CHANNELS, 'p_remove_value', 'p_remove_available')
    args = (observed, mask, mask, observed, mask, mask, mask,
            zeros, zeros, zeros, names)
    with pytest.raises(ValueError, match='requires probability'):
        operator._build_channels(*args)
    scores = zeros.copy()
    scores[1, 1] = 0.75
    with pytest.raises(ValueError, match='zero where'):
        operator._build_channels(*args, p_remove_value=scores, p_remove_available=zeros)
    with pytest.raises(ValueError, match='must be a binary array'):
        operator._build_channels(*args, p_remove_value=scores, p_remove_available=np.full(shape, 0.5))
    available = zeros.copy()
    available[1, 1] = 1
    channels = operator._build_channels(
        *args, p_remove_value=scores, p_remove_available=available)
    np.testing.assert_array_equal(channels['p_remove_value'], scores)
    np.testing.assert_array_equal(channels['p_remove_available'], available)
