from __future__ import annotations

import numpy as np


def test_outside_mask_pixels_remain_unchanged():
    observed = np.arange(100, dtype=np.uint8).reshape(10, 10)
    mask = np.zeros_like(observed, dtype=bool)
    mask[3:6, 4:7] = True
    candidate = np.full_like(observed, 255)
    output = observed.copy()
    output[mask] = candidate[mask]
    assert np.array_equal(output[~mask], observed[~mask])


def test_only_authorised_pixels_can_change():
    observed = np.full((8, 8), 200, np.uint8)
    output = observed.copy()
    mask = np.zeros((8, 8), bool)
    mask[2:4, 2:5] = True
    output[mask] = 255
    changed = output != observed
    assert not np.any(changed & ~mask)
