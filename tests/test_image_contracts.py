from __future__ import annotations

import importlib

import numpy as np
import pytest


def test_require_image_rejects_colour_array():
    try:
        module = importlib.import_module("app.correction_pipeline")
    except Exception:
        try: module = importlib.import_module("correction_pipeline")
        except Exception as exc: pytest.skip(f"correction_pipeline unavailable: {exc}")
    with pytest.raises(RuntimeError):
        module.require_image(np.zeros((4, 4, 3), np.uint8), "colour")


def test_require_image_enforces_shape():
    try:
        module = importlib.import_module("app.correction_pipeline")
    except Exception:
        try: module = importlib.import_module("correction_pipeline")
        except Exception as exc: pytest.skip(f"correction_pipeline unavailable: {exc}")
    with pytest.raises(RuntimeError):
        module.require_image(np.zeros((4, 4), np.uint8), "wrong", (5, 5))


def test_binary_u8_contract():
    try:
        module = importlib.import_module("app.correction_pipeline")
    except Exception:
        try: module = importlib.import_module("correction_pipeline")
        except Exception as exc: pytest.skip(f"correction_pipeline unavailable: {exc}")
    result = module.binary_u8(np.array([[False, True]], dtype=bool))
    assert result.dtype == np.uint8
    assert result.tolist() == [[0, 255]]
