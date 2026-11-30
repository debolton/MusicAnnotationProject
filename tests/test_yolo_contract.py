from __future__ import annotations

import importlib

import numpy as np
import pytest


def load_module():
    for name in ("app.yolo", "yolo"):
        try: return importlib.import_module(name)
        except Exception: pass
    pytest.skip("yolo module unavailable")


def test_yolo_rejects_non_greyscale_input():
    module = load_module()
    class Model: pass
    with pytest.raises(ValueError):
        module.confidence_map(np.zeros((8, 8, 3), np.uint8), Model())


def test_yolo_rejects_wrong_dtype():
    module = load_module()
    class Model: pass
    with pytest.raises(ValueError):
        module.confidence_map(np.zeros((8, 8), np.float32), Model())
