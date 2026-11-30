from __future__ import annotations

import importlib

import pytest


def test_application_imports_without_starting_worker_loop():
    errors = []
    for name in ("app.main", "main"):
        try:
            module = importlib.import_module(name)
            assert getattr(module, "app", None) is not None
            return
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    pytest.fail("Application import failed: " + " | ".join(errors))
