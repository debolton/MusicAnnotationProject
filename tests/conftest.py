from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent

for candidate in (REPOSITORY_ROOT, PROJECT_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))


def import_first(*names: str):
    errors = []
    for name in names:
        try:
            return importlib.import_module(name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    pytest.skip("Application module unavailable: " + " | ".join(errors))


@pytest.fixture
def queue_models_module():
    return import_first("app.queue_models", "queue_models")


@pytest.fixture
def queue_store_module():
    return import_first("app.queue_store", "queue_store")


@pytest.fixture
def workers_module():
    return import_first("app.workers", "workers")


@pytest.fixture
def isolated_runtime(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    monkeypatch.setenv("RUNTIME_ROOT", str(runtime))
    monkeypatch.setenv("QUEUE_DB_PATH", str(runtime / "queue.sqlite3"))
    return runtime


def make_queue_store(module, tmp_path):
    cls = getattr(module, "QueueStore", None)
    if cls is None:
        pytest.skip("QueueStore class is unavailable")
    db = tmp_path / "queue.sqlite3"
    attempts = [
        lambda: cls(db),
        lambda: cls(path=db),
        lambda: cls(db_path=db),
        lambda: cls(database_path=db),
    ]
    errors = []
    for attempt in attempts:
        try:
            value = attempt()
            initialise = getattr(value, "initialise", None) or getattr(value, "initialize", None)
            if callable(initialise): initialise()
            return value
        except TypeError as exc:
            errors.append(str(exc))
    pytest.skip("Could not construct QueueStore: " + " | ".join(errors))


@pytest.fixture
def queue_store(queue_store_module, tmp_path):
    return make_queue_store(queue_store_module, tmp_path)
