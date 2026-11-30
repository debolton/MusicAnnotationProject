from __future__ import annotations

import inspect
import time

import pytest


def get_heavy_worker(module):
    cls = getattr(module, "HeavyWorker", None)
    if cls is None:
        pytest.skip("HeavyWorker is unavailable")
    return cls


def test_heavy_worker_initialises_worker_id(workers_module):
    cls = get_heavy_worker(workers_module)
    signature = inspect.signature(cls)
    kwargs = {}
    for name, parameter in signature.parameters.items():
        if name == "queue_store":
            class EmptyQueue:
                def claim_next(self, worker_id=None): return None
            kwargs[name] = EmptyQueue()
        elif name in {"run_yolo", "yolo_job"}:
            kwargs[name] = lambda *a, **k: None
        elif name in {"run_correction", "correction_job"}:
            kwargs[name] = lambda *a, **k: None
        elif parameter.default is inspect._empty:
            pytest.skip(f"Unsupported required HeavyWorker constructor parameter: {name}")
    worker = cls(**kwargs)
    assert hasattr(worker, "worker_id"), "Regression: HeavyWorker must create worker_id in __init__"
    assert isinstance(worker.worker_id, str)
    assert worker.worker_id.strip()


def test_claim_next_receives_worker_identity(workers_module):
    cls = get_heavy_worker(workers_module)
    seen = []
    class Queue:
        def claim_next(self, worker_id=None):
            seen.append(worker_id)
            return None
    signature = inspect.signature(cls)
    kwargs = {}
    for name, parameter in signature.parameters.items():
        if name == "queue_store": kwargs[name] = Queue()
        elif name in {"run_yolo", "yolo_job", "run_correction", "correction_job"}: kwargs[name] = lambda *a, **k: None
        elif name in {"poll_seconds", "poll_interval"}: kwargs[name] = 0.01
        elif parameter.default is inspect._empty: pytest.skip(f"Unsupported constructor parameter: {name}")
    worker = cls(**kwargs)
    start = getattr(worker, "start", None)
    stop = getattr(worker, "stop", None)
    if not callable(start) or not callable(stop): pytest.skip("HeavyWorker start/stop methods unavailable")
    start()
    time.sleep(0.05)
    stop()
    assert seen, "Worker never polled the queue"
    assert all(value == worker.worker_id for value in seen)
