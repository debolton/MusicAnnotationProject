from __future__ import annotations

import inspect

import pytest


def test_worker_constructor_does_not_start_threads(workers_module):
    cls = getattr(workers_module, "HeavyWorker", None)
    if cls is None: pytest.skip("HeavyWorker unavailable")
    class Queue:
        def claim_next(self, worker_id=None): return None
    kwargs = {}
    for name, p in inspect.signature(cls).parameters.items():
        if name == "queue_store": kwargs[name] = Queue()
        elif name in {"run_yolo", "yolo_job", "run_correction", "correction_job"}: kwargs[name] = lambda *a, **k: None
        elif p.default is inspect._empty: pytest.skip(f"Unsupported constructor parameter: {name}")
    worker = cls(**kwargs)
    threads = getattr(worker, "threads", [])
    assert not any(getattr(thread, "is_alive", lambda: False)() for thread in threads), (
        "HeavyWorker should start only during FastAPI lifespan, not during construction/import"
    )
