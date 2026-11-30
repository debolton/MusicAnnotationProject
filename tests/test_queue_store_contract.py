from __future__ import annotations

import inspect

import pytest


def test_claim_next_accepts_worker_id(queue_store):
    method = getattr(queue_store, "claim_next", None)
    assert callable(method)
    signature = inspect.signature(method)
    assert "worker_id" in signature.parameters, "QueueStore.claim_next must accept worker_id"


def test_correction_currency_check_exists(queue_store):
    assert callable(getattr(queue_store, "correction_job_is_current", None)), (
        "QueueStore needs correction_job_is_current() for stale-revision publication protection"
    )


def test_obsolete_correction_operation_exists(queue_store):
    candidates = (
        "obsolete_correction_jobs",
        "invalidate_correction_jobs",
        "cancel_pending_correction",
    )
    assert any(callable(getattr(queue_store, name, None)) for name in candidates), (
        "QueueStore needs an operation that invalidates superseded correction jobs"
    )
