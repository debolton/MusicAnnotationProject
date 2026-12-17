"""Temporary authenticated, read-only V8.2f threshold diagnostic.

This does not establish adapter equivalence. Remove after diagnosis.
"""
from __future__ import annotations

import dataclasses
import inspect
import os
import secrets

import numpy as np
from fastapi import APIRouter, Header, HTTPException

DATASET_ID = "40ba7e10aa5665b0e9cdcdd959ce6c5cf93ec81712454c0967007fce8c711019"
PAGE = "Doyen parts A4_Page_07"
PRINT_THRESHOLD = 0.995
PRINT_MARGIN = 0.990
MIN_PRINT_RUN = 2


def _describe(value):
    if isinstance(value, np.ndarray):
        info = {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        if value.size and np.issubdtype(value.dtype, np.number):
            finite = value[np.isfinite(value)]
            if finite.size:
                info.update(min=float(finite.min()), max=float(finite.max()))
        return info
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"type": type(value).__name__, "fields": {
            f.name: _describe(getattr(value, f.name)) for f in dataclasses.fields(value)
        }}
    if isinstance(value, dict):
        return {"type": "dict", "fields": {str(k): _describe(v) for k, v in value.items()}}
    if isinstance(value, (tuple, list)):
        return {"type": type(value).__name__, "length": len(value),
                "items": [_describe(v) for v in value[:12]]}
    return {"type": type(value).__name__}


def _extract_inputs(loaded):
    if isinstance(loaded, (tuple, list)) and len(loaded) == 2:
        observed, seed = loaded
    elif isinstance(loaded, dict) and {"observed", "reviewed_seed"} <= loaded.keys():
        observed, seed = loaded["observed"], loaded["reviewed_seed"]
    else:
        return None
    if not isinstance(observed, np.ndarray) or not isinstance(seed, np.ndarray):
        return None
    if observed.ndim != 2 or seed.shape != observed.shape:
        return None
    return observed, seed


def _threshold_audit(p_print):
    """Return a stage-specific safe report; do not disclose exception details."""
    if not isinstance(p_print, np.ndarray) or p_print.ndim != 2:
        return {"status": "INVALID_PROBABILITY_SHAPE"}
    if not np.issubdtype(p_print.dtype, np.number):
        return {"status": "INVALID_PROBABILITY_DTYPE"}
    try:
        if not np.isfinite(p_print).all():
            return {"status": "NONFINITE_PROBABILITIES"}
        if np.any((p_print < 0) | (p_print > 1)):
            return {"status": "PROBABILITY_OUT_OF_RANGE"}
        maximum = float(np.max(p_print)) if p_print.size else None
        provisional = (p_print >= PRINT_THRESHOLD) & (2.0 * p_print - 1.0 >= PRINT_MARGIN)
        provisional_count = int(np.count_nonzero(provisional))
    except (ValueError, TypeError, FloatingPointError):
        return {"status": "PROBABILITY_VALIDATION_FAILED"}

    audit = {
        "status": "FROZEN_THRESHOLD_OK",
        "maximum_p_print": maximum,
        "threshold": PRINT_THRESHOLD,
        "margin": PRINT_MARGIN,
        "minimum_component_pixels": MIN_PRINT_RUN,
        "threshold_qualified_pixels": provisional_count,
        "final_reconstructed_print_pixels": 0,
        "component_connectivity": 8,
    }
    # Avoid OpenCV's connected-component call on an empty mask.
    if provisional_count == 0:
        audit["component_filter"] = "SKIPPED_NO_THRESHOLD_QUALIFIED_PIXELS"
        return audit
    try:
        import cv2
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.ascontiguousarray(provisional, dtype=np.uint8), connectivity=8
        )
        kept = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= MIN_PRINT_RUN]
        audit["final_reconstructed_print_pixels"] = int(
            sum(int(stats[i, cv2.CC_STAT_AREA]) for i in kept)
        )
        audit["retained_components"] = len(kept)
        audit["component_filter"] = "COMPLETED"
    except Exception as exc:
        audit["status"] = "CONNECTED_COMPONENT_FAILURE"
        audit["error_type"] = type(exc).__name__
        audit.pop("final_reconstructed_print_pixels", None)
    return audit


def make_diagnostic_router(ensure_configured):
    router = APIRouter(prefix="/internal/pprint-diagnostic", tags=["temporary diagnostic"])

    @router.get("/doyen-07")
    def diagnose(x_diagnostic_token: str | None = Header(default=None)):
        expected = os.environ.get("PPRINT_DIAGNOSTIC_TOKEN", "")
        if not expected or not x_diagnostic_token or not secrets.compare_digest(x_diagnostic_token, expected):
            raise HTTPException(status_code=404, detail="Not found")
        ensure_configured()
        from . import pprint_assessment_adaptors as adapters

        operator = getattr(adapters, "_operator", None)
        loader = getattr(adapters, "_page_loader", None)
        if not callable(getattr(operator, "run_page", None)) or not callable(loader):
            raise HTTPException(status_code=409, detail="Operator or page loader not configured")

        report = {
            "dataset_id": DATASET_ID, "page": PAGE,
            "status": "FROZEN_RUN_INSPECTION_NOT_EQUIVALENCE",
            "run_page_signature": str(inspect.signature(operator.run_page)),
            "page_loader_signature": str(inspect.signature(loader)),
            "incumbent_adapter_signature": str(inspect.signature(adapters.incumbent_adapter)),
        }
        try:
            loaded = loader(DATASET_ID, PAGE)
        except Exception as exc:
            report.update(status="PAGE_LOAD_FAILED", error_type=type(exc).__name__)
            return report
        report["page_loader_result"] = _describe(loaded)
        inputs = _extract_inputs(loaded)
        if inputs is None:
            report.update(status="PAGE_LOADER_SCHEMA_UNRECOGNISED")
            return report
        observed, seed = inputs
        try:
            result = operator.run_page(
                observed=observed, authoritative_seed_mask=seed, page=PAGE
            )
        except Exception as exc:
            report.update(status="FROZEN_RUN_FAILED", error_type=type(exc).__name__)
            return report
        report["page_result"] = _describe(result)
        audit = _threshold_audit(getattr(result, "p_print", None))
        report["frozen_threshold_audit"] = audit
        report["status"] = audit["status"]
        report["adapter_equivalence"] = "NOT_RUN_INPUT_SCHEMA_UNVERIFIED"
        report["next_requirement"] = (
            "Inspect incumbent_adapter input/output columns and registered eligibility "
            "before comparing decisions at identical coordinates."
        )
        return report

    return router
