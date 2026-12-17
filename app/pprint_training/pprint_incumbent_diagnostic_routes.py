"""Temporary authenticated, read-only V8.2f diagnostic.

Reports frozen probability decisions and, only when the actual adapter input
schema is supplied, compares them with incumbent_adapter at identical pixels.
Remove route and token after diagnosis.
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
THRESHOLD = 0.995
MARGIN = 0.990
MIN_RUN = 2


def _describe(value):
    if isinstance(value, np.ndarray):
        out = {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        if value.size and np.issubdtype(value.dtype, np.number):
            finite = value[np.isfinite(value)]
            if finite.size:
                out.update(min=float(finite.min()), max=float(finite.max()))
        return out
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


def _frozen_threshold_map(p_print):
    """Threshold and connected-component rule; NOT necessarily full operator routing."""
    import cv2
    p = np.asarray(p_print, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid calibrated PRINT probability map")
    provisional = (p >= THRESHOLD) & ((2 * p - 1) >= MARGIN)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        provisional.astype(np.uint8), connectivity=8
    )
    accepted = np.zeros(p.shape, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_RUN:
            accepted[labels == i] = True
    return provisional, accepted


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
            "status": "FROZEN_THRESHOLD_INSPECTION_NOT_ADAPTER_EQUIVALENCE",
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
            report["status"] = "PAGE_LOADER_SCHEMA_UNRECOGNISED"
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
        try:
            p = result.p_print
            if not isinstance(p, np.ndarray) or p.shape != observed.shape:
                raise ValueError("Unexpected p_print shape")
            provisional, accepted = _frozen_threshold_map(p)
            report["frozen_threshold_audit"] = {
                "threshold": THRESHOLD,
                "margin": MARGIN,
                "min_connected_run": MIN_RUN,
                "connectivity": 8,
                "maximum_p_print": float(np.max(p)),
                "threshold_qualified_pixels": int(provisional.sum()),
                "spatially_accepted_pixels": int(accepted.sum()),
                "whole_page_pixels": int(p.size),
            }
        except Exception as exc:
            report.update(status="FROZEN_THRESHOLD_FAILED", error_type=type(exc).__name__)
            return report

        # Do not fabricate challenger rows or infer the adapter's coordinate schema.
        # The assessment adapter's genuine input DataFrame and output column names
        # must be verified before any pixel-level equivalence claim is possible.
        report["adapter_equivalence"] = {
            "status": "NOT_RUN_INPUT_SCHEMA_UNVERIFIED",
            "reason": "Actual incumbent_adapter input/output columns and eligible-coordinate construction are not supplied.",
            "required_next_step": "Inspect pprint_assessment_adaptors.py and assessment caller, then pass their real coordinate rows to incumbent_adapter.",
        }
        return report

    return router
