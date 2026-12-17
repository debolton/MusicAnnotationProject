"""Temporary authenticated, read-only V8.2f probability coverage diagnostic.

Reports non-finite p_print locations inside/outside the registered eligible
population. Does not claim incumbent-adapter equivalence. Remove after use.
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
    elif isinstance(loaded, dict) and {"observed", "reviewed_seed"} <= set(loaded):
        observed, seed = loaded["observed"], loaded["reviewed_seed"]
    else:
        return None
    if not isinstance(observed, np.ndarray) or not isinstance(seed, np.ndarray):
        return None
    if observed.ndim != 2 or observed.shape != seed.shape:
        return None
    return observed, seed


def _probability_audit(result, observed):
    p = getattr(result, "p_print", None)
    mask = getattr(result, "authoritative_mask", None)
    routes = getattr(result, "baseline_routes", None)
    preserve = routes.get("preserve") if isinstance(routes, dict) else None
    if not all(isinstance(a, np.ndarray) and a.shape == observed.shape
               for a in (p, mask, preserve)):
        return {"status": "ELIGIBILITY_OR_PROBABILITY_SCHEMA_INVALID"}
    if p.ndim != 2 or not np.issubdtype(p.dtype, np.number):
        return {"status": "INVALID_PROBABILITY_SHAPE_OR_DTYPE"}
    if mask.dtype != np.bool_ or preserve.dtype != np.bool_:
        return {"status": "INVALID_ELIGIBILITY_MASK_DTYPE"}

    # Registered population: dark pixels in the authoritative mask, not
    # already preserved by the frozen V7.8 route.
    eligible = mask & (observed < 200) & ~preserve
    finite = np.isfinite(p)
    nonfinite = ~finite
    inside = nonfinite & eligible
    outside = nonfinite & ~eligible
    finite_eligible = finite & eligible
    invalid_range = finite & ((p < 0) | (p > 1))
    eligible_invalid_range = invalid_range & eligible
    qualified = finite_eligible & (p >= PRINT_THRESHOLD) & ((2 * p - 1) >= PRINT_MARGIN)

    report = {
        "status": "PROBABILITY_COVERAGE_OK",
        "eligibility_rule": "authoritative_mask & (observed < 200) & ~baseline_routes.preserve",
        "eligibility_rule_source": "registered V8 observed-print population; verify against deployed assessment adapter",
        "total_pixels": int(p.size),
        "eligible_pixels": int(np.count_nonzero(eligible)),
        "nonfinite_total": int(np.count_nonzero(nonfinite)),
        "nonfinite_inside_eligibility": int(np.count_nonzero(inside)),
        "nonfinite_outside_eligibility": int(np.count_nonzero(outside)),
        "nan_total": int(np.count_nonzero(np.isnan(p))),
        "positive_infinity_total": int(np.count_nonzero(np.isposinf(p))),
        "negative_infinity_total": int(np.count_nonzero(np.isneginf(p))),
        "finite_eligible_pixels": int(np.count_nonzero(finite_eligible)),
        "out_of_range_finite_total": int(np.count_nonzero(invalid_range)),
        "out_of_range_finite_inside_eligibility": int(np.count_nonzero(eligible_invalid_range)),
        "maximum_finite_p_print_inside_eligibility": (
            float(np.max(p[finite_eligible])) if np.any(finite_eligible) else None
        ),
        "print_threshold": PRINT_THRESHOLD,
        "print_margin": PRINT_MARGIN,
        "minimum_connected_run": MIN_PRINT_RUN,
        "eligible_threshold_qualified_pixels": int(np.count_nonzero(qualified)),
        "nonfinite_eligible_examples_yx": [list(map(int, pair)) for pair in np.argwhere(inside)[:10]],
    }
    if not np.any(eligible):
        report["status"] = "NO_ELIGIBLE_PIXELS"
    elif np.any(inside):
        report["status"] = "NONFINITE_INSIDE_ELIGIBILITY"
    elif np.any(eligible_invalid_range):
        report["status"] = "OUT_OF_RANGE_INSIDE_ELIGIBILITY"
    elif np.any(qualified):
        # Only calculate spatial components when needed; never treat the
        # threshold candidate map as proof of the operator's final decision.
        try:
            import cv2
            count, labels, stats, _ = cv2.connectedComponentsWithStats(
                qualified.astype(np.uint8), connectivity=8
            )
            accepted = np.zeros(qualified.shape, dtype=bool)
            for component in range(1, count):
                if stats[component, cv2.CC_STAT_AREA] >= MIN_PRINT_RUN:
                    accepted[labels == component] = True
            report["eligible_after_connected_run_filter"] = int(accepted.sum())
        except Exception as exc:
            report.update(status="CONNECTED_COMPONENT_FAILURE", error_type=type(exc).__name__)
    else:
        report["eligible_after_connected_run_filter"] = 0
    return report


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
            report["status"] = "PAGE_LOADER_SCHEMA_UNRECOGNISED"
            return report
        observed, seed = inputs
        try:
            result = operator.run_page(observed=observed, authoritative_seed_mask=seed, page=PAGE)
        except Exception as exc:
            report.update(status="FROZEN_RUN_FAILED", error_type=type(exc).__name__)
            return report
        report["page_result"] = _describe(result)
        try:
            audit = _probability_audit(result, observed)
        except Exception as exc:
            audit = {"status": "UNEXPECTED_DIAGNOSTIC_ERROR", "error_type": type(exc).__name__}
        report["frozen_threshold_audit"] = audit
        report["status"] = audit["status"]
        report["adapter_equivalence"] = "NOT_RUN_INPUT_SCHEMA_UNVERIFIED"
        report["next_requirement"] = (
            "If nonfinite_inside_eligibility > 0, inspect operator scoring coverage; "
            "otherwise inspect incumbent_adapter input/output schema and compare exact eligible coordinates."
        )
        return report

    return router
