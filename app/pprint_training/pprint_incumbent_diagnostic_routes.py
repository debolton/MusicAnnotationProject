"""Temporary authenticated, read-only V8.2f PRINT equivalence diagnostic.

Remove route and PPRINT_DIAGNOSTIC_TOKEN after use. Does not alter frozen
models, policies, assessment data or promotion state.
"""
from __future__ import annotations

import dataclasses
import inspect
import os
import secrets

import cv2
import numpy as np
import pandas as pd
from fastapi import APIRouter, Header, HTTPException

DATASET_ID = "40ba7e10aa5665b0e9cdcdd959ce6c5cf93ec81712454c0967007fce8c711019"
PAGE = "Doyen parts A4_Page_07"
KEYS = ["dataset_id", "page", "y", "x"]
PRINT_THRESHOLD = 0.995
PRINT_MARGIN = 0.990
MIN_PRINT_RUN = 2


def _describe(value):
    """Report metadata, not raw page images, probabilities or features."""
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
    if observed.ndim != 2 or observed.dtype != np.uint8 or seed.shape != observed.shape or seed.dtype != np.uint8:
        return None
    return observed, seed


def _audit_and_compare(result, observed, adapters):
    """Reconstruct the registered binary PRINT rule and compare every eligible pixel."""
    p = getattr(result, "p_print", None)
    mask = getattr(result, "authoritative_mask", None)
    routes = getattr(result, "baseline_routes", None)
    if not isinstance(p, np.ndarray) or p.shape != observed.shape or p.ndim != 2:
        return {"status": "INVALID_PROBABILITY_SHAPE"}
    if not isinstance(mask, np.ndarray) or mask.shape != observed.shape or not isinstance(routes, dict):
        return {"status": "ELIGIBILITY_SCHEMA_UNVERIFIED"}
    preserve = routes.get("preserve")
    if not isinstance(preserve, np.ndarray) or preserve.shape != observed.shape:
        return {"status": "ELIGIBILITY_SCHEMA_UNVERIFIED"}

    eligible = mask.astype(bool) & (observed < 200) & ~preserve.astype(bool)
    ys, xs = np.where(eligible)
    finite = np.isfinite(p)
    bad = eligible & ~finite
    audit = {
        "status": "PROBABILITY_COVERAGE_OK" if not bad.any() else "NONFINITE_INSIDE_ELIGIBILITY",
        "eligibility_rule": "authoritative_mask & (observed < 200) & ~baseline_routes['preserve']",
        "eligible_pixels": int(len(ys)),
        "nonfinite_total": int((~finite).sum()),
        "nonfinite_inside_eligibility": int(bad.sum()),
        "nonfinite_outside_eligibility": int((~finite & ~eligible).sum()),
        "print_threshold": PRINT_THRESHOLD,
        "print_margin": PRINT_MARGIN,
        "minimum_connected_run": MIN_PRINT_RUN,
    }
    if bad.any():
        return {"status": "NONFINITE_INSIDE_ELIGIBILITY", "frozen_threshold_audit": audit,
                "adapter_equivalence": "NOT_RUN"}
    values = p[ys, xs]
    if ((values < 0) | (values > 1)).any():
        audit["status"] = "PROBABILITY_OUT_OF_RANGE"
        return {"status": audit["status"], "frozen_threshold_audit": audit,
                "adapter_equivalence": "NOT_RUN"}
    audit["maximum_finite_p_print_inside_eligibility"] = float(values.max()) if len(values) else None
    # The adapter's binary classifier uses p_annotation = 1 - p_print.
    # Margin >= 0.990 is therefore equivalent to p_print >= 0.995.
    selected = (values >= PRINT_THRESHOLD) & ((2.0 * values - 1.0) >= PRINT_MARGIN)
    audit["eligible_threshold_qualified_pixels"] = int(selected.sum())
    strict = np.zeros(observed.shape, dtype=bool)
    if selected.any():
        provisional = np.zeros(observed.shape, dtype=np.uint8)
        provisional[ys[selected], xs[selected]] = 1
        count, labels, stats, _ = cv2.connectedComponentsWithStats(provisional, connectivity=8)
        for cid in range(1, count):
            if stats[cid, cv2.CC_STAT_AREA] >= MIN_PRINT_RUN:
                strict |= labels == cid
    audit["eligible_after_connected_run_filter"] = int(strict[eligible].sum())

    if not len(ys):
        return {"status": "NO_ELIGIBLE_PIXELS", "frozen_threshold_audit": audit,
                "adapter_equivalence": "NOT_RUN_EMPTY_POPULATION"}

    # Actual adapter schema, verified from pprint_assessment_adaptors.py:
    # input: dataset_id,page,y,x; output: those keys + incumbent_print.
    challenger = pd.DataFrame({"dataset_id": DATASET_ID, "page": PAGE,
                               "y": ys.astype(np.int64), "x": xs.astype(np.int64)})
    try:
        returned = adapters.incumbent_adapter(challenger)
    except Exception as exc:
        return {"status": "ADAPTER_CALL_FAILED", "error_type": type(exc).__name__,
                "frozen_threshold_audit": audit, "adapter_equivalence": "NOT_RUN"}
    if not isinstance(returned, pd.DataFrame) or not set(KEYS + ["incumbent_print"]) <= set(returned):
        return {"status": "ADAPTER_OUTPUT_SCHEMA_INVALID", "frozen_threshold_audit": audit,
                "adapter_equivalence": "NOT_RUN"}
    if len(returned) != len(challenger) or returned.duplicated(KEYS).any():
        return {"status": "ADAPTER_COORDINATE_COVERAGE_FAILED", "frozen_threshold_audit": audit,
                "adapter_equivalence": "NOT_RUN"}
    try:
        joined = challenger.merge(returned[KEYS + ["incumbent_print"]], on=KEYS,
                                  how="left", validate="one_to_one", indicator=True)
        if not joined["_merge"].eq("both").all():
            raise ValueError("missing coordinates")
        decisions = joined["incumbent_print"]
        if decisions.isna().any() or not decisions.isin([True, False, 0, 1]).all():
            raise ValueError("invalid binary decisions")
        actual = decisions.to_numpy(dtype=bool)
    except (ValueError, TypeError, KeyError):
        return {"status": "ADAPTER_COORDINATE_COVERAGE_FAILED", "frozen_threshold_audit": audit,
                "adapter_equivalence": "NOT_RUN"}
    expected = strict[ys, xs]
    mismatched = np.flatnonzero(expected != actual)
    examples = [{"y": int(ys[i]), "x": int(xs[i]),
                 "frozen_print": bool(expected[i]), "adapter_print": bool(actual[i])}
                for i in mismatched[:10]]
    equivalent = len(mismatched) == 0
    return {
        "status": "PASS_COORDINATE_EQUIVALENCE" if equivalent else "FAIL_COORDINATE_EQUIVALENCE",
        "frozen_threshold_audit": audit,
        "adapter_equivalence": {
            "status": "PASS" if equivalent else "FAIL",
            "coordinates_checked": int(len(ys)),
            "frozen_print_pixels": int(expected.sum()),
            "adapter_print_pixels": int(actual.sum()),
            "disagreements": int(len(mismatched)),
            "mismatch_examples_yx": examples,
            "scope": "All registered eligible coordinates on this one page; not whole-cohort validation",
        },
    }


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
        report = {"dataset_id": DATASET_ID, "page": PAGE,
                  "status": "INSPECTION_NOT_YET_RUN",
                  "run_page_signature": str(inspect.signature(operator.run_page)),
                  "page_loader_signature": str(inspect.signature(loader)),
                  "incumbent_adapter_signature": str(inspect.signature(adapters.incumbent_adapter))}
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
            result = operator.run_page(observed=observed,
                                       authoritative_seed_mask=seed, page=PAGE)
        except Exception as exc:
            report.update(status="FROZEN_RUN_FAILED", error_type=type(exc).__name__)
            return report
        report["page_result"] = _describe(result)
        try:
            report.update(_audit_and_compare(result, observed, adapters))
        except Exception as exc:
            report.update(status="DIAGNOSTIC_FAILED", error_type=type(exc).__name__,
                          adapter_equivalence="NOT_RUN")
        return report

    return router
