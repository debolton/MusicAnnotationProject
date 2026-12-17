"""Temporary authenticated, read-only V8.2f PageResult diagnostic.

Runs one frozen page, inspects its result, but does NOT claim adapter
 equivalence until the final PRINT-map and adapter row schemas are known.
Remove this route and its token after diagnosis.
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


def _describe(value):
    """Report types and shapes, never full images or sensitive raw data."""
    if isinstance(value, np.ndarray):
        result = {"type": "ndarray", "shape": list(value.shape), "dtype": str(value.dtype)}
        if value.size and np.issubdtype(value.dtype, np.number):
            finite = value[np.isfinite(value)]
            if finite.size:
                result.update(min=float(finite.min()), max=float(finite.max()))
        return result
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
    """Accept only unambiguous loader schemas; never swap mask and image."""
    if isinstance(loaded, (tuple, list)) and len(loaded) == 2:
        observed, seed = loaded
    elif isinstance(loaded, dict):
        if "observed" not in loaded or "reviewed_seed" not in loaded:
            return None
        observed, seed = loaded["observed"], loaded["reviewed_seed"]
    else:
        return None
    if not isinstance(observed, np.ndarray) or not isinstance(seed, np.ndarray):
        return None
    if observed.ndim != 2 or seed.shape != observed.shape:
        return None
    return observed, seed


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
            raise HTTPException(409, "Operator or page loader not configured")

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
            # No raw exception message: may include internal S3 object identities.
            report.update(status="PAGE_LOAD_FAILED", error_type=type(exc).__name__)
            return report
        report["page_loader_result"] = _describe(loaded)
        inputs = _extract_inputs(loaded)
        if inputs is None:
            report["status"] = "PAGE_LOADER_SCHEMA_UNRECOGNISED"
            report["next_requirement"] = "Supply page_loader return schema; frozen operator was not invoked."
            return report
        observed, seed = inputs
        try:
            result = operator.run_page(
                observed=observed,
                authoritative_seed_mask=seed,
                page=PAGE,
            )
        except Exception as exc:
            report.update(status="FROZEN_RUN_FAILED", error_type=type(exc).__name__)
            return report
        report["page_result"] = _describe(result)
        report["next_requirement"] = (
            "Identify PageResult's final binary PRINT map and the adapter's required "
            "DataFrame columns before implementing pixel-level equivalence."
        )
        return report

    return router
