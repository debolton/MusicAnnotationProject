"""Temporary, read-only, authenticated interface diagnostic for P_PRINT Step 9.

This endpoint deliberately does NOT claim operator/adapter equivalence until
actual run_page and adapter contracts are supplied and checked.
"""
from __future__ import annotations
import inspect
import os
import secrets
from fastapi import APIRouter, Header, HTTPException

DATASET_ID = "40ba7e10aa5665b0e9cdcdd959ce6c5cf93ec81712454c0967007fce8c711019"
PAGE = "Doyen parts A4_Page_07"


def make_diagnostic_router(ensure_configured):
    router = APIRouter(prefix="/internal/pprint-diagnostic", tags=["temporary diagnostic"])

    @router.get("/doyen-07")
    def diagnose(x_diagnostic_token: str | None = Header(default=None)):
        expected = os.environ.get("PPRINT_DIAGNOSTIC_TOKEN", "")
        if not expected or not x_diagnostic_token or not secrets.compare_digest(x_diagnostic_token, expected):
            raise HTTPException(status_code=404, detail="Not found")
        ensure_configured()
        from . import pprint_assessment_adaptors as adapters
        result = {"dataset_id": DATASET_ID, "page": PAGE,
                  "status": "INTERFACE_INSPECTION_ONLY_NOT_EQUIVALENCE"}
        for name in ("incumbent_adapter", "configure_adaptors"):
            fn = getattr(adapters, name, None)
            result[name] = {"available": callable(fn),
                            "signature": str(inspect.signature(fn)) if callable(fn) else None}
        candidates = {}
        for name, value in vars(adapters).items():
            if name.startswith("__"):
                continue
            if "operator" in name.lower() or "loader" in name.lower():
                if not inspect.isclass(value) and not inspect.ismodule(value):
                    candidates[name] = {"type": type(value).__name__,
                                        "has_run_page": callable(getattr(value, "run_page", None)),
                                        "run_page_signature": str(inspect.signature(value.run_page))
                                        if callable(getattr(value, "run_page", None)) else None}
        result["adapter_objects"] = candidates
        result["next_requirement"] = "Wire actual run_page inputs and final binary output after reviewing these contracts; do not interpret zero incumbent PRINT as validated."
        return result

    return router
