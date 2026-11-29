from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from . import store
from .mask_review_api import png
from .correction_pipeline import (
    A5_N88_APPLY_TO_OPERATIONAL_OUTPUT,
)
from .packaging_api import finalise_approved_page
import cv2


class Approval(BaseModel):
    status: str
    note: str = ""
    mask_status: str | None = None
    a1_status: str | None = None
    a5_n88_status: str | None = None
    a5_n88_failure_stage: str | None = None
    a5_n88_failure_type: str | None = None


def read_session_png(
    sid: str,
    filename: str,
    colour: bool = False,
):
    path = store.folder(sid) / filename
    flags = cv2.IMREAD_COLOR if colour else cv2.IMREAD_GRAYSCALE
    image = cv2.imread(str(path), flags)
    if image is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session artefact not found: {filename}",
        )
    return image


def create_correction_review_router(
    queue_store,
    *,
    get_a1_operator=None,
    get_a5_n88_config=None,
    a5_n88_bundle_dir=None,
):
    router = APIRouter()

    @router.get("/api/session/{sid}/result")
    def result(sid: str):
        return png(read_session_png(sid, "operational_corrected.png"))

    @router.get("/api/session/{sid}/a5-n88")
    def a5_n88_result(sid: str):
        return png(read_session_png(sid, "a5_n88_corrected.png"))

    @router.get("/api/session/{sid}/diagnostic/{name}")
    def diagnostic(sid: str, name: str):
        names = {
            "a1": "a1_corrected.png",
            "operational": "operational_corrected.png",
            "a5_n88": "a5_n88_corrected.png",
            "decisions": "a5_n88_decision_overlay.png",
            "m5": "operational_corrected.png",
        }
        filename = names.get(name)
        if filename is None:
            raise HTTPException(404, "Unknown diagnostic")
        return png(
            read_session_png(
                sid,
                filename,
                colour=name == "decisions",
            )
        )

    @router.post("/api/session/{sid}/approval")
    def approval(sid: str, value: Approval, request: Request):
        if value.status not in {
            "approved",
            "return_to_mask",
            "flag_failure",
        }:
            raise HTTPException(400, f"Invalid status: {value.status}")

        review_statuses = {"approved", "rejected", "not_reviewed"}
        for field_name, field_value in (
            ("mask_status", value.mask_status),
            ("a1_status", value.a1_status),
            ("a5_n88_status", value.a5_n88_status),
        ):
            if field_value is not None and field_value not in review_statuses:
                raise HTTPException(
                    400,
                    f"Invalid {field_name}: {field_value}",
                )

        page = queue_store.get_page(sid)
        if page["correction_review_status"] != "READY":
            raise HTTPException(
                409,
                "Correction is not ready for review",
            )

        directory = store.folder(sid)
        if not directory.exists():
            raise HTTPException(404, f"Unknown session: {sid}")

        record = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "session_id": sid,
            "status": value.status,
            "mask_status": value.mask_status
            or ("approved" if value.status == "approved" else "rejected"),
            "a1_status": value.a1_status
            or ("approved" if value.status == "approved" else "rejected"),
            "a5_n88_status": value.a5_n88_status
            or ("approved" if value.status == "approved" else "rejected"),
            "a5_n88_failure_stage": value.a5_n88_failure_stage,
            "a5_n88_failure_type": value.a5_n88_failure_type,
            "note": value.note,
            "operational_output_stage": (
                "A5_N88"
                if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
                else "NOTEBOOK87_A1"
            ),
            "a5_n88_applied_to_operational_output": bool(
                A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
            ),
        }
        (directory / "whole_page_review.json").write_text(
            json.dumps(record, indent=2),
            encoding="utf-8",
        )

        all_approved = (
            record["mask_status"] == "approved"
            and record["a1_status"] == "approved"
            and record["a5_n88_status"] == "approved"
        )

        if value.status == "approved" and all_approved:
            queue_store.update_page(
                sid,
                correction_review_status="APPROVED",
            )
        elif value.status == "return_to_mask":
            queue_store.update_page(
                sid,
                correction_review_status="REJECTED",
            )
        else:
            queue_store.update_page(
                sid,
                correction_review_status="REJECTED",
                last_error_stage=(
                    value.a5_n88_failure_stage or "CORRECTION_REVIEW"
                ),
                last_error_type=(
                    value.a5_n88_failure_type or "HUMAN_REVIEW_FAILURE"
                ),
                last_error_message=value.note,
            )

        output = {}
        if value.status == "approved" and all_approved:
            try:
                output = finalise_approved_page(
                    queue_store=queue_store,
                    sid=sid,
                    get_a1_operator=get_a1_operator,
                    get_a5_n88_config=get_a5_n88_config,
                    a5_n88_bundle_dir=a5_n88_bundle_dir,
                )
            except Exception as exc:
                queue_store.update_page(
                    sid,
                    last_error_stage="APPROVAL_OUTPUT",
                    last_error_type=type(exc).__name__,
                    last_error_message=str(exc),
                )
                raise HTTPException(500, f"Approval output failed: {type(exc).__name__}: {exc}") from exc
        return {
            "ok": True,
            "status": value.status,
            **output,
            "finish_url": None,
            "return_to_mask_url": (
                f"/api/session/{sid}/return-to-mask"
                if value.status == "return_to_mask"
                else None
            ),
            "corrected_url": f"/api/session/{sid}/result",
            "decision_overlay_url": (
                f"/api/session/{sid}/diagnostic/decisions"
            ),
        }

    @router.post("/api/session/{sid}/approve")
    def approve_compatibility(
        sid: str,
        value: Approval,
        request: Request,
    ):
        return approval(sid=sid, value=value, request=request)

    return router
