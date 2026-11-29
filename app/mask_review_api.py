from __future__ import annotations

from datetime import datetime, timezone

import cv2
import json
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from . import store
from .correction_pipeline import require_image, write_png
from .queue_models import JobStage


class Stroke(BaseModel):
    mode: str
    brush: float
    points: list[list[float]]
    view_width: int
    view_height: int


def png(image: np.ndarray) -> Response:
    value = np.asarray(image)
    if value.ndim not in (2, 3):
        raise RuntimeError(
            "PNG response image must be 2-D greyscale or 3-D colour"
        )
    if value.dtype != np.uint8:
        if not np.issubdtype(value.dtype, np.number):
            raise RuntimeError("PNG response must contain numeric values")
        if not np.isfinite(value).all():
            raise RuntimeError("PNG response contains non-finite values")
        value = np.clip(value, 0, 255).astype(np.uint8)
    value = np.ascontiguousarray(value)
    ok, encoded = cv2.imencode(".png", value)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return Response(
        content=encoded.tobytes(),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )


def overlay(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    gray = require_image(gray, "overlay gray")
    mask = require_image(mask, "overlay mask", gray.shape)
    base = cv2.cvtColor(
        np.clip(gray, 0, 255).astype(np.uint8),
        cv2.COLOR_GRAY2BGR,
    )
    active = mask > 0
    colour = base.copy()
    colour[active] = (60, 60, 255)
    return cv2.addWeighted(base, 0.62, colour, 0.38, 0)


def _require_editable(queue_store, sid: str) -> dict:
    try:
        page = queue_store.get_page(sid)
    except KeyError as exc:
        raise HTTPException(404, f"Unknown session: {sid}") from exc
    if page["mask_review_status"] == "AUTHORISED":
        raise HTTPException(
            status_code=409,
            detail=(
                "The mask is authorised and locked. Use return-to-mask "
                "before amending it."
            ),
        )
    if page["mask_review_status"] not in {"READY", "IN_PROGRESS"}:
        raise HTTPException(
            status_code=409,
            detail=(
                "Mask is not available for review: "
                f"{page['mask_review_status']}"
            ),
        )
    return page


def create_mask_review_router(queue_store):
    router = APIRouter()

    @router.get("/api/session/{sid}/image")
    def image(sid: str):
        return png(store.load(sid)["gray"])

    @router.get("/api/session/{sid}/overlay")
    def session_overlay(sid: str, rev: int = 0):
        try:
            session = store.load(sid)
            return png(overlay(session["gray"], session["working"]))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Overlay generation failed",
                    "session_id": sid,
                    "revision": rev,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            ) from exc

    @router.post("/api/session/{sid}/stroke")
    def stroke(sid: str, stroke_data: Stroke):
        _require_editable(queue_store, sid)
        session = store.load(sid)
        height, width = session["working"].shape
        sx = width / max(stroke_data.view_width, 1)
        sy = height / max(stroke_data.view_height, 1)
        points = [
            (round(point[0] * sx), round(point[1] * sy))
            for point in stroke_data.points
        ]
        if not points:
            raise HTTPException(400, "Stroke must contain at least one point")
        brush = max(1, round(stroke_data.brush * (sx + sy) / 2))
        stroke_mask = np.zeros((height, width), np.uint8)
        if len(points) == 1:
            cv2.circle(
                stroke_mask,
                points[0],
                max(1, brush // 2),
                255,
                -1,
            )
        else:
            for start, end in zip(points, points[1:]):
                cv2.line(
                    stroke_mask,
                    start,
                    end,
                    255,
                    brush,
                    cv2.LINE_AA,
                )
        if stroke_data.mode == "add":
            session["working"][stroke_mask > 0] = 255
        elif stroke_data.mode == "erase":
            session["working"][stroke_mask > 0] = 0
        else:
            raise HTTPException(
                400,
                "Stroke mode must be 'add' or 'erase'",
            )
        store.save(sid, session)
        audit = store.audit(sid)
        audit["revision"] = int(audit.get("revision", 0)) + 1
        audit["operation_sequence"] = int(
            audit.get("operation_sequence", 0)
        ) + 1
        revision = audit["revision"]
        audit.setdefault("events", []).append(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "revision": revision,
                "operation": stroke_data.mode,
                "points": len(points),
            }
        )
        store.put_audit(sid, audit)
        write_png(
            store.folder(sid) / f"mask_revision_{revision:03d}.png",
            session["working"],
        )
        queue_store.update_page(sid, mask_review_status="IN_PROGRESS")
        return {
            "revision": revision,
            "overlay_url": f"/api/session/{sid}/overlay?rev={revision}",
        }

    @router.post("/api/session/{sid}/undo")
    def undo(sid: str):
        _require_editable(queue_store, sid)
        audit = store.audit(sid)
        current_revision = int(audit.get("revision", 0))
        if current_revision <= 0:
            return {
                "revision": 0,
                "overlay_url": f"/api/session/{sid}/overlay?rev=0",
            }
        revision = current_revision - 1
        path = store.folder(sid) / f"mask_revision_{revision:03d}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise HTTPException(
                status_code=409,
                detail=f"Mask revision {revision} is unavailable",
            )
        session = store.load(sid)
        if mask.shape != session["gray"].shape:
            raise HTTPException(409, "Stored mask revision has wrong shape")
        session["working"] = mask
        store.save(sid, session)
        audit["revision"] = revision
        audit["operation_sequence"] = int(
            audit.get("operation_sequence", 0)
        ) + 1
        audit.setdefault("events", []).append(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "revision": revision,
                "operation": "undo",
            }
        )
        store.put_audit(sid, audit)
        queue_store.update_page(sid, mask_review_status="IN_PROGRESS")
        return {
            "revision": revision,
            "overlay_url": f"/api/session/{sid}/overlay?rev={revision}",
        }

    @router.get(
        "/api/session/{sid}/status"
    )
    def session_status(
        sid: str,
    ):
        try:
            page = queue_store.get_page(
                sid
            )

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Unknown session: "
                    f"{sid}"
                ),
            ) from exc

        correction_status = (
            page["correction_status"]
        )

        correction_complete = (
            correction_status
            == "SUCCEEDED"
        )

        response = {
            "session_id": sid,

            "batch_id": (
                page["batch_id"]
            ),

            "page_index": (
                page["page_index"]
            ),

            "yolo_status": (
                page["yolo_status"]
            ),

            "mask_review_status": (
                page["mask_review_status"]
            ),

            "authoritative_revision": (
                page[
                    "authoritative_revision"
                ]
            ),

            "correction_status": (
                correction_status
            ),

            "correction_review_status": (
                page[
                    "correction_review_status"
                ]
            ),

            "last_error_stage": (
                page["last_error_stage"]
            ),

            "last_error_type": (
                page["last_error_type"]
            ),

            "last_error_message": (
                page[
                    "last_error_message"
                ]
            ),

            "original_url": (
                f"/api/session/{sid}/image"
            ),

            "corrected_url": (
                f"/api/session/{sid}/result"
                if correction_complete
                else None
            ),

            "a5_n88_url": (
                f"/api/session/{sid}/a5-n88"
                if correction_complete
                else None
            ),

            "decision_overlay_url": (
                (
                    f"/api/session/{sid}"
                    "/diagnostic/decisions"
                )
                if correction_complete
                else None
            ),
        }

        if correction_complete:
            audit_path = (
                store.folder(sid)
                / "operational_correction_audit.json"
            )

            if not audit_path.is_file():
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Correction is marked SUCCEEDED "
                        "but operational correction audit "
                        "is missing."
                    ),
                )

            try:
                audit = json.loads(
                    audit_path.read_text(
                        encoding="utf-8"
                    )
                )

            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Correction is marked SUCCEEDED "
                        "but its audit record is unreadable: "
                        f"{exc}"
                    ),
                ) from exc

            response[
                "operational_stage"
            ] = audit.get(
                "operational_output_stage"
            )

            response[
                "diagnostics"
            ] = {
                "prepared_mask_pixels": (
                    audit.get(
                        "prepared_mask_pixels"
                    )
                ),

                "ambiguous_pixels": (
                    audit.get(
                        "ambiguous_pixels"
                    )
                ),

                "a5_n88_eligible_pixels": (
                    audit.get(
                        "a5_n88_eligible_pixels"
                    )
                ),

                "a5_n88_clean_pixels": (
                    audit.get(
                        "a5_n88_final_clean_pixels"
                    )
                ),

                "a5_n88_changed_from_a1": (
                    audit.get(
                        "a5_n88_changed_from_a1_pixels"
                    )
                ),

                "outside_mask_drift": (
                    audit.get(
                        "a5_n88_outside_mask_drift"
                    )
                ),

                "non_clean_a1_regression": (
                    audit.get(
                        "a5_n88_non_clean_a1_regression"
                    )
                ),
            }

        return response

    @router.get("/api/session/{sid}/mask")
    def session_mask(sid: str):
        mask = np.asarray(store.load(sid)["working"])
        if mask.ndim != 2:
            raise HTTPException(500, f"Working mask shape is {mask.shape}")
        return png(np.where(mask > 0, 255, 0).astype(np.uint8))

    @router.post("/api/session/{sid}/authorise-mask")
    def authorise_mask(sid: str):
        page = _require_editable(queue_store, sid)
        session = store.load(sid)
        observed = require_image(session["gray"], "observed session page")
        reviewed = require_image(
            session["working"],
            "reviewed authoritative seed",
            observed.shape,
        )
        audit = store.audit(sid)
        revision = int(audit.get("revision", 0))
        directory = store.folder(sid)
        write_png(
            directory / "reviewed_authoritative_seed_mask.png",
            reviewed,
        )
        audit.setdefault("events", []).append(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "revision": revision,
                "operation": "authorise_mask",
            }
        )
        audit["authoritative_revision"] = revision
        store.put_audit(sid, audit)
        queue_store.update_page(
            sid,
            mask_review_status="AUTHORISED",
            authoritative_revision=revision,
            correction_status="PENDING",
            correction_review_status="NOT_READY",
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )
        queue_store.enqueue(
            batch_id=page["batch_id"],
            page_id=sid,
            stage=JobStage.CORRECTION,
            priority=30 + int(page["page_index"]),
        )
        return {
            "ok": True,
            "session_id": sid,
            "authoritative_revision": revision,
            "correction_status": "PENDING",

            "status_url": (
                f"/api/session/{sid}/status"
            ),

            "original_url": (
                f"/api/session/{sid}/image"
            ),

            "corrected_url": (
                f"/api/session/{sid}/result"
            ),

            "a5_n88_url": (
                f"/api/session/{sid}/a5-n88"
            ),

            "decision_overlay_url": (
                f"/api/session/{sid}"
                "/diagnostic/decisions"
            ),
        }

    @router.post("/api/session/{sid}/authorise")
    def authorise_compatibility(sid: str):
        return authorise_mask(sid)

    @router.post("/api/session/{sid}/return-to-mask")
    def return_to_mask(sid: str):
        try:
            page = queue_store.get_page(sid)
        except KeyError as exc:
            raise HTTPException(404, f"Unknown session: {sid}") from exc
        if page["mask_review_status"] != "AUTHORISED":
            raise HTTPException(409, "Mask is not currently authorised")
        if page["correction_status"] == "RUNNING":
            raise HTTPException(
                409,
                "Correction is currently running and cannot be invalidated",
            )
        directory = store.folder(sid)
        for name in (
            "a1_corrected.png",
            "a5_n88_corrected.png",
            "operational_corrected.png",
            "a5_n88_decision_overlay.png",
            "a5_n88_live_pixel_diagnostics.csv",
            "a5_n88_final_clean_diagnostics.csv",
            "a5_n88_diagnostic_export_manifest.json",
            "operational_correction_audit.json",
            "correction_failure.json",
            "whole_page_review.json",
            "package_manifest.json",
            "training_evidence_upload.json",
            "hf_04_5_training_and_audit.zip",
        ):
            path = directory / name
            if path.exists():
                path.unlink()
        audit = store.audit(sid)
        audit.setdefault("events", []).append(
            {
                "utc": datetime.now(timezone.utc).isoformat(),
                "revision": int(audit.get("revision", 0)),
                "operation": "return_to_mask",
            }
        )
        store.put_audit(sid, audit)
        queue_store.update_page(
            sid,
            mask_review_status="IN_PROGRESS",
            authoritative_revision=None,
            correction_status="PENDING",
            correction_review_status="NOT_READY",
            last_error_stage=None,
            last_error_type=None,
            last_error_message=None,
        )
        return {
            "ok": True,
            "session_id": sid,
            "mask_review_status": "IN_PROGRESS",
            "overlay_url": (
                f"/api/session/{sid}/overlay?rev="
                f"{int(audit.get('revision', 0))}"
            ),
        }

    return router


    @router.get(
        "/api/session/{sid}/status"
    )
    def session_status(
        sid: str,
    ):
        try:
            page = queue_store.get_page(
                sid
            )

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Unknown session: "
                    f"{sid}"
                ),
            ) from exc

        return {
            "session_id": sid,

            "batch_id": (
                page["batch_id"]
            ),

            "page_index": (
                page["page_index"]
            ),

            "yolo_status": (
                page["yolo_status"]
            ),

            "mask_review_status": (
                page["mask_review_status"]
            ),

            "authoritative_revision": (
                page[
                    "authoritative_revision"
                ]
            ),

            "correction_status": (
                page["correction_status"]
            ),

            "correction_review_status": (
                page[
                    "correction_review_status"
                ]
            ),

            "last_error_stage": (
                page["last_error_stage"]
            ),

            "last_error_type": (
                page["last_error_type"]
            ),

            "last_error_message": (
                page[
                    "last_error_message"
                ]
            ),

            "corrected_url": (
                f"/api/session/{sid}/result"
                if page["correction_status"]
                == "SUCCEEDED"
                else None
            ),

            "a5_n88_url": (
                f"/api/session/{sid}/a5-n88"
                if page["correction_status"]
                == "SUCCEEDED"
                else None
            ),

            "original_url": (
                f"/api/session/{sid}/image"
            ),

            "decision_overlay_url": (
                f"/api/session/{sid}"
                "/diagnostic/decisions"
                if page["correction_status"]
                == "SUCCEEDED"
                else None
            ),
        }