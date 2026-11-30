from __future__ import annotations

import asyncio
import inspect
from datetime import datetime, timezone
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator

from . import store
from .correction_pipeline import require_image, write_png
from .queue_models import JobStage


class Stroke(BaseModel):
    mode: Literal["add", "erase"]
    brush: float = Field(gt=0, le=500)
    points: list[tuple[float, float]] = Field(
        min_length=1,
        max_length=100_000,
    )
    view_width: int = Field(gt=0, le=50_000)
    view_height: int = Field(gt=0, le=50_000)

    @field_validator("brush")
    @classmethod
    def brush_must_be_finite(
        cls,
        value: float,
    ) -> float:
        if not np.isfinite(value):
            raise ValueError("brush must be finite")
        return value

    @field_validator("points")
    @classmethod
    def points_must_be_finite(
        cls,
        value: list[tuple[float, float]],
    ) -> list[tuple[float, float]]:
        if any(
            not np.isfinite(coordinate)
            for point in value
            for coordinate in point
        ):
            raise ValueError("stroke points must be finite")
        return value


class _NullAsyncContext:
    async def __aenter__(self):
        return None

    async def __aexit__(
        self,
        exc_type,
        exc,
        traceback,
    ) -> bool:
        return False


def png(image: np.ndarray) -> Response:
    value = np.asarray(image)

    if value.ndim not in (2, 3):
        raise RuntimeError(
            "PNG response image must be 2-D greyscale or 3-D colour"
        )

    if (
        value.ndim == 3
        and value.shape[2] not in (1, 3, 4)
    ):
        raise RuntimeError(
            "PNG colour image has unsupported shape: "
            f"{value.shape}"
        )

    if value.dtype != np.uint8:
        if not np.issubdtype(
            value.dtype,
            np.number,
        ):
            raise RuntimeError(
                "PNG response must contain numeric values"
            )

        if not np.isfinite(value).all():
            raise RuntimeError(
                "PNG response contains non-finite values"
            )

        value = np.clip(
            value,
            0,
            255,
        ).astype(np.uint8)

    value = np.ascontiguousarray(value)
    ok, encoded = cv2.imencode(
        ".png",
        value,
    )

    if not ok:
        raise RuntimeError(
            "PNG encoding failed"
        )

    return Response(
        content=encoded.tobytes(),
        media_type="image/png",
        headers={
            "Cache-Control": "no-store",
        },
    )


def overlay(
    gray: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    gray = require_image(
        gray,
        "overlay gray",
    )
    mask = require_image(
        mask,
        "overlay mask",
        gray.shape,
    )

    if gray.ndim != 2:
        raise RuntimeError(
            "Overlay source must be greyscale: "
            f"{gray.shape}"
        )

    if mask.ndim != 2:
        raise RuntimeError(
            "Overlay mask must be 2-D: "
            f"{mask.shape}"
        )

    base = cv2.cvtColor(
        np.clip(
            gray,
            0,
            255,
        ).astype(np.uint8),
        cv2.COLOR_GRAY2BGR,
    )

    active = mask > 0
    colour = base.copy()
    colour[active] = (
        60,
        60,
        255,
    )

    return cv2.addWeighted(
        base,
        0.62,
        colour,
        0.38,
        0,
    )


def _load_page(
    queue_store,
    sid: str,
) -> dict:
    try:
        return queue_store.get_page(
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


def _load_session(
    sid: str,
) -> dict:
    try:
        return store.load(
            sid
        )
    except (
        KeyError,
        FileNotFoundError,
    ) as exc:
        raise HTTPException(
            status_code=404,
            detail=(
                "Session data not found: "
                f"{sid}"
            ),
        ) from exc


def _require_editable(
    queue_store,
    sid: str,
) -> dict:
    page = _load_page(
        queue_store,
        sid,
    )

    if page["mask_review_status"] == "AUTHORISED":
        raise HTTPException(
            status_code=409,
            detail=(
                "The mask is authorised and locked. "
                "Use return-to-mask before amending it."
            ),
        )

    if page["mask_review_status"] not in {
        "READY",
        "IN_PROGRESS",
    }:
        raise HTTPException(
            status_code=409,
            detail=(
                "Mask is not available for review: "
                f"{page['mask_review_status']}"
            ),
        )

    return page


def _session_lock(
    sid: str,
):
    """Use a store-provided per-session lock when available.

    The fallback preserves compatibility with the current store module. If the
    store already exposes lock(sid), concurrent stroke/undo requests are
    serialised without requiring this router to know the lock implementation.
    """

    lock_factory = getattr(
        store,
        "lock",
        None,
    )

    if callable(lock_factory):
        return lock_factory(
            sid
        )

    return _NullAsyncContext()


async def _run_service(
    service_executor,
    function,
    /,
    *args,
    **kwargs,
):
    """Run short CPU/file/render work outside the request event loop.

    Supported executor contracts:
    - await service_executor.run(function, *args, **kwargs)
    - service_executor.submit(function, *args, **kwargs) returning a Future
    - concurrent.futures.Executor.submit(...)

    If no service executor is supplied, asyncio.to_thread is used. Heavy model
    work is never sent here; YOLO and correction remain QueueStore jobs claimed
    by HeavyWorker.
    """

    if service_executor is None:
        return await asyncio.to_thread(
            function,
            *args,
            **kwargs,
        )

    run = getattr(
        service_executor,
        "run",
        None,
    )

    if callable(run):
        result = run(
            function,
            *args,
            **kwargs,
        )

        if inspect.isawaitable(result):
            return await result

        return result

    submit = getattr(
        service_executor,
        "submit",
        None,
    )

    if callable(submit):
        future = submit(
            function,
            *args,
            **kwargs,
        )

        if inspect.isawaitable(future):
            return await future

        try:
            return await asyncio.wrap_future(
                future
            )
        except TypeError:
            result = future.result()
            return result

    raise RuntimeError(
        "Service executor must provide run() or submit()"
    )


def _render_image_response(
    sid: str,
) -> Response:
    session = _load_session(
        sid
    )
    return png(
        session["gray"]
    )


def _render_overlay_response(
    sid: str,
    rev: int,
) -> Response:
    session = _load_session(
        sid
    )
    return png(
        overlay(
            session["gray"],
            session["working"],
        )
    )


def _render_mask_response(
    sid: str,
) -> Response:
    session = _load_session(
        sid
    )
    mask = np.asarray(
        session["working"]
    )

    if mask.ndim != 2:
        raise HTTPException(
            status_code=500,
            detail=(
                "Working mask shape is "
                f"{mask.shape}"
            ),
        )

    return png(
        np.where(
            mask > 0,
            255,
            0,
        ).astype(np.uint8)
    )


def _delete_correction_outputs(
    sid: str,
) -> None:
    directory = store.folder(
        sid
    )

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


def create_mask_review_router(
    queue_store,
    service_executor=None,
):
    """Create review routes with HeavyWorker-compatible queue boundaries.

    HeavyWorker owns JobStage.YOLO and JobStage.CORRECTION. This router only:
    - renders/encodes review responses through ServiceExecutor;
    - persists human mask edits;
    - authorises masks and enqueues correction jobs;
    - reads durable queue status.
    """

    router = APIRouter()

    @router.get(
        "/api/session/{sid}/image"
    )
    async def image(
        sid: str,
    ):
        try:
            _load_page(
                queue_store,
                sid,
            )
            return await _run_service(
                service_executor,
                _render_image_response,
                sid,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Image generation failed",
                    "session_id": sid,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            ) from exc

    @router.get(
        "/api/session/{sid}/overlay"
    )
    async def session_overlay(
        sid: str,
        rev: int = 0,
    ):
        try:
            page = _load_page(
                queue_store,
                sid,
            )

            if page["mask_review_status"] not in {
                "READY",
                "IN_PROGRESS",
                "AUTHORISED",
            }:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Mask overlay is not ready: "
                        f"{page['mask_review_status']}"
                    ),
                )

            return await _run_service(
                service_executor,
                _render_overlay_response,
                sid,
                rev,
            )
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

    @router.post(
        "/api/session/{sid}/stroke"
    )
    async def stroke(
        sid: str,
        stroke_data: Stroke,
    ):
        _require_editable(
            queue_store,
            sid,
        )

        async with _session_lock(
            sid
        ):
            # Recheck after acquiring the optional session lock.
            _require_editable(
                queue_store,
                sid,
            )

            session = _load_session(
                sid
            )
            height, width = session["working"].shape
            sx = width / stroke_data.view_width
            sy = height / stroke_data.view_height

            points = [
                (
                    int(
                        np.clip(
                            round(x * sx),
                            0,
                            width - 1,
                        )
                    ),
                    int(
                        np.clip(
                            round(y * sy),
                            0,
                            height - 1,
                        )
                    ),
                )
                for x, y in stroke_data.points
            ]

            brush = int(
                np.clip(
                    round(
                        stroke_data.brush
                        * (sx + sy)
                        / 2
                    ),
                    1,
                    max(
                        height,
                        width,
                    ),
                )
            )

            stroke_mask = np.zeros(
                (
                    height,
                    width,
                ),
                np.uint8,
            )

            if len(points) == 1:
                cv2.circle(
                    stroke_mask,
                    points[0],
                    max(
                        1,
                        brush // 2,
                    ),
                    255,
                    -1,
                )
            else:
                for start, end in zip(
                    points,
                    points[1:],
                ):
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
            else:
                session["working"][stroke_mask > 0] = 0

            audit = store.audit(
                sid
            )
            current_revision = int(
                audit.get(
                    "revision",
                    0,
                )
            )
            revision = current_revision + 1
            operation_sequence = int(
                audit.get(
                    "operation_sequence",
                    0,
                )
            ) + 1

            # Linear undo history: a new edit after undo invalidates later
            # revision images rather than silently preserving a branch that
            # the audit format cannot represent.
            directory = store.folder(
                sid
            )
            for path in directory.glob(
                "mask_revision_*.png"
            ):
                try:
                    stored_revision = int(
                        path.stem.rsplit(
                            "_",
                            1,
                        )[1]
                    )
                except (
                    IndexError,
                    ValueError,
                ):
                    continue

                if stored_revision >= revision:
                    path.unlink()

            await _run_service(
                service_executor,
                write_png,
                directory
                / f"mask_revision_{revision:03d}.png",
                session["working"],
            )

            store.save(
                sid,
                session,
            )

            audit["revision"] = revision
            audit["operation_sequence"] = operation_sequence
            audit.setdefault(
                "events",
                [],
            ).append(
                {
                    "utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "revision": revision,
                    "operation_sequence": operation_sequence,
                    "operation": stroke_data.mode,
                    "points": len(points),
                }
            )
            store.put_audit(
                sid,
                audit,
            )
            queue_store.obsolete_correction_jobs(sid, keep_revision=None)
            queue_store.update_page(
                sid,
                mask_review_status="IN_PROGRESS",
            )

        return {
            "revision": revision,
            "overlay_url": (
                f"/api/session/{sid}/overlay"
                f"?rev={revision}"
            ),
        }

    @router.post(
        "/api/session/{sid}/undo"
    )
    async def undo(
        sid: str,
    ):
        _require_editable(
            queue_store,
            sid,
        )

        async with _session_lock(
            sid
        ):
            _require_editable(
                queue_store,
                sid,
            )
            audit = store.audit(
                sid
            )
            current_revision = int(
                audit.get(
                    "revision",
                    0,
                )
            )

            if current_revision <= 0:
                return {
                    "revision": 0,
                    "overlay_url": (
                        f"/api/session/{sid}/overlay"
                        "?rev=0"
                    ),
                }

            revision = current_revision - 1
            path = (
                store.folder(sid)
                / f"mask_revision_{revision:03d}.png"
            )
            mask = await _run_service(
                service_executor,
                cv2.imread,
                str(path),
                cv2.IMREAD_GRAYSCALE,
            )

            if mask is None:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Mask revision "
                        f"{revision} is unavailable"
                    ),
                )

            session = _load_session(
                sid
            )

            if mask.shape != session["gray"].shape:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Stored mask revision has wrong shape"
                    ),
                )

            session["working"] = mask
            store.save(
                sid,
                session,
            )

            operation_sequence = int(
                audit.get(
                    "operation_sequence",
                    0,
                )
            ) + 1
            audit["revision"] = revision
            audit["operation_sequence"] = operation_sequence
            audit.setdefault(
                "events",
                [],
            ).append(
                {
                    "utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "revision": revision,
                    "operation_sequence": operation_sequence,
                    "operation": "undo",
                    "from_revision": current_revision,
                }
            )
            store.put_audit(
                sid,
                audit,
            )
            queue_store.obsolete_correction_jobs(sid, keep_revision=None)
            queue_store.update_page(
                sid,
                mask_review_status="IN_PROGRESS",
            )

        return {
            "revision": revision,
            "overlay_url": (
                f"/api/session/{sid}/overlay"
                f"?rev={revision}"
            ),
        }

    @router.get(
        "/api/session/{sid}/status"
    )
    def session_status(
        sid: str,
    ):
        page = _load_page(
            queue_store,
            sid,
        )
        correction_status = page["correction_status"]
        correction_complete = (
            correction_status == "SUCCEEDED"
        )

        return {
            "session_id": sid,
            "batch_id": page["batch_id"],
            "page_index": page["page_index"],
            "yolo_status": page["yolo_status"],
            "mask_review_status": (
                page["mask_review_status"]
            ),
            "authoritative_revision": (
                page["authoritative_revision"]
            ),
            "correction_status": correction_status,
            "correction_review_status": (
                page["correction_review_status"]
            ),
            "last_error_stage": page["last_error_stage"],
            "last_error_type": page["last_error_type"],
            "last_error_message": (
                page["last_error_message"]
            ),
            "original_url": (
                f"/api/session/{sid}/image"
            ),
            "corrected_url": (
                f"/api/session/{sid}/result"
                if correction_complete
                else None
            ),
        }

    @router.get(
        "/api/session/{sid}/mask"
    )
    async def session_mask(
        sid: str,
    ):
        try:
            _load_page(
                queue_store,
                sid,
            )
            return await _run_service(
                service_executor,
                _render_mask_response,
                sid,
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Mask generation failed",
                    "session_id": sid,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            ) from exc

    @router.post(
        "/api/session/{sid}/authorise-mask"
    )
    async def authorise_mask(
        sid: str,
    ):
        page = _require_editable(
            queue_store,
            sid,
        )

        async with _session_lock(
            sid
        ):
            page = _require_editable(
                queue_store,
                sid,
            )
            session = _load_session(
                sid
            )
            observed = require_image(
                session["gray"],
                "observed session page",
            )
            reviewed = require_image(
                session["working"],
                "reviewed authoritative seed",
                observed.shape,
            )
            audit = store.audit(
                sid
            )
            revision = int(
                audit.get(
                    "revision",
                    0,
                )
            )
            directory = store.folder(
                sid
            )

            await _run_service(
                service_executor,
                write_png,
                directory
                / "reviewed_authoritative_seed_mask.png",
                reviewed,
            )

            operation_sequence = int(
                audit.get(
                    "operation_sequence",
                    0,
                )
            ) + 1
            audit["operation_sequence"] = operation_sequence
            audit.setdefault(
                "events",
                [],
            ).append(
                {
                    "utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "revision": revision,
                    "operation_sequence": operation_sequence,
                    "operation": "authorise_mask",
                }
            )
            audit["authoritative_revision"] = revision
            store.put_audit(
                sid,
                audit,
            )

            queue_store.obsolete_correction_jobs(sid, keep_revision=revision)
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

            try:
                queue_store.enqueue(
                    batch_id=page["batch_id"],
                    page_id=sid,
                    stage=JobStage.CORRECTION,
                    priority=(
                        30
                        + int(
                            page["page_index"]
                        )
                    ),
                )
            except Exception as exc:
                # Avoid leaving a locked page claiming queued correction when
                # HeavyWorker has no job to claim.
                queue_store.update_page(
                    sid,
                    mask_review_status="IN_PROGRESS",
                    authoritative_revision=None,
                    correction_status="FAILED",
                    correction_review_status="NOT_READY",
                    last_error_stage="QUEUE_SETUP",
                    last_error_type=type(exc).__name__,
                    last_error_message=str(exc),
                )
                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Mask authorisation was rolled back because "
                        "the correction job could not be queued: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                ) from exc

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

    @router.post(
        "/api/session/{sid}/authorise"
    )
    async def authorise_compatibility(
        sid: str,
    ):
        return await authorise_mask(
            sid
        )

    @router.post(
        "/api/session/{sid}/return-to-mask"
    )
    async def return_to_mask(
        sid: str,
    ):
        page = _load_page(
            queue_store,
            sid,
        )

        if page["mask_review_status"] != "AUTHORISED":
            raise HTTPException(
                status_code=409,
                detail=(
                    "Mask is not currently authorised"
                ),
            )

        # HeavyWorker owns queued/running correction work. Without a known
        # atomic QueueStore cancellation API, reopening while PENDING or
        # RUNNING would permit a stale job to process an unlocked mask.
        if page["correction_status"] in {
            "PENDING",
            "RUNNING",
        }:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Correction is queued or running and cannot be "
                    "invalidated safely. Wait for it to finish before "
                    "returning to mask review."
                ),
            )

        async with _session_lock(
            sid
        ):
            page = _load_page(
                queue_store,
                sid,
            )

            if page["mask_review_status"] != "AUTHORISED":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Mask is no longer authorised"
                    ),
                )

            if page["correction_status"] in {
                "PENDING",
                "RUNNING",
            }:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Correction became active and cannot be "
                        "invalidated safely."
                    ),
                )

            await _run_service(
                service_executor,
                _delete_correction_outputs,
                sid,
            )

            audit = store.audit(
                sid
            )
            operation_sequence = int(
                audit.get(
                    "operation_sequence",
                    0,
                )
            ) + 1
            audit["operation_sequence"] = operation_sequence
            audit.setdefault(
                "events",
                [],
            ).append(
                {
                    "utc": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "revision": int(
                        audit.get(
                            "revision",
                            0,
                        )
                    ),
                    "operation_sequence": operation_sequence,
                    "operation": "return_to_mask",
                    "invalidated_correction_status": (
                        page["correction_status"]
                    ),
                }
            )
            audit["authoritative_revision"] = None
            store.put_audit(
                sid,
                audit,
            )

            # FAILED is used rather than PENDING because no correction job is
            # queued after reopening. The next authorisation clears the error
            # fields and returns the page to PENDING before HeavyWorker claims
            # a newly enqueued correction job.
            queue_store.obsolete_correction_jobs(sid, keep_revision=None)
            queue_store.update_page(
                sid,
                mask_review_status="IN_PROGRESS",
                authoritative_revision=None,
                correction_status="FAILED",
                correction_review_status="NOT_READY",
                last_error_stage="INVALIDATED",
                last_error_type="ReturnedToMask",
                last_error_message=(
                    "Previous correction was invalidated by return-to-mask."
                ),
            )

        return {
            "ok": True,
            "session_id": sid,
            "mask_review_status": "IN_PROGRESS",
            "correction_status": "FAILED",
            "overlay_url": (
                f"/api/session/{sid}/overlay?rev="
                f"{int(audit.get('revision', 0))}"
            ),
        }

    return router
