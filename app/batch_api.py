from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import (
    APIRouter,
    File,
    HTTPException,
    UploadFile,
)

from . import store
from .queue_models import JobStage
from .upload_expand import iter_upload_pages
from .queue_store import QueueConflict


def create_batch_router(
    queue_store,
    run_first_yolo,
):
    router = APIRouter()

    async def _create_uploaded_batch(
        file: UploadFile,
    ) -> dict[str, Any]:
        filename = file.filename or "upload"
        content_type = file.content_type or ""

        batch_id: str | None = None
        stage = "INGESTION"

        try:
            raw = await file.read()

            if not raw:
                raise HTTPException(
                    status_code=400,
                    detail="Upload is empty.",
                )

            name_lower = filename.lower()
            content_type_lower = content_type.lower()

            if (
                name_lower.endswith(".zip")
                or content_type_lower
                in {
                    "application/zip",
                    "application/x-zip-compressed",
                }
            ):
                source_type = "zip"

            elif (
                name_lower.endswith(".pdf")
                or content_type_lower
                == "application/pdf"
            ):
                source_type = "pdf"

            else:
                source_type = "image"

            batch_id = queue_store.create_batch(
                source_filename=filename,
                source_type=source_type,
            )

            page_ids: list[str] = []

            #
            # INGESTION
            #
            # Persist every source page before model processing starts.
            # This provides a fail-closed boundary between input validation
            # and the model/review workflow.
            #
            for item in iter_upload_pages(
                raw=raw,
                filename=filename,
                content_type=content_type,
            ):
                zero_conf = np.zeros(
                    item.gray.shape,
                    dtype=np.float32,
                )

                zero_mask = np.zeros(
                    item.gray.shape,
                    dtype=np.uint8,
                )

                sid = store.create(
                    item.gray,
                    zero_conf,
                    zero_mask,
                    filename,
                )

                queue_store.add_page(
                    batch_id=batch_id,
                    page_id=sid,
                    page_index=item.page_index,
                    source_member=item.source_member,
                    source_page_number=(
                        item.source_page_number
                    ),
                )

                page_ids.append(sid)

            if not page_ids:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Upload did not contain any "
                        "processable pages."
                    ),
                )

            queue_store.update_batch(
                batch_id,
                status="INGESTED",
            )

            #
            # FIRST MASK
            #
            # Page 1 YOLO remains synchronous so the upload response can
            # immediately place the reviewer at the first mask.
            #
            stage = "YOLO"
            first_page_id = page_ids[0]

            queue_store.update_page(
                first_page_id,
                yolo_status="RUNNING",
                mask_review_status="NOT_READY",
            )

            try:
                run_first_yolo(
                    first_page_id
                )

            except Exception as exc:
                queue_store.update_page(
                    first_page_id,
                    yolo_status="FAILED",
                    mask_review_status="NOT_READY",
                    last_error_stage="YOLO",
                    last_error_type=(
                        type(exc).__name__
                    ),
                    last_error_message=str(exc),
                )

                raise HTTPException(
                    status_code=500,
                    detail=(
                        "Initial YOLO processing failed "
                        "for the first page: "
                        f"{type(exc).__name__}: {exc}"
                    ),
                ) from exc

            queue_store.update_page(
                first_page_id,
                yolo_status="SUCCEEDED",
                mask_review_status="READY",
                last_error_stage=None,
                last_error_type=None,
                last_error_message=None,
            )

            #
            # MASK-FIRST BACKGROUND QUEUE
            #
            # Lower numerical priority executes first. Later YOLO pages
            # therefore sit in the 10+ band. Correction jobs should use the
            # 30+ band in mask_review_api.py.
            #
            # This does not prevent correction from using otherwise idle
            # workers after the YOLO backlog has been exhausted. It prevents
            # correction work from delaying availability of the next mask.
            #
            stage = "QUEUE_SETUP"

            for offset, sid in enumerate(
                page_ids[1:],
                start=1,
            ):
                queue_store.enqueue(
                    batch_id=batch_id,
                    page_id=sid,
                    stage=JobStage.YOLO,
                    priority=10 + offset,
                )

            queue_store.update_batch(
                batch_id,
                status="PROCESSING",
            )

            return {
                "batch_id": batch_id,
                "source_filename": filename,
                "source_type": source_type,
                "page_count": len(page_ids),
                "first_page_id": first_page_id,
                "session_id": first_page_id,
                "page_index": 0,
                "image_url": (
                    f"/api/session/"
                    f"{first_page_id}/image"
                ),
                "overlay_url": (
                    f"/api/session/"
                    f"{first_page_id}/overlay"
                    "?rev=0"
                ),
                "status_url": (
                    f"/api/batch/{batch_id}"
                ),
                "next_mask_url": (
                    f"/api/batch/{batch_id}"
                    "/next-mask"
                ),
                "next_correction_url": (
                    f"/api/batch/{batch_id}"
                    "/next-correction"
                ),
            }

        except HTTPException as exc:
            if batch_id is not None:
                try:
                    queue_store.update_batch(
                        batch_id,
                        status="FAILED",
                        last_error_stage=stage,
                        last_error_type=(
                            type(exc).__name__
                        ),
                        last_error_message=(
                            str(exc.detail)
                        ),
                    )
                except Exception:
                    pass

            raise

        except Exception as exc:
            if batch_id is not None:
                try:
                    queue_store.fail_batch(
                        batch_id,
                        stage=stage,
                        exc=exc,
                    )
                except Exception:
                    pass

            status_code = (
                400
                if stage == "INGESTION"
                else 500
            )

            raise HTTPException(
                status_code=status_code,
                detail=(
                    f"{stage} failed: "
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
            ) from exc

        finally:
            await file.close()

    @router.post(
        "/api/batch"
    )
    async def create_batch(
        file: UploadFile = File(...),
    ):
        return await _create_uploaded_batch(
            file
        )

    @router.post(
        "/api/session"
    )
    async def create_session_compatibility(
        file: UploadFile = File(...),
    ):
        # Compatibility endpoint used by the current web UI. A session is the
        # current page within a durable batch, including multi-page PDFs/ZIPs.
        return await _create_uploaded_batch(
            file
        )

    @router.get(
        "/api/batches"
    )
    def list_batches(
        active_only: bool = True,
    ):
        batches = (
            queue_store.list_batches(
                active_only=active_only,
            )
        )

        return {
            "active_only": active_only,
            "count": len(batches),
            "batches": batches,
        }

    @router.get(
        "/api/batch/{batch_id}"
    )
    def batch_status(
        batch_id: str,
    ):
        try:
            batch = queue_store.get_batch(
                batch_id
            )

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Unknown batch: "
                    f"{batch_id}"
                ),
            ) from exc

        pages = batch.get("pages")

        if not isinstance(
            pages,
            list,
        ):
            raise HTTPException(
                status_code=500,
                detail=(
                    "Batch status is missing its "
                    "page roster."
                ),
            )

        # Ensure deterministic source order for the mask-first frontend even
        # if QueueStore's internal query ordering changes later.
        pages.sort(
            key=lambda page: int(
                page["page_index"]
            )
        )

        batch["pages"] = pages
        batch["page_count"] = len(
            pages
        )

        batch["all_masks_authorised"] = (
            bool(pages)
            and all(
                page[
                    "mask_review_status"
                ]
                == "AUTHORISED"
                for page in pages
            )
        )

        batch[
            "all_corrections_reviewed"
        ] = (
            bool(pages)
            and all(
                page[
                    "correction_review_status"
                ]
                in {
                    "APPROVED",
                    "REJECTED",
                }
                for page in pages
            )
        )

        return batch
    
    @router.delete(
        "/api/batch/{batch_id}"
    )
    def delete_batch(
        batch_id: str,
    ):
        try:
            deleted = (
                queue_store.delete_batch(
                    batch_id,
                    allow_completed=False,
                )
            )

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Unknown batch: "
                    f"{batch_id}"
                ),
            ) from exc

        except QueueConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

        deleted_sessions = []
        missing_sessions = []
        cleanup_failures = []

        for page_id in deleted["page_ids"]:
            try:
                removed = store.delete(
                    page_id
                )

                if removed:
                    deleted_sessions.append(
                        page_id
                    )

                else:
                    missing_sessions.append(
                        page_id
                    )

            except Exception as exc:
                cleanup_failures.append(
                    {
                        "page_idd": page_id,
                        "error_type":
                            type(exc).__name__,
                        "error_message":
                            str(exc),
                    }
                )

        batch = deleted["batch"]

        return {
            "deleted": True,
            "batch_id": batch_id,
            "source_filename":
                batch["source_filename"],
           "deleted_pages":
                len(deleted["page_ids"]),
            "deleted_sessions":
                len(deleted_sessions),
            "missing_sessions":
                len(missing_sessions),
            "cleanup_failures":
                cleanup_failures,
            "cleanup_complete":
                not cleanup_failures,
        }

    @router.delete(
        "/api/batch/{batch_id}"
    )
    def delete_batch(
        batch_id: str,
    ):
        try:
            deleted = (
                queue_store.delete_batch(
                    batch_id,
                    allow_completed=False,
                )
            )

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Unknown batch: "
                    f"{batch_id}"
                ),
            ) from exc

        except QueueConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

        deleted_sessions = []
        missing_sessions = []
        cleanup_failures = []

        for page_id in deleted["page_ids"]:
            try:
                removed = store.delete(
                    page_id
                )

                if removed:
                    deleted_sessions.append(
                        page_id
                    )

                else:
                    missing_sessions.append(
                        page_id
                    )

            except Exception as exc:
                cleanup_failures.append(
                    {
                        "page_idd": page_id,
                        "error_type":
                            type(exc).__name__,
                        "error_message":
                            str(exc),
                    }
                )

        batch = deleted["batch"]

        return {
            "deleted": True,
            "batch_id": batch_id,
            "source_filename":
                batch["source_filename"],
           "deleted_pages":
                len(deleted["page_ids"]),
            "deleted_sessions":
                len(deleted_sessions),
            "missing_sessions":
                len(missing_sessions),
            "cleanup_failures":
                cleanup_failures,
            "cleanup_complete":
                not cleanup_failures,
        }

    @router.get(
        "/api/batch/{batch_id}/next-mask"
    )
    def next_mask(
        batch_id: str,
        after_index: int = -1,
    ):
        try:
            queue_store.get_batch(
                batch_id
            )

            page = queue_store.next_ready(
                batch_id=batch_id,
                queue_name="mask",
                after_index=after_index,
            )

            return {
                "page": page,
            }

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Unknown batch: "
                    f"{batch_id}"
                ),
            ) from exc

    @router.get(
        "/api/batch/{batch_id}/next-correction"
    )
    def next_correction(
        batch_id: str,
        after_index: int = -1,
    ):
        try:
            queue_store.get_batch(
                batch_id
            )

            page = queue_store.next_ready(
                batch_id=batch_id,
                queue_name="correction",
                after_index=after_index,
            )

            return {
                "page": page,
            }

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Unknown batch: "
                    f"{batch_id}"
                ),
            ) from exc

    return router
