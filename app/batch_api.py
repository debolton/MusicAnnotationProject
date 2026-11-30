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
from .queue_store import QueueConflict
from .upload_expand import iter_upload_pages


def create_batch_router(
    queue_store,
):
    """Create the durable batch-management router.

    Upload ingestion persists all source pages and queues every YOLO stage for
    HeavyWorker. No model inference runs in the HTTP request path.

    SQLite listing/status operations remain direct request operations. They are
    intentionally not routed through ServiceExecutor because they are short
    database reads rather than rendering or encoding work.
    """

    router = APIRouter()

    async def _create_uploaded_batch(
        file: UploadFile,
    ) -> dict[str, Any]:
        filename = file.filename or "upload"
        content_type = file.content_type or ""

        batch_id: str | None = None
        page_ids: list[str] = []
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

            # Persist every source page before model processing starts. This
            # creates a fail-closed boundary between upload validation and the
            # queued model/review workflow.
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

                try:
                    queue_store.add_page(
                        batch_id=batch_id,
                        page_id=sid,
                        page_index=item.page_index,
                        source_member=item.source_member,
                        source_page_number=(
                            item.source_page_number
                        ),
                    )
                except Exception:
                    # The runtime session does not yet belong to the durable
                    # queue if add_page fails, so remove it immediately.
                    try:
                        store.delete(sid)
                    except Exception:
                        pass
                    raise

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

            # Every mask, including page 1, is prepared by HeavyWorker. Page 1
            # receives the highest priority so it becomes reviewable first.
            stage = "QUEUE_SETUP"
            first_page_id = page_ids[0]

            for offset, sid in enumerate(
                page_ids
            ):
                queue_store.enqueue(
                    batch_id=batch_id,
                    page_id=sid,
                    stage=JobStage.YOLO,
                    priority=offset,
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
                "first_page_status": "PENDING",
                "image_url": (
                    f"/api/session/"
                    f"{first_page_id}/image"
                ),
                # The source image is available immediately, but the overlay
                # must not be requested until YOLO marks the page READY.
                "overlay_url": None,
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
                "message": (
                    "Upload accepted. The first draft mask "
                    "is being prepared."
                ),
            }

        except HTTPException as exc:
            await _record_upload_failure(
                queue_store=queue_store,
                batch_id=batch_id,
                page_ids=page_ids,
                stage=stage,
                error_type=type(exc).__name__,
                error_message=str(exc.detail),
            )
            raise

        except Exception as exc:
            await _record_upload_failure(
                queue_store=queue_store,
                batch_id=batch_id,
                page_ids=page_ids,
                stage=stage,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

            status_code = (
                400
                if stage == "INGESTION"
                else 500
            )

            raise HTTPException(
                status_code=status_code,
                detail={
                    "message": (
                        f"{stage} failed: "
                        f"{type(exc).__name__}: "
                        f"{exc}"
                    ),
                    "batch_id": batch_id,
                },
            ) from exc

        finally:
            await file.close()

    async def _record_upload_failure(
        *,
        queue_store,
        batch_id: str | None,
        page_ids: list[str],
        stage: str,
        error_type: str,
        error_message: str,
    ) -> None:
        """Record upload failure and remove orphaned runtime sessions.

        Queue/database evidence is retained as FAILED for diagnosis. Runtime
        sessions that were successfully attached to the failed batch are also
        retained so the batch can be inspected or explicitly deleted through
        the normal batch deletion endpoint.

        Only sessions that never reached add_page are removed at their point of
        failure in _create_uploaded_batch().
        """

        if batch_id is None:
            return

        try:
            queue_store.update_batch(
                batch_id,
                status="FAILED",
                last_error_stage=stage,
                last_error_type=error_type,
                last_error_message=error_message,
            )
        except Exception:
            # Do not hide the original upload exception behind failure-recording
            # trouble. The batch may be partially present and can be diagnosed
            # from the queue database and runtime directory.
            return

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
        batches = queue_store.list_batches(
            active_only=active_only,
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

        # Preserve deterministic source order for the mask-first frontend even
        # if QueueStore query ordering changes later.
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
                page["mask_review_status"]
                == "AUTHORISED"
                for page in pages
            )
        )

        batch["all_corrections_reviewed"] = (
            bool(pages)
            and all(
                page["correction_review_status"]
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
            deletion = (
                queue_store.request_batch_deletion(
                    batch_id,
                    allow_completed=False,
                )
            )

        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown batch: {batch_id}",
            ) from exc

        except QueueConflict as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc),
            ) from exc

        cleanup = {
            "deleted": [],
            "missing": [],
            "failures": [],
            "complete": True,
        }

        if not deletion["deletion_pending"]:
            cleanup = store.delete_many(
                deletion.get("page_ids") or []
            )

        batch = deletion["batch"]

        return {
            "deleted": (
                not deletion["deletion_pending"]
            ),
            "deletion_pending": (
                deletion["deletion_pending"]
            ),
            "batch_id": batch_id,
            "source_filename": (
                batch["source_filename"]
            ),
            "cancelled_pending_jobs": (
                deletion["cancelled_pending_jobs"]
            ),
            "running_jobs_finishing": (
                deletion["running_jobs"]
            ),
            "page_count": len(
                deletion["pages"]
            ),
            "deleted_sessions": len(
                cleanup["deleted"]
            ),
            "missing_sessions": len(
                cleanup["missing"]
            ),
            "cleanup_failures": (
                cleanup["failures"]
            ),
            "cleanup_complete": (
                cleanup["complete"]
            ),
            "message": (
                "Outstanding work was cancelled. The currently running job "
                "will be discarded and the batch removed when it returns."
                if deletion["deletion_pending"]
                else (
                    "Outstanding work was cancelled and the batch was "
                    "deleted."
                )
            ),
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
