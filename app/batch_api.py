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


def create_batch_router(
    queue_store,
    run_first_yolo,
):
    router = APIRouter()

    async def _create_uploaded_batch(
        file: UploadFile,
        *,
        require_single_page: bool = False,
    ) -> dict[str, Any]:
        """Create a durable batch and return its first review-ready session.

        Both /api/batch and the legacy /api/session endpoint use this
        implementation. This avoids maintaining two separate upload and
        session-creation pipelines.

        The helper owns reading and closing the UploadFile.
        """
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
                or content_type_lower == "application/pdf"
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
            # INGESTION STAGE
            #
            # iter_upload_pages() yields pages progressively. Each page is
            # persisted immediately. YOLO starts only after ingestion has
            # completed successfully:
            #
            #     upload -> ingestion -> YOLO -> review
            #
            for item in iter_upload_pages(
                raw=raw,
                filename=filename,
                content_type=content_type,
            ):
                if require_single_page and page_ids:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            "/api/session accepts a single-page upload only. "
                            "Use /api/batch for multi-page PDFs or ZIP files."
                        ),
                    )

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
                        "Upload did not contain any processable pages."
                    ),
                )

            queue_store.update_batch(
                batch_id,
                status="INGESTED",
            )

            stage = "YOLO"
            first_page_id = page_ids[0]

            #
            # FIRST-PAGE YOLO
            #
            # The first page is processed synchronously so the response
            # contains a session immediately ready for mask review.
            #
            queue_store.update_page(
                first_page_id,
                yolo_status="RUNNING",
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
                        "Initial YOLO processing failed for the first page: "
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
            # BACKGROUND YOLO QUEUE
            #
            # Pages 2..N become durable background jobs. Lower numerical
            # priority executes first, so page 2 precedes page 3, etc.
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
                    priority=30 + offset,
                )

            queue_store.update_batch(
                batch_id,
                status="PROCESSING",
            )

            return {
                "batch_id": batch_id,
                "page_count": len(page_ids),
                "first_page_id": first_page_id,
                "session_id": first_page_id,
                "image_url": (
                    f"/api/session/{first_page_id}/image"
                ),
                "overlay_url": (
                    f"/api/session/{first_page_id}/overlay?rev=0"
                ),
                "status_url": (
                    f"/api/batch/{batch_id}"
                ),
                "next_mask_url": (
                    f"/api/batch/{batch_id}/next-mask"
                ),
                "next_correction_url": (
                    f"/api/batch/{batch_id}/next-correction"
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
                    f"{type(exc).__name__}: {exc}"
                ),
            ) from exc

        finally:
            await file.close()

    @router.post("/api/batch")
    async def create_batch(
        file: UploadFile = File(...),
    ):
        return await _create_uploaded_batch(
            file,
            require_single_page=False,
        )

    @router.post("/api/session")
    async def create_session_compatibility(
        file: UploadFile = File(...),
    ):
        """Compatibility endpoint for the existing UI.

        It now accepts both single-page and multi-page inputs. The response
        retains the legacy first-session fields and adds durable batch
        navigation metadata.
        """
        return await _create_uploaded_batch(
            file,
            require_single_page=False,
        )


    @router.get(
        "/api/list_batches"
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
            return queue_store.get_batch(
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

    @router.get(
        "/api/batch/{batch_id}/next-mask"
    )
    def next_mask(
        batch_id: str,
        after_index: int = -1,
    ):
        try:
            # Validate batch existence first. next_ready() returning None
            # means no page is currently ready, not an unknown batch.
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
