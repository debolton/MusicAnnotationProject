from __future__ import annotations

import io
import mimetypes
from typing import Annotated

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Response
from PIL import Image, UnidentifiedImageError

from .models import AtomicReviewBatch, ReleaseRequest, TrainingRequest
from .storage import (
    AtomicBatchConflict,
    AtomicBatchValidation,
    HFTrainingStore,
)
from .training import launch, status as training_status_value


router = APIRouter(
    prefix="/api/training-library",
    tags=["training-library"],
)

MAX_PATH_LENGTH = 1_000
ALLOWED_STATUS_FILTERS = {
    "all",
    "approved",
    "needs_review",
    "quarantined",
    "protected",
}


def store() -> HFTrainingStore:
    try:
        return HFTrainingStore()
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=503,
            detail="Training-library storage is unavailable.",
        ) from error


def _safe_repo_path(path: str) -> str:
    clean = str(path).strip().lstrip("/")
    if not clean:
        raise HTTPException(status_code=422, detail="A repository path is required.")
    if len(clean) > MAX_PATH_LENGTH:
        raise HTTPException(status_code=422, detail="Repository path is too long.")
    parts = clean.split("/")
    if ".." in parts or any(part in {"", "."} for part in parts):
        raise HTTPException(status_code=422, detail="Invalid repository path.")
    return clean


def _content_type(path: str, payload: bytes) -> str:
    guessed, _ = mimetypes.guess_type(path)
    if guessed:
        return guessed

    try:
        with Image.open(io.BytesIO(payload)) as image:
            image_format = (image.format or "").upper()
        return Image.MIME.get(image_format, "application/octet-stream")
    except Exception:
        return "application/octet-stream"


def _red_overlay(image_bytes: bytes, mask_bytes: bytes, alpha: float = 0.48) -> bytes:
    if not 0.0 <= alpha <= 0.90:
        raise ValueError("alpha must be between 0.0 and 0.90")

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
        with Image.open(io.BytesIO(mask_bytes)) as source_mask:
            mask = source_mask.convert("L")
    except UnidentifiedImageError as error:
        raise ValueError("The image or mask is not a readable image file.") from error

    if image.size != mask.size:
        mask = mask.resize(image.size, Image.Resampling.NEAREST)

    image_array = np.asarray(image, dtype=np.float32).copy()
    active_mask = np.asarray(mask) > 0

    red = np.zeros_like(image_array)
    red[..., 0] = 255.0
    image_array[active_mask] = (
        image_array[active_mask] * (1.0 - alpha)
        + red[active_mask] * alpha
    )

    output = Image.fromarray(
        np.clip(image_array, 0, 255).astype(np.uint8),
        mode="RGB",
    )
    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    return buffer.getvalue()


def _find_item_by_id(storage: HFTrainingStore, item_id: str) -> dict:
    records = storage.records().get("items", {})
    record = records.get(item_id)

    # records.json should contain image_path for durable direct lookup. This
    # fallback keeps older records usable, but remains bounded at 1,000 images.
    if isinstance(record, dict) and record.get("image_path"):
        role = record.get("role", "train")
        protected = role in {"regression", "independent"}
        return {
            "id": item_id,
            "image_path": record["image_path"],
            "mask_path": record.get("mask_path"),
            "status": record.get(
                "status",
                "protected" if protected else "needs_review",
            ),
            "role": role,
            "protected": protected,
        }

    for image_path in storage._limited_image_paths(1_000):
        from .storage import item_id as make_item_id

        if make_item_id(image_path) != item_id:
            continue

        item_record = records.get(item_id, {})
        role = item_record.get("role", "train")
        protected = role in {"regression", "independent"}
        return {
            "id": item_id,
            "image_path": image_path,
            "mask_path": item_record.get("mask_path"),
            "status": item_record.get(
                "status",
                "protected" if protected else "needs_review",
            ),
            "role": role,
            "protected": protected,
        }

    raise HTTPException(status_code=404, detail="Training item not found.")


@router.get("/items")
def items(
    limit: Annotated[int, Query()] = 50,
    status: Annotated[str, Query(max_length=40)] = "all",
    q: Annotated[str, Query(max_length=300)] = "",
) -> dict:
    if status not in ALLOWED_STATUS_FILTERS:
        raise HTTPException(status_code=422, detail="Invalid status filter.")

    try:
        return store().index(
            limit=limit,
            status_filter=status,
            query=q,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/file")
def repository_file(
    path: Annotated[str, Query(min_length=1, max_length=MAX_PATH_LENGTH)],
) -> Response:
    safe_path = _safe_repo_path(path)
    try:
        payload = store().file_bytes(safe_path)
    except Exception as error:
        raise HTTPException(status_code=404, detail="Repository file not found.") from error

    return Response(
        content=payload,
        media_type=_content_type(safe_path, payload),
        headers={
            "Cache-Control": "private, max-age=60",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get("/items/{item_id}/annotated-preview")
def annotated_preview(
    item_id: str,
    alpha: Annotated[float, Query(ge=0.0, le=0.90)] = 0.48,
) -> Response:
    storage = store()
    item = _find_item_by_id(storage, item_id)
    mask_path = item.get("mask_path")

    if not mask_path:
        raise HTTPException(
            status_code=404,
            detail="No authoritative mask is recorded for this item.",
        )

    try:
        output = _red_overlay(
            storage.file_bytes(_safe_repo_path(item["image_path"])),
            storage.file_bytes(_safe_repo_path(mask_path)),
            alpha,
        )
    except HTTPException:
        raise
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=409,
            detail="Unable to create the annotated preview.",
        ) from error

    return Response(
        content=output,
        media_type="image/png",
        headers={
            "Cache-Control": "private, max-age=300",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/save")
def save_atomic_batch(body: AtomicReviewBatch) -> dict:
    try:
        result = store().save_review_batch_atomic(
            approve_ids=body.approve_ids,
            quarantine_ids=body.quarantine_ids,
            corrected_masks=[entry.model_dump() for entry in body.corrected_masks],
            expected_revision=body.expected_revision,
            note=body.note,
            request_id=body.request_id,
        )
    except AtomicBatchConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except AtomicBatchValidation as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=(
                "Hugging Face commit failed. The server did not report a "
                "successful atomic batch commit."
            ),
        ) from error

    if result.get("one_commit") is not True or not result.get("commit_oid"):
        raise HTTPException(
            status_code=502,
            detail="Storage did not confirm one-commit save semantics.",
        )
    return result


@router.post("/duplicates/scan")
def duplicates(
    limit: Annotated[int, Query()] = 250,
) -> dict:
    try:
        return store().duplicate_scan(limit=limit)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail="Duplicate scanning failed.",
        ) from error


@router.post("/releases")
def release(body: ReleaseRequest) -> None:
    del body
    raise HTTPException(
        status_code=501,
        detail=(
            "Wire this endpoint to the existing immutable dataset builder. "
            "Do not build a release from only the currently visible items and "
            "do not mutate a prior release."
        ),
    )


@router.post("/training-runs")
def train(body: TrainingRequest) -> dict:
    try:
        return launch(
            body.release_id,
            body.epochs,
            body.imgsz,
            body.batch,
            body.device,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail="The challenger training process could not be launched.",
        ) from error


@router.get("/training-runs/{run_id}")
def get_training_status(run_id: str) -> dict:
    try:
        return training_status_value(run_id)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Training run not found.") from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Training run status could not be read.",
        ) from error
