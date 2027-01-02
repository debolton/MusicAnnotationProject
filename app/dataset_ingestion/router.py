import logging
from io import BytesIO

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .core import Ingester
from .storage import get_bytes


router = APIRouter(prefix="/api/dataset-ingestion", tags=["dataset-ingestion"])
SOURCE_PREFIX = "detector_training/objects"
logger = logging.getLogger(__name__)


class ObjectSelection(BaseModel):
    sample_ids: list[str] = Field(default_factory=list)


class LockedObjectSelection(ObjectSelection):
    lock_id: str


def service() -> Ingester:
    try:
        return Ingester()
    except Exception as error:
        logger.exception("Dataset-ingestion service initialization failed")
        raise HTTPException(status_code=503, detail="Dataset-ingestion service is unavailable.") from error


@router.get("/scan")
def scan():
    try:
        return service().scan()
    except Exception as error:
        logger.exception("Dataset-ingestion scan failed")
        raise HTTPException(status_code=409, detail="Unable to scan dataset objects.") from error


@router.get("/objects/{sample_id}/thumbnail")
def thumbnail(sample_id: str):
    try:
        normalised = sample_id.strip().lower()
        if len(normalised) != 64 or any(
            character not in "0123456789abcdef" for character in normalised
        ):
            raise ValueError("Invalid sample ID.")
        ingester = service()
        paired = next((row for row in ingester.paired_rows({}) if row["sample_id"] == normalised), None)
        raw = (ingester.verify_paired(paired)[0]["annotated.png"] if paired
               else get_bytes(f"{SOURCE_PREFIX}/{normalised}/annotated.png"))
        page = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if page is None:
            raise ValueError("Unreadable annotated page.")
        target_width = 280
        scale = min(1.0, target_width / page.shape[1])
        preview = cv2.resize(
            page,
            (
                max(1, round(page.shape[1] * scale)),
                max(1, round(page.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        ok, encoded = cv2.imencode(
            ".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 84]
        )
        if not ok:
            raise ValueError("Thumbnail encoding failed.")
        return StreamingResponse(
            BytesIO(encoded.tobytes()),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=31536000, immutable"},
        )
    except Exception as error:
        logger.exception("Dataset-ingestion thumbnail request failed")
        raise HTTPException(status_code=404, detail="Thumbnail is unavailable.") from error


@router.delete("/objects/{sample_id}/duplicate")
def delete_duplicate(sample_id: str):
    try:
        return service().delete_duplicate(sample_id)
    except ValueError as error:
        logger.exception("Dataset duplicate selection was rejected")
        raise HTTPException(status_code=422, detail="Invalid duplicate selection.") from error
    except Exception as error:
        logger.exception("Dataset duplicate deletion failed")
        raise HTTPException(status_code=409, detail="Unable to delete the duplicate.") from error


@router.post("/lock")
def lock(body: ObjectSelection):
    try:
        return service().create_lock(body.sample_ids)
    except Exception as error:
        logger.exception("Dataset lock creation failed")
        raise HTTPException(status_code=409, detail="Unable to create the dataset lock.") from error


@router.post("/preflight")
def preflight(body: LockedObjectSelection):
    try:
        return service().preflight(body.sample_ids, body.lock_id)
    except Exception as error:
        logger.exception("Dataset-ingestion preflight failed")
        raise HTTPException(status_code=409, detail="Dataset preflight failed.") from error


@router.post("/ingest")
def ingest(body: LockedObjectSelection):
    try:
        return service().ingest(body.sample_ids, body.lock_id)
    except Exception as error:
        logger.exception("Dataset ingestion failed")
        raise HTTPException(status_code=409, detail="Unable to ingest the selected objects.") from error
