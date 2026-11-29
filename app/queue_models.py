from enum import StrEnum
from pydantic import BaseModel


class JobStage(StrEnum):
    YOLO = "YOLO"
    CORRECTION = "CORRECTION"


class JobStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"


class MaskReviewStatus(StrEnum):
    NOT_READY = "NOT_READY"
    READY = "READY"
    IN_PROGRESS = "IN_PROGRESS"
    AUTHORISED = "AUTHORISED"


class CorrectionReviewStatus(StrEnum):
    NOT_READY = "NOT_READY"
    READY = "READY"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class BatchStatus(StrEnum):
    ACTIVE = "ACTIVE"
    COMPLETE = "COMPLETE"
    FAILED = "FAILED"


class PageState(BaseModel):
    page_id: str
    batch_id: str
    page_index: int
    source_member: str | None = None
    source_page_number: int | None = None
    yolo_status: JobStatus = JobStatus.PENDING
    mask_review_status: MaskReviewStatus = MaskReviewStatus.NOT_READY
    correction_status: JobStatus = JobStatus.PENDING
    correction_review_status: CorrectionReviewStatus = CorrectionReviewStatus.NOT_READY
    authoritative_revision: int | None = None
    last_error_stage: str | None = None
    last_error_type: str | None = None
    last_error_message: str | None = None
