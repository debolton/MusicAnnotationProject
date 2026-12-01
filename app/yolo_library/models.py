from pydantic import BaseModel, Field, model_validator, field_validator
from typing import Literal, Optional

Status = Literal["approved", "needs_review", "quarantined", "protected"]
Role = Literal["train", "validation", "hard_negative", "regression", "independent"]

class ReviewUpdate(BaseModel):
    status: Status
    reason: str = Field(min_length=2, max_length=200)
    note: str = Field(default="", max_length=2000)
    expected_revision: Optional[str] = None

class MaskCorrection(BaseModel):
    mask_png_base64: str
    reason: str = Field(min_length=2, max_length=200)
    note: str = Field(default="", max_length=2000)
    expected_revision: Optional[str] = None

class ReleaseRequest(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9._-]{3,80}$")
    note: str = Field(default="", max_length=2000)

class TrainingRequest(BaseModel):
    release_id: str = Field(min_length=1, max_length=100, pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$')
    epochs: int = Field(default=100, ge=1, le=300)
    imgsz: int = Field(default=640, ge=128, le=2048)
    batch: int = Field(default=16, ge=1, le=128)
    device: str = Field(default='auto', min_length=1, max_length=40)
    model: str = Field(default='yolo11n-seg.pt', min_length=1, max_length=300)
    patience: int = Field(default=30, ge=0, le=300)
    workers: int = Field(default=4, ge=0, le=32)

    @field_validator('device')
    @classmethod
    def validate_device(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {'auto', 'cpu'} and not all(part.isdigit() for part in value.split(',')):
            raise ValueError('Use auto, cpu, or GPU indexes such as 0 or 0,1.')
        return value


class CorrectedMaskInBatch(BaseModel):
    item_id: str = Field(min_length=8, max_length=100)
    mask_png_base64: str = Field(min_length=20)
    reason: str = Field(default='Mask corrected', min_length=2, max_length=200)
    note: str = Field(default='', max_length=2000)
    mask_path: str | None = Field(default=None, max_length=500)

class AtomicReviewBatch(BaseModel):
    approve_ids: list[str] = Field(default_factory=list, max_length=500)
    quarantine_ids: list[str] = Field(default_factory=list, max_length=500)
    corrected_masks: list[CorrectedMaskInBatch] = Field(default_factory=list, max_length=100)
    expected_revision: str | None = None
    note: str = Field(default='Training-library staged batch', max_length=2000)
    request_id: str = Field(min_length=8, max_length=100)

    @model_validator(mode='after')
    def validate_batch(self):
        approve, quarantine = set(self.approve_ids), set(self.quarantine_ids)
        corrected = {x.item_id for x in self.corrected_masks}
        if approve & quarantine:
            raise ValueError('Items cannot be both approved and quarantined.')
        if corrected & quarantine:
            raise ValueError('Corrected masks cannot be quarantined in the same Save.')
        if len(approve | quarantine | corrected) > 500:
            raise ValueError('A Save may contain at most 500 unique items.')
        if not approve and not quarantine and not corrected:
            raise ValueError('Batch is empty.')
        return self
