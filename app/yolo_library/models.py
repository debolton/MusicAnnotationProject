from pydantic import BaseModel, Field, model_validator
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
    release_id: str
    epochs: int = Field(default=100, ge=1, le=1000)
    imgsz: int = Field(default=1024, ge=256, le=4096)
    batch: int = Field(default=4, ge=1, le=128)
    device: str = Field(default="0", max_length=30)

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
