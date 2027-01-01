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

class CorrectedMaskInBatch(BaseModel):
    item_id: str = Field(min_length=8, max_length=100)
    mask_png_base64: str = Field(min_length=20)
    reason: str = Field(default='Mask corrected', min_length=2, max_length=200)
    note: str = Field(default='', max_length=2000)
    mask_path: str | None = Field(default=None, max_length=500)

class AtomicReviewBatch(BaseModel):
    approve_ids: list[str] = Field(default_factory=list, max_length=500)
    quarantine_ids: list[str] = Field(default_factory=list, max_length=500)
    approve_pages: list[str] = Field(default_factory=list, max_length=500)
    quarantine_pages: list[str] = Field(default_factory=list, max_length=500)
    corrected_masks: list[CorrectedMaskInBatch] = Field(default_factory=list, max_length=100)
    expected_revision: str | None = None
    note: str = Field(default='Training-library staged batch', max_length=2000)
    request_id: str = Field(min_length=8, max_length=100)

    @model_validator(mode='after')
    def validate_batch(self):
        approve, quarantine = set(self.approve_ids), set(self.quarantine_ids)
        approve_pages = set(self.approve_pages)
        quarantine_pages = set(self.quarantine_pages)
        corrected = {x.item_id for x in self.corrected_masks}
        if approve & quarantine:
            raise ValueError('Items cannot be both approved and quarantined.')
        if approve_pages & quarantine_pages:
            raise ValueError('Pages cannot be both approved and quarantined.')
        if corrected & quarantine:
            raise ValueError('Corrected masks cannot be quarantined in the same Save.')
        if (approve_pages | quarantine_pages) & (approve | quarantine | corrected):
            raise ValueError('Pages cannot be combined with tile decisions in the same Save.')
        if len(approve | quarantine | corrected) + len(approve_pages | quarantine_pages) > 500:
            raise ValueError('A Save may contain at most 500 unique items.')
        if not approve and not quarantine and not corrected and not approve_pages and not quarantine_pages:
            raise ValueError('Batch is empty.')
        return self
