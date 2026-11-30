from pydantic import BaseModel, Field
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
