from dataclasses import dataclass
import os

@dataclass(frozen=True)
class YoloLibrarySettings:
    repo_id: str = os.getenv("YOLO_DATASET_REPO", "debolton/MusicAnnotationProject")
    repo_type: str = os.getenv("YOLO_REPO_TYPE", "dataset")
    working_revision: str = os.getenv("YOLO_WORKING_REVISION", "main")
    releases_prefix: str = os.getenv("YOLO_RELEASES_PREFIX", "releases")
    records_prefix: str = os.getenv("YOLO_RECORDS_PREFIX", "training-library")
    trainer_mode: str = os.getenv("YOLO_TRAINER_MODE", "command")
    trainer_command: str = os.getenv("YOLO_TRAINER_COMMAND", "")
    allow_destructive_delete: bool = os.getenv("YOLO_ALLOW_DESTRUCTIVE_DELETE", "false").lower() == "true"
    hf_token: str = os.getenv("HF_TOKEN", "")

settings = YoloLibrarySettings()
