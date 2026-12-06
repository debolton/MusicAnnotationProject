from dataclasses import dataclass
import os
from pathlib import Path

@dataclass(frozen=True)
class EvaluationSettings:
    dataset_repo: str = os.getenv('YOLO_DATASET_REPO', 'debolton/MusicAnnotationProject')
    model_repo: str = os.getenv('YOLO_MODEL_REPO', 'debolton/MusicAnnotationProject')
    dataset_revision: str = os.getenv('YOLO_WORKING_REVISION', 'main')
    releases_prefix: str = os.getenv('YOLO_RELEASES_PREFIX', 'releases')
    challengers_prefix: str = os.getenv('YOLO_CHALLENGERS_PREFIX', 'challengers')
    evaluations_prefix: str = os.getenv('YOLO_EVALUATIONS_PREFIX', 'evaluations')
    incumbent_path: str = os.getenv('YOLO_INCUMBENT_PATH', (Path(__file__).resolve().parents[2] / "frozen" / "yolo_detector" / "best.pt"))
    work_root: str = os.getenv('YOLO_EVALUATION_ROOT', '/tmp/yolo-evaluations')
    hf_token: str = os.getenv('HF_TOKEN', '')
    max_concurrent: int = int(os.getenv('YOLO_MAX_CONCURRENT_EVALUATIONS', '1'))

settings = EvaluationSettings()
