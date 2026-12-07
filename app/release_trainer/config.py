from dataclasses import dataclass
import os

@dataclass(frozen=True)
class ReleaseTrainerSettings:
    dataset_repo: str = os.getenv('YOLO_DATASET_REPO', 'debolton/MusicAnnotationProject')
    model_repo: str = os.getenv('YOLO_MODEL_REPO', 'debolton/MusicAnnotationProject')
    dataset_revision: str = os.getenv('YOLO_WORKING_REVISION', 'main')
    records_prefix: str = os.getenv('YOLO_RECORDS_PREFIX', 'training-library')
    releases_prefix: str = os.getenv('YOLO_RELEASES_PREFIX', 'releases')
    challengers_prefix: str = os.getenv('YOLO_CHALLENGERS_PREFIX', 'challengers')
    incumbent_path: str = os.getenv('YOLO_INCUMBENT_PATH', '/code/frozen/yolo_detector/best.pt')
    run_root: str = os.getenv('YOLO_RUN_ROOT', '/tmp/yolo-training-runs')
    hf_token: str = os.getenv('HF_TOKEN', '')
    max_concurrent_runs: int = int(os.getenv('YOLO_MAX_CONCURRENT_RUNS', '1'))

settings = ReleaseTrainerSettings()
