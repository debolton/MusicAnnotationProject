from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Settings:
    namespace: str = os.getenv('HF_S3_NAMESPACE','debolton').strip()
    bucket: str = (os.getenv('HF_EVIDENCE_BUCKET') or os.getenv('HF_S3_BUCKET') or 'MusicAnnotationProject-storage').strip()
    access_key: str = (os.getenv('HF_S3_ACCESS_KEY_ID') or os.getenv('AWS_ACCESS_KEY_ID') or '').strip()
    secret_key: str = (os.getenv('HF_S3_SECRET_ACCESS_KEY') or os.getenv('AWS_SECRET_ACCESS_KEY') or '').strip()
    endpoint: str = os.getenv('HF_S3_ENDPOINT_URL','').strip()
    region: str = os.getenv('HF_S3_REGION','us-east-1').strip() or 'us-east-1'
    prefix: str = os.getenv('HF_S3_PREFIX','music_annotation_evidence').strip().strip('/')
    dataset_repo: str = os.getenv('YOLO_DATASET_REPO','debolton/MusicAnnotationProject')
    dataset_revision: str = os.getenv('YOLO_WORKING_REVISION','main')
    output_prefix: str = os.getenv('YOLO_INGESTION_PREFIX','whole_page_ingestion').strip('/')
    ledger_path: str = os.getenv('YOLO_INGESTION_LEDGER','training-library/whole_page_ingestion_ledger.json').strip('/')
    hf_token: str = os.getenv('HF_TOKEN','')
    tile_size: int = int(os.getenv('YOLO_TILE_SIZE','640'))
    tile_stride: int = int(os.getenv('YOLO_TILE_STRIDE','320'))
    min_component_area: int = int(os.getenv('YOLO_MASK_MIN_COMPONENT_AREA','30'))
    hitl_dilation_size: int = int(os.getenv('YOLO_HITL_DILATION_SIZE','3'))
    hitl_dilation_iterations: int = int(os.getenv('YOLO_HITL_DILATION_ITERATIONS','1'))
    hitl_closing_size: int = int(os.getenv('YOLO_HITL_CLOSING_SIZE','5'))
    minimum_contour_area: float = float(os.getenv('YOLO_MINIMUM_CONTOUR_AREA','6'))
    polygon_epsilon_fraction: float = float(os.getenv('YOLO_POLYGON_EPSILON_FRACTION','0.002'))
    jpeg_quality: int = int(os.getenv('YOLO_JPEG_QUALITY','95'))
settings=Settings()
