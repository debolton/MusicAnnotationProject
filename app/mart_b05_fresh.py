"""Generate fresh detector confidence for every verified paired-scan page."""
import hashlib,json
from pathlib import Path
import cv2,numpy as np

def add_yolo_confidence(manifest_path):
    from app.yolo import load, confidence_map
    manifest_path=Path(manifest_path)
    doc=json.loads(manifest_path.read_text())
    model=load('frozen/yolo_detector/best.pt')
    for page in doc['pages']:
        observed_path=manifest_path.parent/page['observed']['path']
        observed=cv2.imread(str(observed_path),cv2.IMREAD_GRAYSCALE)
        if observed is None:raise ValueError('INVALID_OBSERVED_IMAGE')
        confidence=np.asarray(confidence_map(observed,model),dtype=np.float32)
        if confidence.shape!=observed.shape or not np.isfinite(confidence).all() or np.any((confidence<0)|(confidence>1)):
            raise ValueError('INVALID_YOLO_CONFIDENCE')
        output=observed_path.parent/'p_annotation.npy'
        np.save(output,confidence,allow_pickle=False)
        page['p_annotation']={'path':str(output.relative_to(manifest_path.parent)), 'sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
    doc['fresh_yolo_confidence']=True
    doc['b0_reference']='fresh_deterministic_replay_not_historical_equivalence'
    manifest_path.write_text(json.dumps(doc,indent=2))
    return manifest_path
