"""Read-only MART calibration export endpoint.
Mount with: from app.pprint_training.mart_calibration_api import router; app.include_router(router)
Requires boto3, joblib, numpy, scikit-learn and existing S3 credentials.
"""
from __future__ import annotations
import hashlib
import io
import os
from importlib.metadata import version

import boto3
import joblib
import numpy as np
from botocore.config import Config
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

router = APIRouter(prefix='/api/pprint', tags=['pprint-calibration-diagnostics'])
RUN_ID = '0794c7d751b496641a111905d221510e48ec370d658e41b95cdfdf63ce284651'
PREFIX = f'music_annotation_evidence/v89_p_print/training_runs/{RUN_ID}/calibrators/'


def _client_bucket():
    namespace = os.environ.get('HF_S3_NAMESPACE', 'debolton').strip()
    bucket = os.environ.get('HF_EVIDENCE_BUCKET', 'MusicAnnotationProject-storage').strip()
    endpoint = os.environ.get('HF_S3_ENDPOINT_URL') or f'https://{namespace}.s3.hf.co'
    access = os.environ.get('HF_S3_ACCESS_KEY_ID') or os.environ.get('AWS_ACCESS_KEY_ID')
    secret = os.environ.get('HF_S3_SECRET_ACCESS_KEY') or os.environ.get('AWS_SECRET_ACCESS_KEY')
    if not access or not secret or not bucket:
        raise RuntimeError('Missing S3 credentials or bucket configuration')
    client = boto3.client('s3', endpoint_url=endpoint, aws_access_key_id=access,
                          aws_secret_access_key=secret,
                          config=Config(region_name=os.environ.get('HF_S3_REGION', 'us-east-1'),
                                        s3={'addressing_style': 'path'},
                                        retries={'max_attempts': 5, 'mode': 'standard'}))
    return client, bucket


@router.get('/diagnostics/calibration-curves')
def calibration_curves():
    """Read exactly ten known S3 artifacts; return JSON, never write S3.

    Restrict this diagnostic route to trusted operators before production exposure.
    Joblib deserialization is safe ONLY for trusted artifacts.
    """
    try:
        s3, bucket = _client_bucket()
        output = []
        for fold in range(1, 11):
            key = PREFIX + f'fold{fold}.joblib'
            raw = s3.get_object(Bucket=bucket, Key=key)['Body'].read()
            obj = joblib.load(io.BytesIO(raw))
            if not hasattr(obj, 'X_thresholds_') or not hasattr(obj, 'y_thresholds_'):
                raise ValueError(f'Fold {fold} is not a fitted isotonic calibrator')
            x = np.asarray(obj.X_thresholds_, dtype=np.float64)
            y = np.asarray(obj.y_thresholds_, dtype=np.float64)
            if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) == 0:
                raise ValueError(f'Fold {fold}: malformed thresholds')
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f'Fold {fold}: non-finite thresholds')
            output.append({
                'fold': fold, 's3_key': key, 'sha256': hashlib.sha256(raw).hexdigest(),
                'bytes': len(raw), 'method': type(obj).__module__ + '.' + type(obj).__name__,
                'out_of_bounds': obj.out_of_bounds, 'increasing': bool(obj.increasing_),
                'X_min': float(obj.X_min_), 'X_max': float(obj.X_max_),
                'X_thresholds': x.tolist(), 'y_thresholds': y.tolist(),
                'n_thresholds': len(x),
                'y_min': None if obj.y_min is None else float(obj.y_min),
                'y_max': None if obj.y_max is None else float(obj.y_max),
            })
        return JSONResponse({
            'schema': 'mart-calibration-curves-v1', 'run_id': RUN_ID,
            'fold_count': len(output), 'scikit_learn_version': version('scikit-learn'),
            'calibrators': output,
        }, headers={'Cache-Control': 'no-store', 'Content-Disposition':
                    'attachment; filename="mart_calibration_curves.json"'})
    except Exception as exc:
        # Do not leak credentials, storage paths or tracebacks through the API.
        raise HTTPException(status_code=500, detail=f'Calibration export failed ({type(exc).__name__}); check server logs') from exc
