"""Verified runtime assets for a committed p_print final-development run."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

_RUN_ID = re.compile(r'^[0-9a-f]{64}$')
_MAX_ARTIFACT_BYTES = 250_000_000


def _verified(s3, bucket, key, expected):
    response = s3.get_object(Bucket=bucket, Key=key)
    if response.get('ContentLength', 0) > _MAX_ARTIFACT_BYTES:
        raise ValueError(f'p_print artifact too large: {key}')
    raw = response['Body'].read(_MAX_ARTIFACT_BYTES + 1)
    if len(raw) > _MAX_ARTIFACT_BYTES or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'p_print artifact hash mismatch: {key}')
    return raw


def load_operator(s3, bucket, run_id, work_dir, operator_path, print_bundle,
                  remove_bundle, device='cpu'):
    """Load a challenger p_print predictor into the frozen V8.9 operator."""
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError('Invalid p_print run ID')
    from .pprint_final_training import FINAL_RUNS

    prefix = FINAL_RUNS + run_id + '/'
    commit = json.loads(s3.get_object(
        Bucket=bucket, Key=prefix + 'COMMIT.json')['Body'].read())
    files = commit.get('files') or {}
    if (commit.get('schema') != 'pprint-final-run-v1'
            or commit.get('run_id') != run_id
            or commit.get('promotion_authorised') is not False
            or not all(name in files for name in ('summary.json', 'threshold.json',
                                                   'model.pt', 'calibrator.joblib'))):
        raise ValueError('Selected p_print run is not a complete development run')
    summary = json.loads(_verified(
        s3, bucket, prefix + 'summary.json', files['summary.json']))
    threshold = json.loads(_verified(
        s3, bucket, prefix + 'threshold.json', files['threshold.json']))
    selected_threshold = threshold.get('threshold')
    if (summary.get('run_id') != run_id
            or summary.get('status') != 'FINAL_DEVELOPMENT_SCORED'
            or summary.get('promotion_authorised') is not False
            or isinstance(selected_threshold, bool)
            or not isinstance(selected_threshold, (int, float))
            or not 0 <= selected_threshold <= 1):
        raise ValueError('Selected p_print run has no valid development threshold')

    model_bytes = _verified(s3, bucket, prefix + 'model.pt', files['model.pt'])
    calibrator_bytes = _verified(
        s3, bucket, prefix + 'calibrator.joblib', files['calibrator.joblib'])
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    model_path = work_dir / 'pprint_model.pt'
    calibrator_path = work_dir / 'pprint_calibrator.joblib'
    model_path.write_bytes(model_bytes)
    calibrator_path.write_bytes(calibrator_bytes)

    import joblib
    import torch
    from .pprint_trainer import TopologyCNN

    model = TopologyCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True), strict=True)
    model.eval()
    calibrator = joblib.load(calibrator_path)

    source = Path(operator_path).read_text()
    needle = 'provisional = calibrated_print >= 0.995'
    if source.count(needle) != 1:
        raise RuntimeError('Frozen V8.9 p_print threshold source changed')
    patched = source.replace(
        needle,
        "provisional = calibrated_print >= getattr(self, 'p_print_threshold', 0.995)",
    )
    patched_path = work_dir / 'pprint_v89_operator.py'
    patched_path.write_text(patched)
    spec = importlib.util.spec_from_file_location(
        f'pprint_v89_{run_id}', patched_path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Could not load patched V8.9 operator')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    operator = module.load_v89_operator(
        Path(print_bundle), Path(remove_bundle), device=device)
    operator.p_model = model
    operator.p_cal = calibrator
    operator.p_print_threshold = float(selected_threshold)
    return operator, {
        'pprint_run_id': run_id,
        'pprint_threshold': float(selected_threshold),
        'pprint_model_sha256': hashlib.sha256(model_bytes).hexdigest(),
        'pprint_calibrator_sha256': hashlib.sha256(calibrator_bytes).hexdigest(),
        'pprint_operator_sha256': hashlib.sha256(patched.encode()).hexdigest(),
    }
