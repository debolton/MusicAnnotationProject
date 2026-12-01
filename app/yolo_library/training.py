from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUN_ROOT = Path(os.getenv('YOLO_RUN_ROOT', '/data/training-runs')).resolve()
DATASET_RELEASE_ROOT = Path(os.getenv('YOLO_DATASET_RELEASE_ROOT', '/data/dataset-releases')).resolve()
ULTRALYTICS_MODEL = os.getenv('YOLO_BASE_MODEL', 'yolo11n-seg.pt')
MAX_EPOCHS = int(os.getenv('YOLO_MAX_EPOCHS', '300'))
MAX_IMGSZ = int(os.getenv('YOLO_MAX_IMGSZ', '2048'))
MAX_BATCH = int(os.getenv('YOLO_MAX_BATCH', '128'))
MAX_CONCURRENT_RUNS = int(os.getenv('YOLO_MAX_CONCURRENT_RUNS', '1'))
_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$')
_LOCK = threading.Lock()
_PROCESSES: dict[str, subprocess.Popen[str]] = {}


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str), encoding='utf-8')
    temporary.replace(path)


def _safe_id(value: str, label: str) -> str:
    value = str(value or '').strip()
    if not _ID.fullmatch(value):
        raise ValueError(f'Invalid {label}.')
    return value


def _run_dir(run_id: str) -> Path:
    return RUN_ROOT / _safe_id(run_id, 'run ID')


def _status_path(run_id: str) -> Path:
    return _run_dir(run_id) / 'status.json'


def _read_status(run_id: str) -> dict[str, Any]:
    path = _status_path(run_id)
    if not path.exists():
        raise FileNotFoundError(run_id)
    return json.loads(path.read_text(encoding='utf-8'))


def _find_dataset_yaml(release_id: str) -> Path:
    release_id = _safe_id(release_id, 'release ID')
    release_dir = (DATASET_RELEASE_ROOT / release_id).resolve()
    if release_dir.parent != DATASET_RELEASE_ROOT or not release_dir.is_dir():
        raise ValueError(f'Dataset release {release_id!r} was not found on this trainer.')
    candidates = [release_dir / 'dataset.yaml', release_dir / 'dataset.yml', release_dir / 'dataset_v3.yaml']
    candidates += sorted(release_dir.glob('*.yaml')) + sorted(release_dir.glob('*.yml'))
    yaml_path = next((path for path in candidates if path.is_file()), None)
    if yaml_path is None:
        raise ValueError(f'Dataset release {release_id!r} contains no YOLO dataset YAML.')
    return yaml_path


def _running_count() -> int:
    count = 0
    for folder in RUN_ROOT.glob('*') if RUN_ROOT.exists() else []:
        path = folder / 'status.json'
        if not path.exists():
            continue
        try:
            if json.loads(path.read_text()).get('state') in {'queued', 'running', 'cancelling'}:
                count += 1
        except Exception:
            pass
    return count


def _device_value(device: str) -> str:
    value = str(device or 'auto').strip().lower()
    if value == 'auto':
        try:
            import torch
            return '0' if torch.cuda.is_available() else 'cpu'
        except Exception:
            return 'cpu'
    if value == 'cpu' or re.fullmatch(r'\d+(,\d+)*', value):
        return value
    raise ValueError('Device must be auto, cpu, or a comma-separated GPU index such as 0 or 0,1.')


def _tail(path: Path, lines: int = 100) -> list[str]:
    if not path.exists():
        return []
    with path.open('r', encoding='utf-8', errors='replace') as handle:
        return handle.readlines()[-lines:]


def _artifact_inventory(run_dir: Path) -> list[dict[str, Any]]:
    artefacts = []
    for relative in ('results.csv', 'results.png', 'confusion_matrix.png', 'confusion_matrix_normalized.png',
                     'MaskPR_curve.png', 'MaskF1_curve.png', 'MaskP_curve.png', 'MaskR_curve.png',
                     'weights/best.pt', 'weights/last.pt', 'args.yaml'):
        path = run_dir / 'ultralytics' / relative
        if path.is_file():
            artefacts.append({'name': relative, 'path': str(path), 'bytes': path.stat().st_size})
    return artefacts


def _worker(run_id: str, command: list[str], environment: dict[str, str]) -> None:
    run_dir = _run_dir(run_id)
    log_path = run_dir / 'training.log'
    status = _read_status(run_id)
    status.update(state='running', started_utc=_utc(), command=command)
    _atomic_json(_status_path(run_id), status)
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log:
            process = subprocess.Popen(command, cwd=run_dir, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT, text=True, start_new_session=True)
            with _LOCK:
                _PROCESSES[run_id] = process
            code = process.wait()
        status = _read_status(run_id)
        cancelled = status.get('state') == 'cancelling'
        state = 'cancelled' if cancelled else ('completed' if code == 0 else 'failed')
        status.update(state=state, finished_utc=_utc(), exit_code=code,
                      artefacts=_artifact_inventory(run_dir))
        best = run_dir / 'ultralytics' / 'weights' / 'best.pt'
        status['best_checkpoint'] = str(best) if best.is_file() else None
        status['promotion_status'] = 'not_promoted'
        _atomic_json(_status_path(run_id), status)
    except Exception as error:
        status = _read_status(run_id)
        status.update(state='failed', finished_utc=_utc(), error=str(error), promotion_status='not_promoted')
        _atomic_json(_status_path(run_id), status)
    finally:
        with _LOCK:
            _PROCESSES.pop(run_id, None)


def launch(release_id: str, epochs: int, imgsz: int, batch: int, device: str,
           model: str | None = None, patience: int = 30, workers: int = 4) -> dict[str, Any]:
    release_id = _safe_id(release_id, 'release ID')
    epochs = int(epochs); imgsz = int(imgsz); batch = int(batch); patience = int(patience); workers = int(workers)
    if not 1 <= epochs <= MAX_EPOCHS: raise ValueError(f'Epochs must be between 1 and {MAX_EPOCHS}.')
    if not 128 <= imgsz <= MAX_IMGSZ: raise ValueError(f'Image size must be between 128 and {MAX_IMGSZ}.')
    if not 1 <= batch <= MAX_BATCH: raise ValueError(f'Batch must be between 1 and {MAX_BATCH}.')
    if not 0 <= patience <= epochs: raise ValueError('Patience must be between 0 and epochs.')
    if not 0 <= workers <= 32: raise ValueError('Workers must be between 0 and 32.')
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if _running_count() >= MAX_CONCURRENT_RUNS:
        raise RuntimeError('The configured concurrent-training limit has been reached.')
    yaml_path = _find_dataset_yaml(release_id)
    chosen_model = str(model or ULTRALYTICS_MODEL).strip()
    if not chosen_model or len(chosen_model) > 300: raise ValueError('Invalid base model.')
    chosen_device = _device_value(device)
    run_id = f"train-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    run_dir = _run_dir(run_id); run_dir.mkdir(parents=False, exist_ok=False)
    output_dir = run_dir / 'ultralytics'
    command = [sys.executable, '-m', 'ultralytics', 'train', 'task=segment', f'model={chosen_model}',
               f'data={yaml_path}', f'epochs={epochs}', f'imgsz={imgsz}', f'batch={batch}',
               f'device={chosen_device}', f'patience={patience}', f'workers={workers}',
               f'project={output_dir.parent}', f'name={output_dir.name}', 'exist_ok=False',
               'plots=True', 'save=True', 'verbose=True']
    status = {'run_id':run_id, 'state':'queued', 'created_utc':_utc(), 'release_id':release_id,
              'dataset_yaml':str(yaml_path), 'base_model':chosen_model, 'epochs':epochs, 'imgsz':imgsz,
              'batch':batch, 'device':chosen_device, 'patience':patience, 'workers':workers,
              'log_path':str(run_dir/'training.log'), 'promotion_status':'not_promoted', 'artefacts':[]}
    _atomic_json(_status_path(run_id), status)
    environment = os.environ.copy(); environment['PYTHONUNBUFFERED'] = '1'
    threading.Thread(target=_worker, args=(run_id, command, environment), daemon=True).start()
    return status


def status(run_id: str) -> dict[str, Any]:
    value = _read_status(run_id)
    value['log_tail'] = [line.rstrip('\n') for line in _tail(Path(value['log_path']), 120)]
    value['artefacts'] = _artifact_inventory(_run_dir(run_id))
    return value


def cancel(run_id: str) -> dict[str, Any]:
    value = _read_status(run_id)
    if value.get('state') not in {'queued', 'running'}:
        return value
    value['state'] = 'cancelling'; value['cancel_requested_utc'] = _utc(); _atomic_json(_status_path(run_id), value)
    with _LOCK:
        process = _PROCESSES.get(run_id)
    if process and process.poll() is None:
        process.terminate()
    return status(run_id)


def capabilities() -> dict[str, Any]:
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        gpu = torch.cuda.get_device_name(0) if cuda else None
    except Exception:
        cuda = False; gpu = None
    return {'available': shutil.which('python') is not None, 'ultralytics_importable': _ultralytics_available(),
            'cuda_available': cuda, 'gpu_name': gpu, 'default_model': ULTRALYTICS_MODEL,
            'max_epochs': MAX_EPOCHS, 'max_imgsz': MAX_IMGSZ, 'max_batch': MAX_BATCH,
            'max_concurrent_runs': MAX_CONCURRENT_RUNS, 'dataset_release_root': str(DATASET_RELEASE_ROOT)}


def _ultralytics_available() -> bool:
    try:
        import ultralytics  # noqa: F401
        return True
    except Exception:
        return False
