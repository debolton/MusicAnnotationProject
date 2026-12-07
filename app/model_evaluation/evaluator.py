from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import subprocess
import sys
import threading
import traceback
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    hf_hub_download,
    snapshot_download,
)

from .config import settings


ROOT = Path(settings.work_root)
ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$')
PROCS = {}
LOCK = threading.Lock()


def utc():
    return datetime.now(timezone.utc).isoformat()


def safe(v, n):
    if not ID.fullmatch(str(v or '')):
        raise ValueError(f'Invalid {n}.')
    return str(v)


def edir(e):
    return ROOT / safe(e, 'evaluation ID')


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def read(e):
    p = edir(e) / 'status.json'
    if not p.exists():
        raise FileNotFoundError(e)
    return json.loads(p.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8192), b''):
            h.update(block)
    return h.hexdigest()


def device(v):
    if v == 'auto':
        try:
            import torch
            return '0' if torch.cuda.is_available() else 'cpu'
        except Exception:
            return 'cpu'
    return v


def list_challengers():
    api = HfApi(token=settings.hf_token)
    paths = api.list_repo_files(settings.model_repo, repo_type='model')
    prefix = settings.challengers_prefix.rstrip('/') + '/'

    ids = sorted(
        {
            p[len(prefix):].split('/')[0]
            for p in paths
            if p.startswith(prefix) and '/weights/best.pt' in p
        },
        reverse=True,
    )
    return [{'run_id': x} for x in ids]


def list_releases():
    api = HfApi(token=settings.hf_token)
    paths = api.list_repo_files(settings.dataset_repo, repo_type='dataset')
    prefix = settings.releases_prefix.rstrip('/') + '/'

    ids = sorted(
        {
            p[len(prefix):].split('/')[0]
            for p in paths
            if p.startswith(prefix) and p.endswith('/dataset.yaml')
        },
        reverse=True,
    )
    return [{'release_id': x} for x in ids]


def _metric_value(metrics, *names):
    for name in names:
        value = metrics.get(name)
        if value is not None:
            return float(value)
    return None


def _parse_results(csv_path):
    import csv

    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        raise RuntimeError('Ultralytics produced no validation metrics.')

    row = rows[-1]

    return {
        k.strip(): float(v)
        for k, v in row.items()
        if v not in ('', None) and k.strip() != 'epoch'
    }


def _log_tail(log_path, limit=80):
    if not log_path.is_file():
        return ""

    lines = log_path.read_text(errors="replace").splitlines()
    return "\n".join(lines[-limit:])


def _distribution_version(name):
    """
    Return the version of an installed Python distribution without importing it.

    This is particularly useful for OpenCV because several distributions can
    provide the same `cv2` import package.
    """
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def _runtime_environment():
    """
    Capture the actual runtime/import environment used for validation.

    Records both imported-module versions/paths and installed distribution
    versions so dependency collisions are visible in the validation log.
    """
    import cv2
    import numpy
    import torch
    import ultralytics
    import huggingface_hub

    env = {
        "python_version": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "platform": platform.platform(),

        "ultralytics_version": getattr(
            ultralytics,
            "__version__",
            "UNKNOWN",
        ),
        "ultralytics_path": getattr(
            ultralytics,
            "__file__",
            "UNKNOWN",
        ),

        "torch_version": getattr(
            torch,
            "__version__",
            "UNKNOWN",
        ),
        "torch_path": getattr(
            torch,
            "__file__",
            "UNKNOWN",
        ),
        "torch_cuda_version": getattr(
            torch.version,
            "cuda",
            None,
        ),
        "cuda_available": bool(torch.cuda.is_available()),

        "opencv_runtime_version": getattr(
            cv2,
            "__version__",
            "UNKNOWN",
        ),
        "opencv_runtime_path": getattr(
            cv2,
            "__file__",
            "UNKNOWN",
        ),

        "numpy_version": getattr(
            numpy,
            "__version__",
            "UNKNOWN",
        ),
        "numpy_path": getattr(
            numpy,
            "__file__",
            "UNKNOWN",
        ),

        "huggingface_hub_version": getattr(
            huggingface_hub,
            "__version__",
            "UNKNOWN",
        ),

        # All of these distributions can supply the `cv2` package.
        "opencv_python_distribution": _distribution_version(
            "opencv-python"
        ),
        "opencv_python_headless_distribution": _distribution_version(
            "opencv-python-headless"
        ),
        "opencv_contrib_python_distribution": _distribution_version(
            "opencv-contrib-python"
        ),
        "opencv_contrib_python_headless_distribution": _distribution_version(
            "opencv-contrib-python-headless"
        ),

        # Other key distributions involved directly in validation.
        "ultralytics_distribution": _distribution_version(
            "ultralytics"
        ),
        "torch_distribution": _distribution_version(
            "torch"
        ),
        "numpy_distribution": _distribution_version(
            "numpy"
        ),
        "huggingface_hub_distribution": _distribution_version(
            "huggingface-hub"
        ),
    }

    if torch.cuda.is_available():
        try:
            env["cuda_device_count"] = torch.cuda.device_count()
            env["cuda_device_name"] = torch.cuda.get_device_name(0)
        except Exception as exc:
            env["cuda_device_error"] = (
                f"{type(exc).__name__}: {exc}"
            )

    return env


def _write_runtime_environment(log_output, env):
    log_output.write("\n")
    log_output.write("=" * 72 + "\n")
    log_output.write("VALIDATION RUNTIME ENVIRONMENT\n")
    log_output.write("=" * 72 + "\n")

    for key, value in env.items():
        log_output.write(f"{key}: {value}\n")

    log_output.write("=" * 72 + "\n\n")


def _run_validation(model, data_yaml, out_dir, imgsz, batch, dev):
    import contextlib
    import io

    from ultralytics import YOLO

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / f"{out_dir.name}.log"

    log_output = io.StringIO()

    try:
        with (
            contextlib.redirect_stdout(log_output),
            contextlib.redirect_stderr(log_output),
        ):
            # Capture the environment actually being used by this validation
            # process, after the relevant libraries have been imported.
            runtime_env = _runtime_environment()
            _write_runtime_environment(log_output, runtime_env)

            log_output.write("VALIDATION PARAMETERS\n")
            log_output.write("-" * 72 + "\n")
            log_output.write(f"model: {model}\n")
            log_output.write(f"data_yaml: {data_yaml}\n")
            log_output.write(f"output_directory: {out_dir}\n")
            log_output.write(f"imgsz: {imgsz}\n")
            log_output.write(f"batch: {batch}\n")
            log_output.write(f"device: {dev}\n")
            log_output.write("-" * 72 + "\n\n")

            model_instance = YOLO(str(model), task="segment")

            model_instance.val(
                data=str(data_yaml),
                imgsz=imgsz,
                batch=batch,
                device=dev,
                project=str(out_dir.parent),
                name=out_dir.name,
                exist_ok=False,
                plots=False,
                save_json=True,
                verbose=True,
            )

    except Exception as exc:
        log_output.write("\n--- exception traceback ---\n")
        log_output.write(traceback.format_exc())

        log_path.write_text(log_output.getvalue())

        tail = _log_tail(log_path)

        raise RuntimeError(
            f"Validation failed for {model}; see {log_path}\n"
            f"--- validation log tail ---\n{log_output.getvalue()}"
        ) from exc

    log_path.write_text(log_output.getvalue())

    try:
        return _parse_results(out_dir / "results.csv")

    except Exception as exc:
        tail = _log_tail(log_path)

        raise RuntimeError(
            f"Validation completed without readable results at "
            f"{out_dir / 'results.csv'}; see {log_path}\n"
            f"--- validation log tail ---\n{log_output.getvalue()}"
        ) from exc


def _summary(metrics):
    return {
        'precision': _metric_value(
            metrics,
            'metrics/precision(M)',
            'metrics/precision(B)',
        ),
        'recall': _metric_value(
            metrics,
            'metrics/recall(M)',
            'metrics/recall(B)',
        ),
        'map50': _metric_value(
            metrics,
            'metrics/mAP50(M)',
            'metrics/mAP50(B)',
        ),
        'map50_95': _metric_value(
            metrics,
            'metrics/mAP50-95(M)',
            'metrics/mAP50-95(B)',
        ),
    }


def _gate(inc, chal, policy):
    delta = {
        k: (
            chal[k] - inc[k]
            if chal.get(k) is not None and inc.get(k) is not None
            else None
        )
        for k in inc
    }

    checks = {
        'map50_delta':
            delta['map50'] is not None
            and delta['map50'] >= policy['minimum_map50_delta'],

        'map50_95_delta':
            delta['map50_95'] is not None
            and delta['map50_95'] >= policy['minimum_map50_95_delta'],

        'recall_non_regression':
            delta['recall'] is not None
            and delta['recall'] >= -policy['maximum_recall_drop'],

        'precision_non_regression':
            delta['precision'] is not None
            and delta['precision'] >= -policy['maximum_precision_drop'],
    }

    return {
        'recommendation':
            'eligible_for_adoption'
            if all(checks.values())
            else 'do_not_adopt',
        'checks': checks,
        'delta': delta,
    }


def _upload(evaluation_id, status):
    api = HfApi(token=settings.hf_token)
    root = edir(evaluation_id)
    dest = f'{settings.evaluations_prefix}/{evaluation_id}'
    ops = []

    for path in root.rglob('*'):
        if path.is_file() and path.name != 'status.json':
            ops.append(
                CommitOperationAdd(
                    path_in_repo=f'{dest}/{path.relative_to(root)}',
                    path_or_fileobj=str(path),
                )
            )

    report = json.dumps(
        status,
        indent=2,
        sort_keys=True,
    ).encode()

    ops.append(
        CommitOperationAdd(
            path_in_repo=f'{dest}/evaluation_report.json',
            path_or_fileobj=report,
        )
    )

    commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type='model',
        operations=ops,
        commit_message=f'model evaluation: {evaluation_id}',
    )

    return commit.oid


def _worker(evaluation_id):
    s = read(evaluation_id)
    s['state'] = 'running'
    s['started_utc'] = utc()
    atomic(edir(evaluation_id) / 'status.json', s)

    try:
        root = edir(evaluation_id)
        dataset = root / 'dataset'

        release = (
            Path(
                snapshot_download(
                    repo_id=settings.dataset_repo,
                    repo_type='dataset',
                    revision=settings.dataset_revision,
                    allow_patterns=[
                        f"{settings.releases_prefix}/"
                        f"{s['release_id']}/**"
                    ],
                    local_dir=str(dataset),
                    token=settings.hf_token,
                )
            )
            / settings.releases_prefix
            / s['release_id']
        )

        yaml = release / 'dataset.yaml'

        if not yaml.is_file():
            raise RuntimeError(
                'Selected release has no dataset.yaml.'
            )

        challenger = root / 'challenger.pt'
        remote = (
            f"{settings.challengers_prefix}/"
            f"{s['challenger_run_id']}/weights/best.pt"
        )

        Path(
            hf_hub_download(
                settings.model_repo,
                remote,
                repo_type='model',
                token=settings.hf_token,
                local_dir=str(root),
                force_download=True,
            )
        ).replace(challenger)

        incumbent = Path(settings.incumbent_path)

        if not incumbent.is_file():
            raise RuntimeError(
                f'Incumbent not found: {incumbent}'
            )

        inc_raw = _run_validation(
            incumbent,
            yaml,
            root / 'incumbent_eval',
            s['imgsz'],
            s['batch'],
            s['device'],
        )

        chal_raw = _run_validation(
            challenger,
            yaml,
            root / 'challenger_eval',
            s['imgsz'],
            s['batch'],
            s['device'],
        )

        inc = _summary(inc_raw)
        chal = _summary(chal_raw)
        gate = _gate(inc, chal, s['policy'])

        s.update(
            state='completed',
            finished_utc=utc(),
            incumbent={
                'path': str(incumbent),
                'sha256': sha(incumbent),
                'metrics': inc,
            },
            challenger={
                'run_id': s['challenger_run_id'],
                'sha256': sha(challenger),
                'metrics': chal,
            },
            gate=gate,
            human_decision='pending',
            promotion_status='not_promoted',
        )

        atomic(root / 'status.json', s)

        s['model_commit_oid'] = _upload(
            evaluation_id,
            s,
        )

        atomic(root / 'status.json', s)

    except Exception as e:
        s = read(evaluation_id)

        s.update(
            state='failed',
            finished_utc=utc(),
            error=str(e),
            promotion_status='not_promoted',
        )

        atomic(
            edir(evaluation_id) / 'status.json',
            s,
        )


def launch(
    challenger_run_id,
    release_id,
    imgsz,
    batch,
    requested_device,
    policy,
):
    if not settings.hf_token:
        raise RuntimeError(
            'HF_TOKEN is not configured.'
        )

    evaluation_id = (
        f"eval-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-"
        f"{uuid.uuid4().hex[:8]}"
    )

    root = edir(evaluation_id)
    root.mkdir(parents=True)

    s = {
        'evaluation_id': evaluation_id,
        'state': 'queued',
        'created_utc': utc(),
        'challenger_run_id': safe(
            challenger_run_id,
            'challenger run ID',
        ),
        'release_id': safe(
            release_id,
            'release ID',
        ),
        'imgsz': imgsz,
        'batch': batch,
        'device': device(requested_device),
        'policy': policy,
        'human_decision': 'pending',
        'promotion_status': 'not_promoted',
    }

    atomic(root / 'status.json', s)

    threading.Thread(
        target=_worker,
        args=(evaluation_id,),
        daemon=True,
    ).start()

    return s


def status(evaluation_id):
    return read(evaluation_id)


def decide(evaluation_id, decision, note):
    s = read(evaluation_id)

    if s.get('state') != 'completed':
        raise RuntimeError(
            'Evaluation must complete before a decision is recorded.'
        )

    s.update(
        human_decision=decision,
        decision_note=note,
        decision_utc=utc(),
        promotion_status=(
            'approved_for_promotion'
            if decision == 'adopt'
            else 'not_promoted'
        ),
    )

    atomic(
        edir(evaluation_id) / 'status.json',
        s,
    )

    api = HfApi(token=settings.hf_token)

    dest = (
        f'{settings.evaluations_prefix}/'
        f'{evaluation_id}/decision.json'
    )

    commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type='model',
        operations=[
            CommitOperationAdd(
                path_in_repo=dest,
                path_or_fileobj=json.dumps(
                    {
                        'evaluation_id': evaluation_id,
                        'decision': decision,
                        'note': note,
                        'utc': s['decision_utc'],
                    },
                    indent=2,
                ).encode(),
            )
        ],
        commit_message=(
            f'evaluation decision: '
            f'{evaluation_id} {decision}'
        ),
    )

    s['decision_commit_oid'] = commit.oid

    atomic(
        edir(evaluation_id) / 'status.json',
        s,
    )

    return s