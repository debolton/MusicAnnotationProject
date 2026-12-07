from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import platform
import re
import sys
import threading
import traceback
import uuid

from datetime import datetime, timezone
from pathlib import Path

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

COMMENTARY_LOG_NAME = "evaluation.log"
COMMENTARY_TAIL_LINES = 80
DETAIL_TAIL_LINES = 120


def utc():
    return datetime.now(timezone.utc).isoformat()


def safe(value, name):
    if not ID.fullmatch(str(value or '')):
        raise ValueError(f'Invalid {name}.')
    return str(value)


def edir(evaluation_id):
    return ROOT / safe(evaluation_id, 'evaluation ID')


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            default=str,
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def read(evaluation_id):
    path = edir(evaluation_id) / 'status.json'

    if not path.exists():
        raise FileNotFoundError(evaluation_id)

    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()

    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8192), b''):
            digest.update(block)

    return digest.hexdigest()


def device(value):
    if value == 'auto':
        try:
            import torch
            return '0' if torch.cuda.is_available() else 'cpu'
        except Exception:
            return 'cpu'

    return value


def list_challengers():
    api = HfApi(token=settings.hf_token)

    paths = api.list_repo_files(
        settings.model_repo,
        repo_type='model',
    )

    prefix = settings.challengers_prefix.rstrip('/') + '/'

    ids = sorted(
        {
            path[len(prefix):].split('/')[0]
            for path in paths
            if (
                path.startswith(prefix)
                and '/weights/best.pt' in path
            )
        },
        reverse=True,
    )

    return [{'run_id': run_id} for run_id in ids]


def list_releases():
    api = HfApi(token=settings.hf_token)

    paths = api.list_repo_files(
        settings.dataset_repo,
        repo_type='dataset',
    )

    prefix = settings.releases_prefix.rstrip('/') + '/'

    ids = sorted(
        {
            path[len(prefix):].split('/')[0]
            for path in paths
            if (
                path.startswith(prefix)
                and path.endswith('/dataset.yaml')
            )
        },
        reverse=True,
    )

    return [{'release_id': release_id} for release_id in ids]


def _metric_value(metrics, *names):
    for name in names:
        value = metrics.get(name)

        if value is not None:
            return float(value)

    return None


def _parse_results(csv_path):
    import csv

    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    if not rows:
        raise RuntimeError(
            'Ultralytics produced no validation metrics.'
        )

    row = rows[-1]

    return {
        key.strip(): float(value)
        for key, value in row.items()
        if (
            value not in ('', None)
            and key.strip() != 'epoch'
        )
    }


def _read_log_lines(path, limit):
    if not path.is_file():
        return []

    return path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()[-limit:]


def _log_tail(path, limit=80):
    return "\n".join(_read_log_lines(path, limit))


def _append_commentary(root, message):
    """
    Append a timestamped high-level event to evaluation.log.

    This log describes orchestration rather than duplicating every line of
    Ultralytics output.
    """
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / COMMENTARY_LOG_NAME

    timestamp = datetime.now(
        timezone.utc
    ).strftime('%Y-%m-%d %H:%M:%S UTC')

    with log_path.open(
        "a",
        encoding="utf-8",
        buffering=1,
    ) as handle:
        handle.write(f"[{timestamp}] {message.rstrip()}\n")
        handle.flush()


def _update_state(evaluation_id, state, message=None, **values):
    """
    Atomically update status.json and optionally append commentary.
    """
    root = edir(evaluation_id)
    current = read(evaluation_id)

    current['state'] = state
    current.update(values)

    if message is not None:
        current['message'] = message
        _append_commentary(root, message)

    current['updated_utc'] = utc()

    atomic(root / 'status.json', current)

    return current


def _distribution_version(name):
    try:
        return metadata.version(name)

    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"

    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}"


def _runtime_environment():
    """
    Capture both the modules imported at runtime and the Python
    distributions installed in the environment.

    Recording both is important for packages such as OpenCV because several
    distributions can provide the same cv2 namespace.
    """
    import cv2
    import huggingface_hub
    import numpy
    import torch
    import ultralytics

    environment = {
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
        "cuda_available": bool(
            torch.cuda.is_available()
        ),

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

        "opencv_python_distribution":
            _distribution_version("opencv-python"),

        "opencv_python_headless_distribution":
            _distribution_version("opencv-python-headless"),

        "opencv_contrib_python_distribution":
            _distribution_version("opencv-contrib-python"),

        "opencv_contrib_python_headless_distribution":
            _distribution_version(
                "opencv-contrib-python-headless"
            ),

        "ultralytics_distribution":
            _distribution_version("ultralytics"),

        "torch_distribution":
            _distribution_version("torch"),

        "numpy_distribution":
            _distribution_version("numpy"),

        "huggingface_hub_distribution":
            _distribution_version("huggingface-hub"),
    }

    if torch.cuda.is_available():
        try:
            environment["cuda_device_count"] = (
                torch.cuda.device_count()
            )
            environment["cuda_device_name"] = (
                torch.cuda.get_device_name(0)
            )

        except Exception as exc:
            environment["cuda_device_error"] = (
                f"{type(exc).__name__}: {exc}"
            )

    return environment


def _validate_runtime_environment(environment):
    """
    Fail early if more than one OpenCV distribution supplies cv2.

    Do not enforce CPU versus GPU here. CPU is a valid functional-test
    environment for this evaluator.
    """
    distributions = {
        "opencv-python":
            environment["opencv_python_distribution"],

        "opencv-python-headless":
            environment["opencv_python_headless_distribution"],

        "opencv-contrib-python":
            environment["opencv_contrib_python_distribution"],

        "opencv-contrib-python-headless":
            environment[
                "opencv_contrib_python_headless_distribution"
            ],
    }

    installed = {
        name: version
        for name, version in distributions.items()
        if (
            version != "NOT INSTALLED"
            and not str(version).startswith("ERROR:")
        )
    }

    if len(installed) != 1:
        packages = ", ".join(
            f"{name}=={version}"
            for name, version in installed.items()
        ) or "none"

        raise RuntimeError(
            "Expected exactly one OpenCV distribution, "
            f"but found: {packages}"
        )


def _write_runtime_environment(log_output, environment):
    log_output.write("\n")
    log_output.write("=" * 72 + "\n")
    log_output.write("VALIDATION RUNTIME ENVIRONMENT\n")
    log_output.write("=" * 72 + "\n")

    for key, value in environment.items():
        log_output.write(f"{key}: {value}\n")

    log_output.write("=" * 72 + "\n\n")


class _LiveLogWriter:
    """
    A file-like stdout/stderr target that writes immediately to disk.

    Ultralytics writes to this object through redirect_stdout and
    redirect_stderr. The evaluator status endpoint can therefore read the
    growing logfile while validation is still running.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.handle = self.path.open(
            "w",
            encoding="utf-8",
            buffering=1,
        )

    @property
    def closed(self):
        return self.handle.closed

    def write(self, value):
        if value is None:
            return 0

        text = str(value)

        if text:
            self.handle.write(text)
            self.handle.flush()

        return len(text)

    def flush(self):
        if not self.handle.closed:
            self.handle.flush()

    def close(self):
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()

    def isatty(self):
        return False

    def writable(self):
        return True

    @property
    def encoding(self):
        return "utf-8"


def _run_validation(
    model,
    data_yaml,
    out_dir,
    imgsz,
    batch,
    dev,
):
    import contextlib

    from ultralytics import YOLO

    out_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = out_dir.parent / f"{out_dir.name}.log"
    live_log = _LiveLogWriter(log_path)

    try:
        with (
            contextlib.redirect_stdout(live_log),
            contextlib.redirect_stderr(live_log),
        ):
            runtime_environment = _runtime_environment()

            _write_runtime_environment(
                live_log,
                runtime_environment,
            )

            _validate_runtime_environment(
                runtime_environment
            )

            live_log.write("VALIDATION PARAMETERS\n")
            live_log.write("-" * 72 + "\n")
            live_log.write(f"model: {model}\n")
            live_log.write(f"data_yaml: {data_yaml}\n")
            live_log.write(
                f"output_directory: {out_dir}\n"
            )
            live_log.write(f"imgsz: {imgsz}\n")
            live_log.write(f"batch: {batch}\n")
            live_log.write(f"device: {dev}\n")
            live_log.write("-" * 72 + "\n\n")
            live_log.flush()

            model_instance = YOLO(
                str(model),
                task="segment",
            )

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
        live_log.write(
            "\n--- exception traceback ---\n"
        )
        live_log.write(traceback.format_exc())
        live_log.flush()

        tail = _log_tail(log_path)

        raise RuntimeError(
            f"Validation failed for {model}; "
            f"see {log_path}\n"
            f"--- validation log tail ---\n"
            f"{tail}"
        ) from exc

    finally:
        live_log.close()

    try:
        return _parse_results(
            out_dir / "results.csv"
        )

    except Exception as exc:
        tail = _log_tail(log_path)

        raise RuntimeError(
            "Validation completed without readable "
            f"results at {out_dir / 'results.csv'}; "
            f"see {log_path}\n"
            f"--- validation log tail ---\n"
            f"{tail}"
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


def _gate(incumbent, challenger, policy):
    delta = {
        key: (
            challenger[key] - incumbent[key]
            if (
                challenger.get(key) is not None
                and incumbent.get(key) is not None
            )
            else None
        )
        for key in incumbent
    }

    checks = {
        'map50_delta': (
            delta['map50'] is not None
            and delta['map50']
            >= policy['minimum_map50_delta']
        ),

        'map50_95_delta': (
            delta['map50_95'] is not None
            and delta['map50_95']
            >= policy['minimum_map50_95_delta']
        ),

        'recall_non_regression': (
            delta['recall'] is not None
            and delta['recall']
            >= -policy['maximum_recall_drop']
        ),

        'precision_non_regression': (
            delta['precision'] is not None
            and delta['precision']
            >= -policy['maximum_precision_drop']
        ),
    }

    return {
        'recommendation': (
            'eligible_for_adoption'
            if all(checks.values())
            else 'do_not_adopt'
        ),
        'checks': checks,
        'delta': delta,
    }


def _upload(evaluation_id, status_value):
    api = HfApi(token=settings.hf_token)
    root = edir(evaluation_id)
    destination = (
        f'{settings.evaluations_prefix}/'
        f'{evaluation_id}'
    )

    operations = []

    for path in root.rglob('*'):
        if (
            path.is_file()
            and path.name != 'status.json'
        ):
            operations.append(
                CommitOperationAdd(
                    path_in_repo=(
                        f'{destination}/'
                        f'{path.relative_to(root)}'
                    ),
                    path_or_fileobj=str(path),
                )
            )

    report = json.dumps(
        status_value,
        indent=2,
        sort_keys=True,
    ).encode()

    operations.append(
        CommitOperationAdd(
            path_in_repo=(
                f'{destination}/'
                'evaluation_report.json'
            ),
            path_or_fileobj=report,
        )
    )

    commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type='model',
        operations=operations,
        commit_message=(
            f'model evaluation: {evaluation_id}'
        ),
    )

    return commit.oid


def _worker(evaluation_id):
    root = edir(evaluation_id)

    _update_state(
        evaluation_id,
        'preparing',
        'Evaluation worker started.',
        started_utc=utc(),
    )

    try:
        status_value = read(evaluation_id)

        _update_state(
            evaluation_id,
            'downloading_release',
            (
                "Downloading immutable dataset release "
                f"{status_value['release_id']}."
            ),
            evaluation_phase='preparing',
        )

        dataset_root = root / 'dataset'

        release = (
            Path(
                snapshot_download(
                    repo_id=settings.dataset_repo,
                    repo_type='dataset',
                    revision=settings.dataset_revision,
                    allow_patterns=[
                        f"{settings.releases_prefix}/"
                        f"{status_value['release_id']}/**"
                    ],
                    local_dir=str(dataset_root),
                    token=settings.hf_token,
                )
            )
            / settings.releases_prefix
            / status_value['release_id']
        )

        data_yaml = release / 'dataset.yaml'

        if not data_yaml.is_file():
            raise RuntimeError(
                'Selected release has no dataset.yaml.'
            )

        _append_commentary(
            root,
            (
                "Dataset release ready: "
                f"{data_yaml}"
            ),
        )

        _update_state(
            evaluation_id,
            'downloading_challenger',
            (
                "Downloading challenger checkpoint "
                f"{status_value['challenger_run_id']}."
            ),
            evaluation_phase='preparing',
        )

        challenger = root / 'challenger.pt'

        remote_path = (
            f"{settings.challengers_prefix}/"
            f"{status_value['challenger_run_id']}/"
            "weights/best.pt"
        )

        downloaded = Path(
            hf_hub_download(
                settings.model_repo,
                remote_path,
                repo_type='model',
                token=settings.hf_token,
                local_dir=str(root),
                force_download=True,
            )
        )

        downloaded.replace(challenger)

        _append_commentary(
            root,
            (
                "Challenger checkpoint ready. "
                f"SHA-256: {sha(challenger)}"
            ),
        )

        incumbent = Path(
            settings.incumbent_path
        )

        if not incumbent.is_file():
            raise RuntimeError(
                f'Incumbent not found: {incumbent}'
            )

        _append_commentary(
            root,
            (
                "Frozen incumbent located. "
                f"SHA-256: {sha(incumbent)}"
            ),
        )

        status_value = read(evaluation_id)

        _update_state(
            evaluation_id,
            'validating_incumbent',
            (
                "Starting validation of the frozen "
                f"incumbent on {status_value['device']}."
            ),
            evaluation_phase='incumbent',
            active_log='incumbent_eval.log',
        )

        incumbent_raw = _run_validation(
            incumbent,
            data_yaml,
            root / 'incumbent_eval',
            status_value['imgsz'],
            status_value['batch'],
            status_value['device'],
        )

        incumbent_metrics = _summary(
            incumbent_raw
        )

        status_value = read(evaluation_id)

        status_value['incumbent'] = {
            'path': str(incumbent),
            'sha256': sha(incumbent),
            'metrics': incumbent_metrics,
        }

        status_value['state'] = (
            'incumbent_completed'
        )
        status_value['message'] = (
            "Incumbent validation completed."
        )
        status_value['updated_utc'] = utc()

        atomic(
            root / 'status.json',
            status_value,
        )

        _append_commentary(
            root,
            (
                "Incumbent validation completed: "
                f"precision={incumbent_metrics['precision']}, "
                f"recall={incumbent_metrics['recall']}, "
                f"mAP50={incumbent_metrics['map50']}, "
                f"mAP50-95={incumbent_metrics['map50_95']}."
            ),
        )

        _update_state(
            evaluation_id,
            'validating_challenger',
            (
                "Starting validation of the challenger "
                "using the same dataset and parameters."
            ),
            evaluation_phase='challenger',
            active_log='challenger_eval.log',
        )

        challenger_raw = _run_validation(
            challenger,
            data_yaml,
            root / 'challenger_eval',
            status_value['imgsz'],
            status_value['batch'],
            status_value['device'],
        )

        challenger_metrics = _summary(
            challenger_raw
        )

        _append_commentary(
            root,
            (
                "Challenger validation completed: "
                f"precision={challenger_metrics['precision']}, "
                f"recall={challenger_metrics['recall']}, "
                f"mAP50={challenger_metrics['map50']}, "
                f"mAP50-95={challenger_metrics['map50_95']}."
            ),
        )

        gate = _gate(
            incumbent_metrics,
            challenger_metrics,
            status_value['policy'],
        )

        _append_commentary(
            root,
            (
                "Promotion gate calculated: "
                f"{gate['recommendation']}."
            ),
        )

        status_value = read(evaluation_id)

        status_value.update(
            state='uploading',
            message=(
                "Validation completed. Preserving "
                "evaluation evidence."
            ),
            evaluation_phase='uploading',
            active_log='challenger_eval.log',
            incumbent={
                'path': str(incumbent),
                'sha256': sha(incumbent),
                'metrics': incumbent_metrics,
            },
            challenger={
                'run_id':
                    status_value['challenger_run_id'],
                'sha256': sha(challenger),
                'metrics': challenger_metrics,
            },
            gate=gate,
            human_decision='pending',
            promotion_status='not_promoted',
            updated_utc=utc(),
        )

        atomic(
            root / 'status.json',
            status_value,
        )

        _append_commentary(
            root,
            "Uploading evaluation artefacts and report.",
        )

        status_value['model_commit_oid'] = _upload(
            evaluation_id,
            status_value,
        )

        status_value.update(
            state='completed',
            message=(
                "Evaluation and evidence upload completed."
            ),
            evaluation_phase='completed',
            active_log='challenger_eval.log',
            finished_utc=utc(),
            updated_utc=utc(),
        )

        atomic(
            root / 'status.json',
            status_value,
        )

        _append_commentary(
            root,
            (
                "Evaluation completed. Evidence commit: "
                f"{status_value['model_commit_oid']}."
            ),
        )

    except Exception as exc:
        _append_commentary(
            root,
            (
                "Evaluation failed: "
                f"{type(exc).__name__}: {exc}"
            ),
        )

        status_value = read(evaluation_id)

        status_value.update(
            state='failed',
            message='Evaluation failed.',
            finished_utc=utc(),
            updated_utc=utc(),
            error=str(exc),
            promotion_status='not_promoted',
        )

        atomic(
            root / 'status.json',
            status_value,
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
        "eval-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-"
        f"{uuid.uuid4().hex[:8]}"
    )

    root = edir(evaluation_id)
    root.mkdir(parents=True)

    status_value = {
        'evaluation_id': evaluation_id,
        'state': 'queued',
        'message': 'Evaluation queued.',
        'evaluation_phase': 'queued',
        'active_log': None,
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

    atomic(
        root / 'status.json',
        status_value,
    )

    _append_commentary(
        root,
        (
            "Evaluation queued. "
            f"Release={status_value['release_id']}; "
            f"challenger={status_value['challenger_run_id']}; "
            f"device={status_value['device']}; "
            f"imgsz={imgsz}; batch={batch}."
        ),
    )

    thread = threading.Thread(
        target=_worker,
        args=(evaluation_id,),
        daemon=True,
    )

    with LOCK:
        PROCS[evaluation_id] = thread

    thread.start()

    return status_value


def status(evaluation_id):
    """
    Return status plus live commentary and the currently relevant
    Ultralytics log.

    The browser can poll this existing endpoint without a new route.
    """
    status_value = read(evaluation_id)
    root = edir(evaluation_id)

    commentary_path = root / COMMENTARY_LOG_NAME

    active_log_name = status_value.get(
        'active_log'
    )

    if not active_log_name:
        if (root / 'challenger_eval.log').exists():
            active_log_name = 'challenger_eval.log'

        elif (root / 'incumbent_eval.log').exists():
            active_log_name = 'incumbent_eval.log'

    detail_path = (
        root / active_log_name
        if active_log_name
        else None
    )

    status_value['commentary_tail'] = (
        _read_log_lines(
            commentary_path,
            COMMENTARY_TAIL_LINES,
        )
    )

    status_value['log_tail'] = (
        _read_log_lines(
            detail_path,
            DETAIL_TAIL_LINES,
        )
        if detail_path is not None
        else []
    )

    status_value['active_log'] = (
        active_log_name
    )

    status_value['available_logs'] = [
        name
        for name in (
            COMMENTARY_LOG_NAME,
            'incumbent_eval.log',
            'challenger_eval.log',
        )
        if (root / name).exists()
    ]

    return status_value


def decide(
    evaluation_id,
    decision,
    note,
):
    status_value = read(evaluation_id)

    if status_value.get('state') != 'completed':
        raise RuntimeError(
            'Evaluation must complete before '
            'a decision is recorded.'
        )

    if not str(note or '').strip():
        raise ValueError(
            'A decision rationale is required.'
        )

    status_value.update(
        human_decision=decision,
        decision_note=note,
        decision_utc=utc(),
        promotion_status=(
            'approved_for_promotion'
            if decision == 'adopt'
            else 'not_promoted'
        ),
        updated_utc=utc(),
    )

    atomic(
        edir(evaluation_id) / 'status.json',
        status_value,
    )

    _append_commentary(
        edir(evaluation_id),
        (
            f"Human decision recorded: {decision}. "
            f"Rationale: {note}"
        ),
    )

    api = HfApi(token=settings.hf_token)

    destination = (
        f'{settings.evaluations_prefix}/'
        f'{evaluation_id}/decision.json'
    )

    commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type='model',
        operations=[
            CommitOperationAdd(
                path_in_repo=destination,
                path_or_fileobj=json.dumps(
                    {
                        'evaluation_id': evaluation_id,
                        'decision': decision,
                        'note': note,
                        'utc':
                            status_value['decision_utc'],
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

    status_value[
        'decision_commit_oid'
    ] = commit.oid

    atomic(
        edir(evaluation_id) / 'status.json',
        status_value,
    )

    return status(evaluation_id)