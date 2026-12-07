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
from typing import Any

from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    hf_hub_download,
    snapshot_download,
)

from .config import settings


ROOT = Path(settings.work_root)

ID = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$"
)

PROCS: dict[str, threading.Thread] = {}
LOCK = threading.Lock()

COMMENTARY_LOG_NAME = "evaluation.log"
COMMENTARY_TAIL_LINES = 80
DETAIL_TAIL_LINES = 120


# ============================================================================
# Basic helpers
# ============================================================================


def utc() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def safe(
    value: Any,
    name: str,
) -> str:
    if not ID.fullmatch(str(value or "")):
        raise ValueError(
            f"Invalid {name}."
        )

    return str(value)


def edir(
    evaluation_id: str,
) -> Path:
    return (
        ROOT
        / safe(
            evaluation_id,
            "evaluation ID",
        )
    )


def atomic(
    path: Path,
    value: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        ".tmp"
    )

    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            default=str,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def read(
    evaluation_id: str,
) -> dict[str, Any]:
    path = (
        edir(evaluation_id)
        / "status.json"
    )

    if not path.exists():
        raise FileNotFoundError(
            evaluation_id
        )

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def sha(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(8192),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def device(
    value: str,
) -> str:
    if value == "auto":
        try:
            import torch

            return (
                "0"
                if torch.cuda.is_available()
                else "cpu"
            )

        except Exception:
            return "cpu"

    return value


# ============================================================================
# Hugging Face listings
# ============================================================================


def list_challengers() -> list[dict[str, str]]:
    api = HfApi(
        token=settings.hf_token
    )

    paths = api.list_repo_files(
        settings.model_repo,
        repo_type="model",
    )

    prefix = (
        settings.challengers_prefix.rstrip("/")
        + "/"
    )

    ids = sorted(
        {
            path[len(prefix):].split("/")[0]
            for path in paths
            if (
                path.startswith(prefix)
                and path.endswith(
                    "/weights/best.pt"
                )
            )
        },
        reverse=True,
    )

    return [
        {"run_id": run_id}
        for run_id in ids
    ]


def list_releases() -> list[dict[str, str]]:
    api = HfApi(
        token=settings.hf_token
    )

    paths = api.list_repo_files(
        settings.dataset_repo,
        repo_type="dataset",
    )

    prefix = (
        settings.releases_prefix.rstrip("/")
        + "/"
    )

    ids = sorted(
        {
            path[len(prefix):].split("/")[0]
            for path in paths
            if (
                path.startswith(prefix)
                and path.endswith(
                    "/dataset.yaml"
                )
            )
        },
        reverse=True,
    )

    return [
        {"release_id": release_id}
        for release_id in ids
    ]


# ============================================================================
# Logging
# ============================================================================


def _read_log_lines(
    path: Path,
    limit: int,
) -> list[str]:
    if not path.is_file():
        return []

    return path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()[-limit:]


def _log_tail(
    path: Path,
    limit: int = 80,
) -> str:
    return "\n".join(
        _read_log_lines(
            path,
            limit,
        )
    )


def _append_commentary(
    root: Path,
    message: str,
) -> None:
    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        root
        / COMMENTARY_LOG_NAME
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )

    with log_path.open(
        "a",
        encoding="utf-8",
        buffering=1,
    ) as handle:
        handle.write(
            f"[{timestamp}] "
            f"{message.rstrip()}\n"
        )

        handle.flush()


def _append_detail(
    path: Path,
    message: str,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
        buffering=1,
    ) as handle:
        handle.write(message)

        if (
            message
            and not message.endswith("\n")
        ):
            handle.write("\n")

        handle.flush()


def _update_state(
    evaluation_id: str,
    state: str,
    message: str | None = None,
    **values: Any,
) -> dict[str, Any]:
    root = edir(evaluation_id)
    current = read(evaluation_id)

    current["state"] = state
    current.update(values)

    if message is not None:
        current["message"] = message

        _append_commentary(
            root,
            message,
        )

    current["updated_utc"] = utc()

    atomic(
        root / "status.json",
        current,
    )

    return current


class _LiveLogWriter:
    """
    A file-like stdout/stderr target that flushes every write.

    Ultralytics writes into this object through redirect_stdout and
    redirect_stderr. The status endpoint can therefore read the logfile
    while validation is still running.
    """

    def __init__(
        self,
        path: Path,
    ) -> None:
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
    def closed(self) -> bool:
        return self.handle.closed

    @property
    def encoding(self) -> str:
        return "utf-8"

    def write(
        self,
        value: Any,
    ) -> int:
        if value is None:
            return 0

        text = str(value)

        if text:
            self.handle.write(text)
            self.handle.flush()

        return len(text)

    def flush(self) -> None:
        if not self.handle.closed:
            self.handle.flush()

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True


# ============================================================================
# Runtime identity
# ============================================================================


def _distribution_version(
    name: str,
) -> str:
    try:
        return metadata.version(name)

    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"

    except Exception as exc:
        return (
            f"ERROR: "
            f"{type(exc).__name__}: "
            f"{exc}"
        )


def _runtime_environment() -> dict[str, Any]:
    import cv2
    import huggingface_hub
    import numpy
    import torch
    import ultralytics

    environment: dict[str, Any] = {
        "python_version":
            sys.version.replace(
                "\n",
                " ",
            ),

        "python_executable":
            sys.executable,

        "platform":
            platform.platform(),

        "ultralytics_version":
            getattr(
                ultralytics,
                "__version__",
                "UNKNOWN",
            ),

        "ultralytics_path":
            getattr(
                ultralytics,
                "__file__",
                "UNKNOWN",
            ),

        "torch_version":
            getattr(
                torch,
                "__version__",
                "UNKNOWN",
            ),

        "torch_path":
            getattr(
                torch,
                "__file__",
                "UNKNOWN",
            ),

        "torch_cuda_version":
            getattr(
                torch.version,
                "cuda",
                None,
            ),

        "cuda_available":
            bool(
                torch.cuda.is_available()
            ),

        "opencv_runtime_version":
            getattr(
                cv2,
                "__version__",
                "UNKNOWN",
            ),

        "opencv_runtime_path":
            getattr(
                cv2,
                "__file__",
                "UNKNOWN",
            ),

        "numpy_version":
            getattr(
                numpy,
                "__version__",
                "UNKNOWN",
            ),

        "numpy_path":
            getattr(
                numpy,
                "__file__",
                "UNKNOWN",
            ),

        "huggingface_hub_version":
            getattr(
                huggingface_hub,
                "__version__",
                "UNKNOWN",
            ),

        "opencv_python_distribution":
            _distribution_version(
                "opencv-python"
            ),

        "opencv_python_headless_distribution":
            _distribution_version(
                "opencv-python-headless"
            ),

        "opencv_contrib_python_distribution":
            _distribution_version(
                "opencv-contrib-python"
            ),

        "opencv_contrib_python_headless_distribution":
            _distribution_version(
                "opencv-contrib-python-headless"
            ),

        "ultralytics_distribution":
            _distribution_version(
                "ultralytics"
            ),

        "torch_distribution":
            _distribution_version(
                "torch"
            ),

        "numpy_distribution":
            _distribution_version(
                "numpy"
            ),

        "huggingface_hub_distribution":
            _distribution_version(
                "huggingface-hub"
            ),
    }

    if torch.cuda.is_available():
        try:
            environment[
                "cuda_device_count"
            ] = torch.cuda.device_count()

            environment[
                "cuda_device_name"
            ] = torch.cuda.get_device_name(0)

        except Exception as exc:
            environment[
                "cuda_device_error"
            ] = (
                f"{type(exc).__name__}: "
                f"{exc}"
            )

    return environment


def _validate_runtime_environment(
    environment: dict[str, Any],
) -> None:
    """
    Fail if zero or multiple OpenCV distributions provide cv2.

    CPU is permitted because it is useful for basic evaluator testing.
    """

    distributions = {
        "opencv-python":
            environment[
                "opencv_python_distribution"
            ],

        "opencv-python-headless":
            environment[
                "opencv_python_headless_distribution"
            ],

        "opencv-contrib-python":
            environment[
                "opencv_contrib_python_distribution"
            ],

        "opencv-contrib-python-headless":
            environment[
                "opencv_contrib_python_headless_distribution"
            ],
    }

    installed = {
        name: version
        for name, version
        in distributions.items()
        if (
            version != "NOT INSTALLED"
            and not str(version).startswith(
                "ERROR:"
            )
        )
    }

    if len(installed) != 1:
        packages = (
            ", ".join(
                f"{name}=={version}"
                for name, version
                in installed.items()
            )
            or "none"
        )

        raise RuntimeError(
            "Expected exactly one OpenCV "
            "distribution, but found: "
            f"{packages}"
        )


def _write_runtime_environment(
    output: _LiveLogWriter,
    environment: dict[str, Any],
) -> None:
    output.write("\n")
    output.write("=" * 72 + "\n")
    output.write(
        "VALIDATION RUNTIME ENVIRONMENT\n"
    )
    output.write("=" * 72 + "\n")

    for key, value in environment.items():
        output.write(
            f"{key}: {value}\n"
        )

    output.write("=" * 72 + "\n\n")


# ============================================================================
# Validation metric extraction
# ============================================================================


def _numeric_metrics(
    metrics: Any,
) -> dict[str, float]:
    """
    Convert an Ultralytics results_dict-like mapping into ordinary floats.
    """

    if not isinstance(metrics, dict):
        raise RuntimeError(
            "Ultralytics validation result "
            "does not expose a dictionary of metrics."
        )

    output: dict[str, float] = {}

    for key, value in metrics.items():
        try:
            output[
                str(key).strip()
            ] = float(value)

        except (
            TypeError,
            ValueError,
        ):
            continue

    if not output:
        raise RuntimeError(
            "The Ultralytics metrics dictionary "
            "contained no numeric metrics."
        )

    return output


def _extract_validation_metrics(
    results: Any,
) -> dict[str, float]:
    """
    Extract metrics from the object returned by YOLO.val().

    Current Ultralytics validation normally returns a DetMetrics or
    SegmentMetrics object exposing results_dict. Some releases may return
    a one-element list or tuple, so that form is accepted as well.
    """

    candidate = results

    if isinstance(
        candidate,
        (list, tuple),
    ):
        if len(candidate) != 1:
            raise RuntimeError(
                "Ultralytics returned an unexpected "
                "validation result collection with "
                f"{len(candidate)} entries."
            )

        candidate = candidate[0]

    results_dict = getattr(
        candidate,
        "results_dict",
        None,
    )

    if isinstance(
        results_dict,
        dict,
    ):
        return _numeric_metrics(
            results_dict
        )

    if isinstance(
        candidate,
        dict,
    ):
        return _numeric_metrics(
            candidate
        )

    raise RuntimeError(
        "Ultralytics validation completed, but its "
        "returned result exposes no readable "
        "'results_dict'. "
        f"Returned type: "
        f"{type(candidate).__module__}."
        f"{type(candidate).__name__}"
    )


def _metric_value(
    metrics: dict[str, float],
    *names: str,
) -> float | None:
    for name in names:
        value = metrics.get(name)

        if value is not None:
            return float(value)

    return None


def _summary(
    metrics: dict[str, float],
) -> dict[str, float]:
    summary = {
        "precision": _metric_value(
            metrics,
            "metrics/precision(M)",
            "metrics/precision(B)",
        ),

        "recall": _metric_value(
            metrics,
            "metrics/recall(M)",
            "metrics/recall(B)",
        ),

        "map50": _metric_value(
            metrics,
            "metrics/mAP50(M)",
            "metrics/mAP50(B)",
        ),

        "map50_95": _metric_value(
            metrics,
            "metrics/mAP50-95(M)",
            "metrics/mAP50-95(B)",
        ),
    }

    missing = [
        key
        for key, value
        in summary.items()
        if value is None
    ]

    if missing:
        available = ", ".join(
            sorted(metrics)
        )

        raise RuntimeError(
            "Validation returned no usable "
            f"{', '.join(missing)} metric(s). "
            "Available metric keys were: "
            f"{available}"
        )

    return {
        key: float(value)
        for key, value
        in summary.items()
    }


# ============================================================================
# Model validation
# ============================================================================


def _run_validation(
    model: Path,
    data_yaml: Path,
    out_dir: Path,
    imgsz: int,
    batch: int,
    dev: str,
) -> dict[str, float]:
    """
    Run one Ultralytics validation and return its numeric metrics.

    The returned object from YOLO.val() is authoritative. Validation is not
    expected to produce a training-style results.csv.
    """

    import contextlib

    from ultralytics import YOLO

    out_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = (
        out_dir.parent
        / f"{out_dir.name}.log"
    )

    live_log = _LiveLogWriter(
        log_path
    )

    results = None

    try:
        with (
            contextlib.redirect_stdout(
                live_log
            ),
            contextlib.redirect_stderr(
                live_log
            ),
        ):
            runtime_environment = (
                _runtime_environment()
            )

            _write_runtime_environment(
                live_log,
                runtime_environment,
            )

            _validate_runtime_environment(
                runtime_environment
            )

            live_log.write(
                "VALIDATION PARAMETERS\n"
            )

            live_log.write(
                "-" * 72 + "\n"
            )

            live_log.write(
                f"model: {model}\n"
            )

            live_log.write(
                f"data_yaml: {data_yaml}\n"
            )

            live_log.write(
                f"output_directory: "
                f"{out_dir}\n"
            )

            live_log.write(
                f"imgsz: {imgsz}\n"
            )

            live_log.write(
                f"batch: {batch}\n"
            )

            live_log.write(
                f"device: {dev}\n"
            )

            live_log.write(
                "-" * 72 + "\n\n"
            )

            live_log.flush()

            model_instance = YOLO(
                str(model),
                task="segment",
            )

            # Keep the returned metrics object.
            results = model_instance.val(
                data=str(data_yaml),
                imgsz=imgsz,
                batch=batch,
                device=dev,
                project=str(
                    out_dir.parent
                ),
                name=out_dir.name,
                exist_ok=False,
                plots=False,
                save_json=False,
                verbose=True,
            )

            live_log.write("\n")
            live_log.write(
                "=" * 72 + "\n"
            )

            live_log.write(
                "ULTRALYTICS VALIDATION "
                "RETURNED SUCCESSFULLY\n"
            )

            live_log.write(
                "=" * 72 + "\n"
            )

            live_log.write(
                "result_type: "
                f"{type(results).__module__}."
                f"{type(results).__name__}\n"
            )

            live_log.flush()

    except Exception as exc:
        live_log.write(
            "\n--- validation exception "
            "traceback ---\n"
        )

        live_log.write(
            traceback.format_exc()
        )

        live_log.flush()

        tail = _log_tail(
            log_path
        )

        raise RuntimeError(
            f"Validation failed for {model}; "
            f"see {log_path}\n"
            "--- validation log tail ---\n"
            f"{tail}"
        ) from exc

    finally:
        live_log.close()

    try:
        metrics = (
            _extract_validation_metrics(
                results
            )
        )

        _append_detail(
            log_path,
            "\n"
            + "=" * 72
            + "\n"
            + "PARSED VALIDATION METRICS\n"
            + "=" * 72
            + "\n",
        )

        for key, value in sorted(
            metrics.items()
        ):
            _append_detail(
                log_path,
                f"{key}: {value}",
            )

        summary = _summary(
            metrics
        )

        _append_detail(
            log_path,
            "\n"
            + "=" * 72
            + "\n"
            + "METRICS REQUIRED BY "
            + "THE EVALUATOR\n"
            + "=" * 72,
        )

        for key, value in summary.items():
            _append_detail(
                log_path,
                f"{key}: {value}",
            )

        _append_detail(
            log_path,
            "\nValidation result processing "
            "completed successfully.",
        )

        return metrics

    except Exception as exc:
        _append_detail(
            log_path,
            "\n--- post-validation result "
            "processing failure ---",
        )

        _append_detail(
            log_path,
            traceback.format_exc(),
        )

        tail = _log_tail(
            log_path
        )

        raise RuntimeError(
            "Ultralytics validation completed, "
            "but the evaluator could not read "
            f"its returned metrics for {model}; "
            f"see {log_path}\n"
            "--- validation log tail ---\n"
            f"{tail}"
        ) from exc


# ============================================================================
# Promotion gate
# ============================================================================


def _gate(
    incumbent: dict[str, float],
    challenger: dict[str, float],
    policy: dict[str, Any],
) -> dict[str, Any]:
    delta = {
        key: (
            challenger[key]
            - incumbent[key]
        )
        for key in incumbent
    }

    checks = {
        "map50_delta": (
            delta["map50"]
            >= float(
                policy[
                    "minimum_map50_delta"
                ]
            )
        ),

        "map50_95_delta": (
            delta["map50_95"]
            >= float(
                policy[
                    "minimum_map50_95_delta"
                ]
            )
        ),

        "recall_non_regression": (
            delta["recall"]
            >= -float(
                policy[
                    "maximum_recall_drop"
                ]
            )
        ),

        "precision_non_regression": (
            delta["precision"]
            >= -float(
                policy[
                    "maximum_precision_drop"
                ]
            )
        ),
    }

    return {
        "recommendation": (
            "eligible_for_adoption"
            if all(checks.values())
            else "do_not_adopt"
        ),

        "checks": checks,
        "delta": delta,
    }


# ============================================================================
# Evidence upload
# ============================================================================


def _upload(
    evaluation_id: str,
    status_value: dict[str, Any],
) -> str:
    api = HfApi(
        token=settings.hf_token
    )

    root = edir(
        evaluation_id
    )

    destination = (
        f"{settings.evaluations_prefix}/"
        f"{evaluation_id}"
    )

    operations = []

    # Explicit evidence allow-list.
    #
    # Do not recursively upload the complete evaluation workspace.
    # The workspace also contains downloaded datasets, the local
    # challenger checkpoint, Hugging Face cache metadata and other
    # temporary working files.

    evidence_files = [
        root / "evaluation.log",
        root / "incumbent_eval.log",
        root / "challenger_eval.log",
    ]

    # Curated Ultralytics validation artefacts.
    ultralytics_files = (
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "BoxF1_curve.png",
        "BoxPR_curve.png",
        "BoxP_curve.png",
        "BoxR_curve.png",
        "MaskF1_curve.png",
        "MaskPR_curve.png",
        "MaskP_curve.png",
        "MaskR_curve.png",
    )

    for evaluation_name in (
        "incumbent_eval",
        "challenger_eval",
    ):
        evaluation_dir = (
            root / evaluation_name
        )

        if not evaluation_dir.is_dir():
            continue

        for filename in ultralytics_files:
            candidate = (
                evaluation_dir
                / filename
            )

            if candidate.is_file():
                evidence_files.append(
                    candidate
                )

    # Add the selected evidence files only.
    seen = set()

    for path in evidence_files:
        if not path.is_file():
            continue

        relative = path.relative_to(
            root
        ).as_posix()

        if relative in seen:
            continue

        # Defensive check. This should never be reached because
        # the upload list above is explicit.
        if ".cache" in Path(relative).parts:
            raise RuntimeError(
                "Internal error: attempted to upload "
                f"cache artefact: {relative}"
            )

        seen.add(relative)

        operations.append(
            CommitOperationAdd(
                path_in_repo=(
                    f"{destination}/"
                    f"{relative}"
                ),
                path_or_fileobj=str(path),
            )
        )

    # Add the structured evaluation report.
    report = json.dumps(
        status_value,
        indent=2,
        sort_keys=True,
        default=str,
    ).encode("utf-8")

    operations.append(
        CommitOperationAdd(
            path_in_repo=(
                f"{destination}/"
                "evaluation_report.json"
            ),
            path_or_fileobj=report,
        )
    )

    # Record exactly what is about to be uploaded.
    _append_commentary(
        root,
        (
            f"Prepared {len(operations)} "
            "evaluation evidence artefacts "
            "for upload."
        ),
    )

    for operation in operations:
        _append_commentary(
            root,
            (
                "Evidence artefact: "
                f"{operation.path_in_repo}"
            ),
        )

    # Commit the curated evidence package.
    commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type="model",
        operations=operations,
        commit_message=(
            "model evaluation: "
            f"{evaluation_id}"
        ),
    )

    _append_commentary(
        root,
        (
            "Evaluation evidence uploaded "
            "successfully. "
            f"Commit: {commit.oid}."
        ),
    )

    return commit.oid

# ============================================================================
# Background worker
# ============================================================================


def _worker(
    evaluation_id: str,
) -> None:
    root = edir(evaluation_id)

    _update_state(
        evaluation_id,
        "preparing",
        "Evaluation worker started.",
        started_utc=utc(),
    )

    try:
        status_value = read(
            evaluation_id
        )

        # ------------------------------------------------------------------
        # Dataset
        # ------------------------------------------------------------------

        _update_state(
            evaluation_id,
            "downloading_release",
            (
                "Downloading immutable dataset "
                f"release "
                f"{status_value['release_id']}."
            ),
            evaluation_phase="preparing",
            active_log=None,
        )

        dataset_root = (
            root / "dataset"
        )

        release = (
            Path(
                snapshot_download(
                    repo_id=(
                        settings.dataset_repo
                    ),
                    repo_type="dataset",
                    revision=(
                        settings.dataset_revision
                    ),
                    allow_patterns=[
                        (
                            f"{settings.releases_prefix}/"
                            f"{status_value['release_id']}/"
                            "**"
                        )
                    ],
                    local_dir=str(
                        dataset_root
                    ),
                    token=settings.hf_token,
                )
            )
            / settings.releases_prefix
            / status_value["release_id"]
        )

        data_yaml = (
            release / "dataset.yaml"
        )

        if not data_yaml.is_file():
            raise RuntimeError(
                "Selected release has no "
                "dataset.yaml."
            )

        _append_commentary(
            root,
            "Dataset release ready: "
            f"{data_yaml}",
        )

        # ------------------------------------------------------------------
        # Challenger
        # ------------------------------------------------------------------

        _update_state(
            evaluation_id,
            "downloading_challenger",
            (
                "Downloading challenger checkpoint "
                f"{status_value['challenger_run_id']}."
            ),
            evaluation_phase="preparing",
            active_log=None,
        )

        challenger = (
            root / "challenger.pt"
        )

        remote_path = (
            f"{settings.challengers_prefix}/"
            f"{status_value['challenger_run_id']}/"
            "weights/best.pt"
        )

        downloaded = Path(
            hf_hub_download(
                settings.model_repo,
                remote_path,
                repo_type="model",
                token=settings.hf_token,
                local_dir=str(root),
                force_download=True,
            )
        )

        downloaded.replace(
            challenger
        )

        challenger_sha = sha(
            challenger
        )

        _append_commentary(
            root,
            "Challenger checkpoint ready. "
            f"SHA-256: {challenger_sha}",
        )

        # ------------------------------------------------------------------
        # Incumbent
        # ------------------------------------------------------------------

        incumbent = Path(
            settings.incumbent_path
        )

        if not incumbent.is_file():
            raise RuntimeError(
                "Incumbent not found: "
                f"{incumbent}"
            )

        incumbent_sha = sha(
            incumbent
        )

        _append_commentary(
            root,
            "Frozen incumbent located. "
            f"SHA-256: {incumbent_sha}",
        )

        status_value = read(
            evaluation_id
        )

        # ------------------------------------------------------------------
        # Incumbent validation
        # ------------------------------------------------------------------

        _update_state(
            evaluation_id,
            "validating_incumbent",
            (
                "Starting validation of the "
                "frozen incumbent on "
                f"{status_value['device']}."
            ),
            evaluation_phase="incumbent",
            active_log=(
                "incumbent_eval.log"
            ),
        )

        incumbent_raw = _run_validation(
            model=incumbent,
            data_yaml=data_yaml,
            out_dir=(
                root / "incumbent_eval"
            ),
            imgsz=status_value["imgsz"],
            batch=status_value["batch"],
            dev=status_value["device"],
        )

        _append_commentary(
            root,
            (
                "Incumbent Ultralytics validation "
                "returned successfully. Reading "
                "aggregate metrics."
            ),
        )

        incumbent_metrics = _summary(
            incumbent_raw
        )

        _append_commentary(
            root,
            (
                "Incumbent metrics accepted: "
                f"precision="
                f"{incumbent_metrics['precision']:.6f}; "
                f"recall="
                f"{incumbent_metrics['recall']:.6f}; "
                f"mAP50="
                f"{incumbent_metrics['map50']:.6f}; "
                f"mAP50-95="
                f"{incumbent_metrics['map50_95']:.6f}."
            ),
        )

        status_value = read(
            evaluation_id
        )

        status_value["incumbent"] = {
            "path": str(incumbent),
            "sha256": incumbent_sha,
            "metrics": incumbent_metrics,
        }

        status_value[
            "state"
        ] = "incumbent_completed"

        status_value[
            "message"
        ] = (
            "Incumbent validation completed."
        )

        status_value[
            "updated_utc"
        ] = utc()

        atomic(
            root / "status.json",
            status_value,
        )

        # ------------------------------------------------------------------
        # Challenger validation
        # ------------------------------------------------------------------

        _update_state(
            evaluation_id,
            "validating_challenger",
            (
                "Incumbent validation passed. "
                "Starting challenger validation "
                "using the same release and "
                "parameters."
            ),
            evaluation_phase="challenger",
            active_log=(
                "challenger_eval.log"
            ),
        )

        status_value = read(
            evaluation_id
        )

        challenger_raw = _run_validation(
            model=challenger,
            data_yaml=data_yaml,
            out_dir=(
                root / "challenger_eval"
            ),
            imgsz=status_value["imgsz"],
            batch=status_value["batch"],
            dev=status_value["device"],
        )

        _append_commentary(
            root,
            (
                "Challenger Ultralytics validation "
                "returned successfully. Reading "
                "aggregate metrics."
            ),
        )

        challenger_metrics = _summary(
            challenger_raw
        )

        _append_commentary(
            root,
            (
                "Challenger metrics accepted: "
                f"precision="
                f"{challenger_metrics['precision']:.6f}; "
                f"recall="
                f"{challenger_metrics['recall']:.6f}; "
                f"mAP50="
                f"{challenger_metrics['map50']:.6f}; "
                f"mAP50-95="
                f"{challenger_metrics['map50_95']:.6f}."
            ),
        )

        # ------------------------------------------------------------------
        # Gate
        # ------------------------------------------------------------------

        status_value = read(
            evaluation_id
        )

        gate = _gate(
            incumbent_metrics,
            challenger_metrics,
            status_value["policy"],
        )

        _append_commentary(
            root,
            "Promotion gate calculated: "
            f"{gate['recommendation']}.",
        )

        # ------------------------------------------------------------------
        # Upload evidence
        # ------------------------------------------------------------------

        status_value = read(
            evaluation_id
        )

        status_value.update(
            state="uploading",
            message=(
                "Validation completed. Preserving "
                "evaluation evidence."
            ),
            evaluation_phase="uploading",
            active_log=(
                "challenger_eval.log"
            ),
            incumbent={
                "path": str(incumbent),
                "sha256": incumbent_sha,
                "metrics": incumbent_metrics,
            },
            challenger={
                "run_id": status_value[
                    "challenger_run_id"
                ],
                "sha256": challenger_sha,
                "metrics": challenger_metrics,
            },
            gate=gate,
            human_decision="pending",
            promotion_status="not_promoted",
            updated_utc=utc(),
        )

        atomic(
            root / "status.json",
            status_value,
        )

        _append_commentary(
            root,
            (
                "Uploading evaluation artefacts "
                "and report."
            ),
        )

        commit_oid = _upload(
            evaluation_id,
            status_value,
        )

        status_value = read(
            evaluation_id
        )

        status_value.update(
            state="completed",
            message=(
                "Evaluation and evidence upload "
                "completed."
            ),
            evaluation_phase="completed",
            active_log=(
                "challenger_eval.log"
            ),
            model_commit_oid=commit_oid,
            finished_utc=utc(),
            updated_utc=utc(),
        )

        atomic(
            root / "status.json",
            status_value,
        )

        _append_commentary(
            root,
            (
                "Evaluation completed. "
                "Evidence commit: "
                f"{commit_oid}."
            ),
        )

    except Exception as exc:
        error_text = (
            f"{type(exc).__name__}: {exc}"
        )

        _append_commentary(
            root,
            "Evaluation failed: "
            f"{error_text}",
        )

        _append_detail(
            root / COMMENTARY_LOG_NAME,
            "\n--- evaluation worker "
            "traceback ---",
        )

        _append_detail(
            root / COMMENTARY_LOG_NAME,
            traceback.format_exc(),
        )

        status_value = read(
            evaluation_id
        )

        status_value.update(
            state="failed",
            message="Evaluation failed.",
            finished_utc=utc(),
            updated_utc=utc(),
            error=str(exc),
            error_type=type(exc).__name__,
            promotion_status="not_promoted",
        )

        atomic(
            root / "status.json",
            status_value,
        )

    finally:
        with LOCK:
            PROCS.pop(
                evaluation_id,
                None,
            )


# ============================================================================
# Public run functions
# ============================================================================


def launch(
    challenger_run_id: str,
    release_id: str,
    imgsz: int,
    batch: int,
    requested_device: str,
    policy: dict[str, Any],
) -> dict[str, Any]:
    if not settings.hf_token:
        raise RuntimeError(
            "HF_TOKEN is not configured."
        )

    evaluation_id = (
        "eval-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-"
        f"{uuid.uuid4().hex[:8]}"
    )

    root = edir(
        evaluation_id
    )

    root.mkdir(
        parents=True,
        exist_ok=False,
    )

    status_value = {
        "evaluation_id":
            evaluation_id,

        "state":
            "queued",

        "message":
            "Evaluation queued.",

        "evaluation_phase":
            "queued",

        "active_log":
            None,

        "created_utc":
            utc(),

        "updated_utc":
            utc(),

        "challenger_run_id":
            safe(
                challenger_run_id,
                "challenger run ID",
            ),

        "release_id":
            safe(
                release_id,
                "release ID",
            ),

        "imgsz":
            int(imgsz),

        "batch":
            int(batch),

        "device":
            device(
                requested_device
            ),

        "policy":
            policy,

        "human_decision":
            "pending",

        "promotion_status":
            "not_promoted",
    }

    atomic(
        root / "status.json",
        status_value,
    )

    _append_commentary(
        root,
        (
            "Evaluation queued. "
            f"Release="
            f"{status_value['release_id']}; "
            f"challenger="
            f"{status_value['challenger_run_id']}; "
            f"device="
            f"{status_value['device']}; "
            f"imgsz={imgsz}; "
            f"batch={batch}."
        ),
    )

    thread = threading.Thread(
        target=_worker,
        args=(evaluation_id,),
        name=(
            f"model-evaluation-"
            f"{evaluation_id}"
        ),
        daemon=True,
    )

    with LOCK:
        PROCS[
            evaluation_id
        ] = thread

    thread.start()

    return status(
        evaluation_id
    )


def status(
    evaluation_id: str,
) -> dict[str, Any]:
    """
    Return status together with the orchestration commentary and active
    Ultralytics logfile tail.
    """

    status_value = read(
        evaluation_id
    )

    root = edir(
        evaluation_id
    )

    commentary_path = (
        root / COMMENTARY_LOG_NAME
    )

    active_log_name = (
        status_value.get(
            "active_log"
        )
    )

    if not active_log_name:
        if (
            root
            / "challenger_eval.log"
        ).exists():
            active_log_name = (
                "challenger_eval.log"
            )

        elif (
            root
            / "incumbent_eval.log"
        ).exists():
            active_log_name = (
                "incumbent_eval.log"
            )

    detail_path = (
        root / active_log_name
        if active_log_name
        else None
    )

    status_value[
        "commentary_tail"
    ] = _read_log_lines(
        commentary_path,
        COMMENTARY_TAIL_LINES,
    )

    status_value[
        "log_tail"
    ] = (
        _read_log_lines(
            detail_path,
            DETAIL_TAIL_LINES,
        )
        if detail_path is not None
        else []
    )

    status_value[
        "active_log"
    ] = active_log_name

    status_value[
        "available_logs"
    ] = [
        name
        for name in (
            COMMENTARY_LOG_NAME,
            "incumbent_eval.log",
            "challenger_eval.log",
        )
        if (root / name).exists()
    ]

    return status_value


def decide(
    evaluation_id: str,
    decision: str,
    note: str,
) -> dict[str, Any]:
    status_value = read(
        evaluation_id
    )

    if (
        status_value.get("state")
        != "completed"
    ):
        raise RuntimeError(
            "Evaluation must complete before "
            "a decision is recorded."
        )

    if decision not in {
        "hold",
        "adopt",
        "reject",
    }:
        raise ValueError(
            "Decision must be hold, "
            "adopt or reject."
        )

    rationale = str(
        note or ""
    ).strip()

    if not rationale:
        raise ValueError(
            "A decision rationale is required."
        )

    status_value.update(
        human_decision=decision,
        decision_note=rationale,
        decision_utc=utc(),
        promotion_status=(
            "approved_for_promotion"
            if decision == "adopt"
            else "not_promoted"
        ),
        updated_utc=utc(),
    )

    atomic(
        (
            edir(evaluation_id)
            / "status.json"
        ),
        status_value,
    )

    _append_commentary(
        edir(evaluation_id),
        (
            "Human decision recorded: "
            f"{decision}. "
            f"Rationale: {rationale}"
        ),
    )

    api = HfApi(
        token=settings.hf_token
    )

    destination = (
        f"{settings.evaluations_prefix}/"
        f"{evaluation_id}/"
        "decision.json"
    )

    decision_record = {
        "evaluation_id":
            evaluation_id,

        "decision":
            decision,

        "note":
            rationale,

        "utc":
            status_value[
                "decision_utc"
            ],

        "promotion_status":
            status_value[
                "promotion_status"
            ],
    }

    commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type="model",
        operations=[
            CommitOperationAdd(
                path_in_repo=destination,
                path_or_fileobj=json.dumps(
                    decision_record,
                    indent=2,
                    sort_keys=True,
                ).encode("utf-8"),
            )
        ],
        commit_message=(
            "evaluation decision: "
            f"{evaluation_id} "
            f"{decision}"
        ),
    )

    status_value[
        "decision_commit_oid"
    ] = commit.oid

    atomic(
        (
            edir(evaluation_id)
            / "status.json"
        ),
        status_value,
    )

    return status(
        evaluation_id
    )