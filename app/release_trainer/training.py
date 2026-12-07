from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import uuid

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import (
    CommitOperationAdd,
    HfApi,
    snapshot_download,
)

from . import training_lock
from .config import settings


ROOT = Path(settings.run_root)
ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
PROCS: dict[str, subprocess.Popen] = {}

COMMENTARY_LOG_NAME = "run.log"
TRAINING_LOG_NAME = "training.log"
COMMENTARY_TAIL_LINES = 80
TRAINING_TAIL_LINES = 160


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe(value: Any, name: str) -> str:
    if not ID.fullmatch(str(value or "")):
        raise ValueError(f"Invalid {name}.")
    return str(value)


def rdir(run_id: str) -> Path:
    return ROOT / safe(run_id, "run ID")


def atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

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


def status_file(run_id: str) -> dict[str, Any]:
    path = rdir(run_id) / "status.json"

    if not path.exists():
        raise FileNotFoundError(run_id)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def digest(path: str | Path) -> str:
    hasher = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            hasher.update(block)

    return hasher.hexdigest()


def choose_device(value: str) -> str:
    if value != "auto":
        return value

    try:
        import torch

        return (
            "0"
            if torch.cuda.is_available()
            else "cpu"
        )

    except Exception:
        return "cpu"


def _read_lines(path: Path, limit: int) -> list[str]:
    if not path.is_file():
        return []

    return path.read_text(
        encoding="utf-8",
        errors="replace",
    ).splitlines()[-limit:]


def _append_commentary(
    run: Path,
    message: str,
) -> None:
    run.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    with (run / COMMENTARY_LOG_NAME).open(
        "a",
        encoding="utf-8",
        buffering=1,
    ) as handle:
        handle.write(
            f"[{timestamp}] {message.rstrip()}\n"
        )
        handle.flush()


def _update_status(
    run_id: str,
    state: str | None = None,
    message: str | None = None,
    **values: Any,
) -> dict[str, Any]:
    run = rdir(run_id)
    current = status_file(run_id)

    if state is not None:
        current["state"] = state

    current.update(values)
    current["updated_utc"] = utc()

    if message is not None:
        current["message"] = message
        _append_commentary(run, message)

    atomic(
        run / "status.json",
        current,
    )

    return current


def _clean_metric_name(value: str) -> str:
    return value.strip()


def _float_or_none(value: Any) -> float | None:
    if value in ("", None):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _metric_value(
    row: dict[str, Any],
    *names: str,
) -> float | None:
    normalised = {
        _clean_metric_name(key): value
        for key, value in row.items()
    }

    for name in names:
        value = _float_or_none(
            normalised.get(name)
        )

        if value is not None:
            return value

    return None


def _training_metrics(run: Path) -> dict[str, Any] | None:
    """
    Read the latest complete row from Ultralytics results.csv.

    Ultralytics writes one row per completed epoch. The file is a more
    reliable source for dashboard metrics than parsing terminal output.
    """
    path = (
        run
        / "ultralytics"
        / "results.csv"
    )

    if not path.is_file():
        return None

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
            newline="",
        ) as handle:
            rows = list(
                csv.DictReader(handle)
            )

    except (OSError, csv.Error):
        return None

    if not rows:
        return None

    row = rows[-1]

    epoch_value = _metric_value(
        row,
        "epoch",
    )

    if epoch_value is None:
        epoch_number = len(rows)
    else:
        # Ultralytics records epoch as zero-based in some releases.
        epoch_number = int(epoch_value) + 1

    return {
        "epoch": epoch_number,

        "train_box_loss": _metric_value(
            row,
            "train/box_loss",
        ),

        "train_seg_loss": _metric_value(
            row,
            "train/seg_loss",
        ),

        "train_cls_loss": _metric_value(
            row,
            "train/cls_loss",
        ),

        "train_dfl_loss": _metric_value(
            row,
            "train/dfl_loss",
        ),

        "precision": _metric_value(
            row,
            "metrics/precision(M)",
            "metrics/precision(B)",
        ),

        "recall": _metric_value(
            row,
            "metrics/recall(M)",
            "metrics/recall(B)",
        ),

        "map50": _metric_value(
            row,
            "metrics/mAP50(M)",
            "metrics/mAP50(B)",
        ),

        "map50_95": _metric_value(
            row,
            "metrics/mAP50-95(M)",
            "metrics/mAP50-95(B)",
        ),

        "val_box_loss": _metric_value(
            row,
            "val/box_loss",
        ),

        "val_seg_loss": _metric_value(
            row,
            "val/seg_loss",
        ),

        "val_cls_loss": _metric_value(
            row,
            "val/cls_loss",
        ),

        "learning_rate": _metric_value(
            row,
            "lr/pg0",
            "lr/pg1",
            "lr/pg2",
        ),
    }


def _best_training_metrics(
    run: Path,
) -> dict[str, Any] | None:
    path = (
        run
        / "ultralytics"
        / "results.csv"
    )

    if not path.is_file():
        return None

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
            newline="",
        ) as handle:
            rows = list(
                csv.DictReader(handle)
            )

    except (OSError, csv.Error):
        return None

    candidates: list[dict[str, Any]] = []

    for index, row in enumerate(rows, start=1):
        map50_95 = _metric_value(
            row,
            "metrics/mAP50-95(M)",
            "metrics/mAP50-95(B)",
        )

        if map50_95 is None:
            continue

        epoch_value = _metric_value(
            row,
            "epoch",
        )

        candidates.append(
            {
                "epoch": (
                    int(epoch_value) + 1
                    if epoch_value is not None
                    else index
                ),

                "precision": _metric_value(
                    row,
                    "metrics/precision(M)",
                    "metrics/precision(B)",
                ),

                "recall": _metric_value(
                    row,
                    "metrics/recall(M)",
                    "metrics/recall(B)",
                ),

                "map50": _metric_value(
                    row,
                    "metrics/mAP50(M)",
                    "metrics/mAP50(B)",
                ),

                "map50_95": map50_95,
            }
        )

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda item: item["map50_95"],
    )


def _progress(
    value: dict[str, Any],
    metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    total_epochs = int(
        value.get("epochs") or 0
    )

    current_epoch = int(
        metrics.get("epoch") or 0
    ) if metrics else 0

    if total_epochs > 0:
        fraction = min(
            max(
                current_epoch / total_epochs,
                0.0,
            ),
            1.0,
        )
    else:
        fraction = 0.0

    return {
        "current_epoch": current_epoch,
        "total_epochs": total_epochs,
        "fraction": fraction,
        "percent": round(
            fraction * 100,
            1,
        ),
    }


def resolve_initialisation(
    strategy: str,
    foundation_checkpoint: str | None,
) -> tuple[dict[str, Any], str]:
    if strategy == "refresh_incumbent":
        checkpoint = Path(
            settings.incumbent_path
        )

        if not checkpoint.is_file():
            raise RuntimeError(
                "Frozen incumbent not found: "
                f"{checkpoint}"
            )

        return (
            {
                "strategy": "refresh_incumbent",
                "type": "approved_incumbent",
                "checkpoint": str(checkpoint),
                "sha256": digest(checkpoint),
                "architecture": "current-incumbent",
            },
            str(checkpoint),
        )

    checkpoint = str(
        foundation_checkpoint or ""
    ).strip()

    if (
        not checkpoint.endswith(".pt")
        or "/" in checkpoint
        or "\\" in checkpoint
    ):
        raise ValueError(
            "Invalid Ultralytics foundation checkpoint."
        )

    # Ultralytics resolves or downloads named checkpoints such as
    # yolo11s-seg.pt when training starts.
    return (
        {
            "strategy": "architecture_experiment",
            "type": "foundation_pretrained",
            "checkpoint": checkpoint,
            "sha256": None,
            "architecture": checkpoint.removesuffix(
                ".pt"
            ),
        },
        checkpoint,
    )


def _upload(
    run_id: str,
    run_status: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    api = HfApi(
        token=settings.hf_token
    )

    run = rdir(run_id)
    output = run / "ultralytics"
    best = output / "weights" / "best.pt"

    if not best.is_file():
        raise FileNotFoundError(
            "Trained checkpoint not found: "
            f"{best}"
        )

    incumbent_path = Path(
        settings.incumbent_path
    )

    incumbent_exists = (
        incumbent_path.is_file()
    )

    comparison_incumbent = {
        "path": str(incumbent_path),
        "available": incumbent_exists,
        "sha256": (
            digest(incumbent_path)
            if incumbent_exists
            else None
        ),
    }

    initialisation = dict(
        run_status["initialisation"]
    )

    downloaded = (
        run
        / "foundation-cache"
        / Path(
            initialisation["checkpoint"]
        ).name
    )

    if (
        initialisation["type"]
        == "foundation_pretrained"
        and downloaded.is_file()
    ):
        initialisation["sha256"] = (
            digest(downloaded)
        )

    best_metrics = _best_training_metrics(
        run
    )

    final_metrics = _training_metrics(
        run
    )

    manifest = {
        "run_id": run_id,
        "created_utc":
            run_status["created_utc"],
        "finished_utc":
            run_status.get("finished_utc"),
        "experiment_type":
            run_status["strategy"],
        "architecture_label":
            run_status["architecture_label"],
        "initialisation":
            initialisation,
        "comparison_incumbent":
            comparison_incumbent,

        "dataset": {
            "repo_id":
                settings.dataset_repo,
            "repo_type":
                "dataset",
            "release_id":
                run_status["release_id"],
            "revision":
                run_status["dataset_revision"],
        },

        "configuration": {
            key: run_status[key]
            for key in (
                "epochs",
                "imgsz",
                "batch",
                "device",
                "patience",
                "workers",
            )
        },

        "training_results": {
            "final_metrics":
                final_metrics,
            "best_metrics":
                best_metrics,
        },

        "output": {
            "best_pt_sha256":
                digest(best),
            "model_repo":
                settings.model_repo,
            "path": (
                f"{settings.challengers_prefix}/"
                f"{run_id}/weights/best.pt"
            ),
        },

        "promotion_status":
            "not_promoted",
    }

    destination = (
        f"{settings.challengers_prefix}/"
        f"{run_id}"
    )

    # Commit the best checkpoint first so the core challenger artefact is
    # preserved before uploading optional diagnostics.
    checkpoint_commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type="model",
        operations=[
            CommitOperationAdd(
                path_in_repo=(
                    f"{destination}/"
                    "weights/best.pt"
                ),
                path_or_fileobj=str(best),
            )
        ],
        commit_message=(
            f"checkpoint {run_id}: "
            f"{run_status['architecture_label']}"
        ),
    )

    operations = []

    for relative in (
        "weights/last.pt",
        "results.csv",
        "results.png",
        "args.yaml",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "MaskPR_curve.png",
        "MaskF1_curve.png",
    ):
        path = output / relative

        if path.is_file():
            operations.append(
                CommitOperationAdd(
                    path_in_repo=(
                        f"{destination}/"
                        f"{relative}"
                    ),
                    path_or_fileobj=str(path),
                )
            )

    for relative in (
        COMMENTARY_LOG_NAME,
        TRAINING_LOG_NAME,
    ):
        path = run / relative

        if path.is_file():
            operations.append(
                CommitOperationAdd(
                    path_in_repo=(
                        f"{destination}/logs/"
                        f"{relative}"
                    ),
                    path_or_fileobj=str(path),
                )
            )

    operations.append(
        CommitOperationAdd(
            path_in_repo=(
                f"{destination}/"
                "training_manifest.json"
            ),
            path_or_fileobj=json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
            ).encode("utf-8"),
        )
    )

    commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type="model",
        operations=operations,
        commit_message=(
            f"challenger {run_id}: "
            f"{run_status['strategy']} "
            f"{run_status['architecture_label']}"
        ),
    )

    manifest[
        "checkpoint_commit_oid"
    ] = checkpoint_commit.oid

    return commit.oid, manifest


def _training_command(
    run_id: str,
    model_argument: str,
    dataset_yaml: Path,
    selected_device: str,
    run_status: dict[str, Any],
) -> list[str]:
    run = rdir(run_id)
    output = run / "ultralytics"

    return [
        sys.executable,
        "-c",
        (
            "from ultralytics.cfg "
            "import entrypoint; entrypoint()"
        ),
        "segment",
        "train",
        f"model={model_argument}",
        f"data={dataset_yaml}",
        f"epochs={run_status['epochs']}",
        f"imgsz={run_status['imgsz']}",
        f"batch={run_status['batch']}",
        f"device={selected_device}",
        f"patience={run_status['patience']}",
        f"workers={run_status['workers']}",
        f"project={run}",
        f"name={output.name}",
        "exist_ok=False",
        "plots=True",
        "save=True",
    ]


def _set_failed(
    run_id: str,
    error: Exception,
) -> None:
    try:
        run = rdir(run_id)

        _append_commentary(
            run,
            (
                "Training failed: "
                f"{type(error).__name__}: {error}"
            ),
        )

        value = status_file(run_id)

        value.update(
            state="failed",
            message="Training failed.",
            finished_utc=utc(),
            updated_utc=utc(),
            error=str(error),
            promotion_status="not_promoted",
        )

        atomic(
            run / "status.json",
            value,
        )

    except Exception:
        # Keep the original worker error from preventing lock cleanup.
        pass


def _prepare_and_train(
    run_id: str,
    model_argument: str,
) -> None:
    run = rdir(run_id)

    try:
        value = status_file(run_id)

        if value.get("state") != "cancelling":
            _update_status(
                run_id,
                state="downloading",
                message=(
                    "Resolving and downloading immutable "
                    f"dataset release "
                    f"{value['release_id']}."
                ),
                transfer_started_utc=utc(),
                active_log=None,
            )

        api = HfApi(
            token=settings.hf_token
        )

        dataset_revision = api.repo_info(
            settings.dataset_repo,
            repo_type="dataset",
            revision=settings.dataset_revision,
        ).sha

        _update_status(
            run_id,
            dataset_revision=dataset_revision,
            message=(
                "Dataset repository revision resolved: "
                f"{dataset_revision}."
            ),
        )

        value = status_file(run_id)
        dataset_dir = run / "dataset"

        local = snapshot_download(
            repo_id=settings.dataset_repo,
            repo_type="dataset",
            revision=dataset_revision,
            allow_patterns=[
                (
                    f"{settings.releases_prefix}/"
                    f"{value['release_id']}/**"
                )
            ],
            local_dir=str(dataset_dir),
            token=settings.hf_token,
        )

        release = (
            Path(local)
            / settings.releases_prefix
            / value["release_id"]
        )

        dataset_yaml = (
            release / "dataset.yaml"
        )

        if not dataset_yaml.is_file():
            raise RuntimeError(
                "Selected release does not "
                "contain dataset.yaml."
            )

        _update_status(
            run_id,
            state="validating_dataset",
            message=(
                "Dataset download completed. "
                "Validating the selected release."
            ),
            dataset_yaml=str(dataset_yaml),
        )

        value = status_file(run_id)

        if value.get("state") == "cancelling":
            message = (
                "Cancellation was requested during "
                "dataset download. The transfer completed; "
                "training was not started."
            )

            _update_status(
                run_id,
                state="cancelled",
                message=message,
                finished_utc=utc(),
            )

            return

        selected_device = value["device"]

        _update_status(
            run_id,
            state="preparing",
            message=(
                "Dataset validation passed. "
                "Preparing the Ultralytics training process."
            ),
        )

        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment["YOLO_CONFIG_DIR"] = str(
            run / "foundation-cache"
        )

        (run / "foundation-cache").mkdir(
            parents=True,
            exist_ok=True,
        )

        command = _training_command(
            run_id=run_id,
            model_argument=model_argument,
            dataset_yaml=dataset_yaml,
            selected_device=selected_device,
            run_status=value,
        )

        _update_status(
            run_id,
            state="running",
            message=(
                "Challenger training started on "
                f"{selected_device}."
            ),
            started_utc=utc(),
            command=command,
            active_log=TRAINING_LOG_NAME,
        )

        with (run / TRAINING_LOG_NAME).open(
            "w",
            buffering=1,
            encoding="utf-8",
        ) as log:
            process = subprocess.Popen(
                command,
                cwd=run,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )

            PROCS[run_id] = process
            exit_code = process.wait()

        _update_status(
            run_id,
            exit_code=exit_code,
            training_finished_utc=utc(),
        )

        value = status_file(run_id)

        if value.get("state") == "cancelling":
            _update_status(
                run_id,
                state="cancelled",
                message="The training run was cancelled.",
                finished_utc=utc(),
            )

            return

        if exit_code:
            _update_status(
                run_id,
                state="failed",
                message=(
                    "The Ultralytics training process "
                    f"exited with code {exit_code}."
                ),
                error=(
                    "Training process exited with "
                    f"code {exit_code}."
                ),
                promotion_status="not_promoted",
                finished_utc=utc(),
            )

            return

        latest_metrics = _training_metrics(
            run
        )

        best_metrics = _best_training_metrics(
            run
        )

        _append_commentary(
            run,
            (
                "Ultralytics training completed. "
                f"Final epoch: "
                f"{latest_metrics.get('epoch') if latest_metrics else 'unknown'}; "
                f"best mAP50-95: "
                f"{best_metrics.get('map50_95') if best_metrics else 'unknown'}."
            ),
        )

        _update_status(
            run_id,
            state="uploading",
            message=(
                "Training completed. Preserving the "
                "challenger checkpoint and diagnostics."
            ),
            metrics=latest_metrics,
            best_metrics=best_metrics,
        )

        value = status_file(run_id)

        commit_oid, manifest = _upload(
            run_id,
            value,
        )

        _update_status(
            run_id,
            state="completed",
            message=(
                "Challenger training and artefact upload "
                "completed. The checkpoint has not been "
                "promoted and should now be evaluated."
            ),
            model_commit_oid=commit_oid,
            best_checkpoint=(
                manifest["output"]["path"]
            ),
            best_checkpoint_sha256=(
                manifest["output"][
                    "best_pt_sha256"
                ]
            ),
            training_manifest=manifest,
            metrics=latest_metrics,
            best_metrics=best_metrics,
            promotion_status="not_promoted",
            finished_utc=utc(),
        )

    except Exception as error:
        _set_failed(
            run_id,
            error,
        )

    finally:
        PROCS.pop(
            run_id,
            None,
        )

        training_lock.release(
            run_id
        )


def launch(
    release_id: str,
    strategy: str,
    foundation_checkpoint: str | None,
    architecture_label: str | None,
    epochs: int,
    imgsz: int,
    batch: int,
    requested_device: str,
    patience: int = 30,
    workers: int = 4,
) -> dict[str, Any]:
    if not settings.hf_token:
        raise RuntimeError(
            "HF_TOKEN is not configured."
        )

    initialisation, model_argument = (
        resolve_initialisation(
            strategy,
            foundation_checkpoint,
        )
    )

    selected_device = choose_device(
        requested_device
    )

    run_id = (
        "train-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-"
        f"{uuid.uuid4().hex[:8]}"
    )

    current_owner = training_lock.acquire(
        run_id
    )

    if current_owner:
        raise RuntimeError(
            "Another training run is already active "
            f"({current_owner}). Wait for it to finish "
            "before starting another."
        )

    run = rdir(run_id)

    try:
        run.mkdir(
            parents=True,
            exist_ok=False,
        )

        value = {
            "run_id": run_id,
            "state": "downloading",
            "message": (
                "Training run created. Preparing "
                "the selected immutable release."
            ),
            "created_utc": utc(),
            "updated_utc": utc(),
            "transfer_started_utc": utc(),
            "release_id": safe(
                release_id,
                "release ID",
            ),
            "dataset_revision": None,
            "strategy": strategy,
            "architecture_label": (
                architecture_label
                or initialisation["architecture"]
            ),
            "initialisation": initialisation,
            "epochs": int(epochs),
            "imgsz": int(imgsz),
            "batch": int(batch),
            "device": selected_device,
            "patience": int(patience),
            "workers": int(workers),
            "active_log": None,
            "promotion_status":
                "not_promoted",
        }

        atomic(
            run / "status.json",
            value,
        )

        _append_commentary(
            run,
            (
                "Training run created. "
                f"Run={run_id}; "
                f"release={value['release_id']}; "
                f"strategy={strategy}; "
                f"architecture={value['architecture_label']}; "
                f"device={selected_device}; "
                f"epochs={epochs}; "
                f"imgsz={imgsz}; "
                f"batch={batch}."
            ),
        )

        worker = threading.Thread(
            target=_prepare_and_train,
            args=(
                run_id,
                model_argument,
            ),
            name=(
                f"yolo-training-{run_id}"
            ),
            daemon=True,
        )

        worker.start()

        return status(run_id)

    except Exception:
        training_lock.release(
            run_id
        )
        raise


def status(
    run_id: str,
) -> dict[str, Any]:
    value = status_file(run_id)
    run = rdir(run_id)

    metrics = _training_metrics(
        run
    )

    best_metrics = _best_training_metrics(
        run
    )

    if metrics is not None:
        value["metrics"] = metrics

    if best_metrics is not None:
        value["best_metrics"] = best_metrics

    value["progress"] = _progress(
        value,
        metrics,
    )

    value["commentary_tail"] = (
        _read_lines(
            run / COMMENTARY_LOG_NAME,
            COMMENTARY_TAIL_LINES,
        )
    )

    value["log_tail"] = _read_lines(
        run / TRAINING_LOG_NAME,
        TRAINING_TAIL_LINES,
    )

    value["available_logs"] = [
        name
        for name in (
            COMMENTARY_LOG_NAME,
            TRAINING_LOG_NAME,
        )
        if (run / name).exists()
    ]

    return value


def active_run() -> dict[str, Any]:
    run_id = training_lock.owner()

    if not run_id:
        return {
            "active": False,
            "run": None,
        }

    try:
        return {
            "active": True,
            "run": status(run_id),
        }

    except FileNotFoundError:
        # Do not clear a lock merely because the status file cannot be read.
        # The worker may still be active.
        return {
            "active": True,
            "run_id": run_id,
            "state": "starting",
        }


def cancel(
    run_id: str,
) -> dict[str, Any]:
    value = status_file(run_id)

    if value.get("state") in {
        "downloading",
        "validating_dataset",
        "preparing",
        "running",
    }:
        _update_status(
            run_id,
            state="cancelling",
            message=(
                "Cancellation requested. Waiting for "
                "the active operation to stop."
            ),
            cancellation_requested_utc=utc(),
        )

        process = PROCS.get(
            run_id
        )

        if process is not None:
            try:
                process.terminate()
            except ProcessLookupError:
                pass

    return status(run_id)


def capabilities() -> dict[str, Any]:
    try:
        import torch
        import ultralytics

        cuda_available = (
            torch.cuda.is_available()
        )

        gpu_name = (
            torch.cuda.get_device_name(0)
            if cuda_available
            else None
        )

        available = True
        torch_version = getattr(
            torch,
            "__version__",
            None,
        )
        ultralytics_version = getattr(
            ultralytics,
            "__version__",
            None,
        )

    except Exception:
        cuda_available = False
        gpu_name = None
        available = False
        torch_version = None
        ultralytics_version = None

    return {
        "available": available,
        "cuda_available":
            cuda_available,
        "gpu_name":
            gpu_name,
        "torch_version":
            torch_version,
        "ultralytics_version":
            ultralytics_version,
        "python_version":
            sys.version.replace("\n", " "),
        "incumbent_path":
            settings.incumbent_path,
        "incumbent_exists":
            Path(
                settings.incumbent_path
            ).is_file(),
        "supported_presets": [
            "yolo11n-seg.pt",
            "yolo11s-seg.pt",
            "yolo11m-seg.pt",
        ],
        "custom_checkpoint_allowed":
            True,
        "note": (
            "Custom Ultralytics segmentation checkpoint "
            "names are accepted. Availability is verified "
            "only when training starts."
        ),
    }