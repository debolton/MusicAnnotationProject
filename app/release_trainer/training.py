from __future__ import annotations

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
        json.dumps(value, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


def status_file(run_id: str) -> dict[str, Any]:
    path = rdir(run_id) / "status.json"
    if not path.exists():
        raise FileNotFoundError(run_id)
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def choose_device(value: str) -> str:
    if value != "auto":
        return value

    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def resolve_initialisation(
    strategy: str,
    foundation_checkpoint: str | None,
) -> tuple[dict[str, Any], str]:
    if strategy == "refresh_incumbent":
        checkpoint = Path(settings.incumbent_path)

        if not checkpoint.is_file():
            raise RuntimeError(
                f"Frozen incumbent not found: {checkpoint}"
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

    checkpoint = str(foundation_checkpoint or "").strip()

    if (
        not checkpoint.endswith(".pt")
        or "/" in checkpoint
        or "\\" in checkpoint
    ):
        raise ValueError(
            "Invalid Ultralytics foundation checkpoint."
        )

    # Ultralytics resolves/downloads named checkpoints such as
    # yolo11s-seg.pt when training starts.
    return (
        {
            "strategy": "architecture_experiment",
            "type": "foundation_pretrained",
            "checkpoint": checkpoint,
            "sha256": None,
            "architecture": checkpoint.removesuffix(".pt"),
        },
        checkpoint,
    )


def _upload(
    run_id: str,
    run_status: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    api = HfApi(token=settings.hf_token)
    run = rdir(run_id)
    output = run / 'ultralytics'
    best = output / 'weights/best.pt'

    if not best.is_file():
        raise FileNotFoundError(f'Trained checkpoint not found: {best}')

    incumbent_path = Path(settings.incumbent_path)
    incumbent_exists = incumbent_path.is_file()
    comparison_incumbent = {
        'path': str(incumbent_path),
        'available': incumbent_exists,
        'sha256': digest(incumbent_path) if incumbent_exists else None,
    }

    # Keep the existing initialisation and manifest setup, but use:
    # 'comparison_incumbent': comparison_incumbent

    initialisation = dict(run_status["initialisation"])
    downloaded = (
        run
        / "foundation-cache"
        / Path(initialisation["checkpoint"]).name
    )

    if (
        initialisation["type"] == "foundation_pretrained"
        and downloaded.is_file()
    ):
        initialisation["sha256"] = digest(downloaded)

    manifest = {
        "run_id": run_id,
        "created_utc": run_status["created_utc"],
        "finished_utc": run_status.get("finished_utc"),
        "experiment_type": run_status["strategy"],
        "architecture_label": run_status["architecture_label"],
        "initialisation": initialisation,
        "comparison_incumbent": comparison_incumbent,
        "dataset": {
            "repo_id": settings.dataset_repo,
            "repo_type": "dataset",
            "release_id": run_status["release_id"],
            "revision": run_status["dataset_revision"],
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
        "output": {
            "best_pt_sha256": digest(best),
            "model_repo": settings.model_repo,
            "path": (
                f"{settings.challengers_prefix}/"
                f"{run_id}/weights/best.pt"
            ),
        },
        "promotion_status": "not_promoted",
    }

    destination = f"{settings.challengers_prefix}/{run_id}"

    # Commit the checkpoint immediately, before optional artifacts or metadata.
    checkpoint_commit = api.create_commit(
        repo_id=settings.model_repo,
        repo_type="model",
        operations=[
            CommitOperationAdd(
                path_in_repo=f"{destination}/weights/best.pt",
                path_or_fileobj=str(best),
            )
        ],
        commit_message=f"checkpoint {run_id}: {run_status['architecture_label']}",
    )

    # Then upload the remaining artifacts and manifest.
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
                    path_in_repo=f"{destination}/{relative}",
                    path_or_fileobj=str(path),
                )
            )

    operations.append(
        CommitOperationAdd(
            path_in_repo=f"{destination}/training_manifest.json",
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
        "from ultralytics.cfg import entrypoint; entrypoint()",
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


def _set_failed(run_id: str, error: Exception) -> None:
    try:
        value = status_file(run_id)
        value.update(
            state="failed",
            finished_utc=utc(),
            error=str(error),
            promotion_status="not_promoted",
        )
        atomic(rdir(run_id) / "status.json", value)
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

        # The lock was acquired by launch() before this worker was started.
        # Keep it held throughout download, training and upload.
        if value.get("state") != "cancelling":
            value.update(
                state="downloading",
                transfer_started_utc=utc(),
            )
            atomic(run / "status.json", value)

        api = HfApi(token=settings.hf_token)

        # Resolve the branch/tag once, then download that exact immutable
        # revision so the recorded revision matches the downloaded data.
        dataset_revision = api.repo_info(
            settings.dataset_repo,
            repo_type="dataset",
            revision=settings.dataset_revision,
        ).sha

        value = status_file(run_id)
        value["dataset_revision"] = dataset_revision
        atomic(run / "status.json", value)

        dataset_dir = run / "dataset"
        local = snapshot_download(
            repo_id=settings.dataset_repo,
            repo_type="dataset",
            revision=dataset_revision,
            allow_patterns=[
                f"{settings.releases_prefix}/{value['release_id']}/**"
            ],
            local_dir=str(dataset_dir),
            token=settings.hf_token,
        )

        release = (
            Path(local)
            / settings.releases_prefix
            / value["release_id"]
        )
        dataset_yaml = release / "dataset.yaml"

        if not dataset_yaml.is_file():
            raise RuntimeError(
                "Selected release does not contain dataset.yaml."
            )

        # A cancellation during download cannot interrupt the Hub transfer,
        # but it prevents training from starting once the transfer completes.
        value = status_file(run_id)
        if value.get("state") == "cancelling":
            value.update(
                state="cancelled",
                finished_utc=utc(),
                message=(
                    "Cancellation requested during dataset download. "
                    "The transfer completed; training was not started."
                ),
            )
            atomic(run / "status.json", value)
            return

        selected_device = value["device"]
        output = run / "ultralytics"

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

        value.update(
            state="running",
            started_utc=utc(),
            command=command,
        )
        atomic(run / "status.json", value)

        with (run / "training.log").open(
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

        value = status_file(run_id)
        value.update(
            exit_code=exit_code,
            finished_utc=utc(),
        )

        if value.get("state") == "cancelling":
            value["state"] = "cancelled"
            atomic(run / "status.json", value)
            return

        if exit_code:
            value.update(
                state="failed",
                error=f"Training process exited with code {exit_code}.",
                promotion_status="not_promoted",
            )
            atomic(run / "status.json", value)
            return

        value["state"] = "uploading"
        atomic(run / "status.json", value)

        commit_oid, manifest = _upload(run_id, value)

        value.update(
            state="completed",
            model_commit_oid=commit_oid,
            best_checkpoint=manifest["output"]["path"],
            training_manifest=manifest,
            promotion_status="not_promoted",
            finished_utc=utc(),
        )
        atomic(run / "status.json", value)

    except Exception as error:
        _set_failed(run_id, error)

    finally:
        PROCS.pop(run_id, None)
        training_lock.release(run_id)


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
        raise RuntimeError("HF_TOKEN is not configured.")

    # Validate local configuration before reserving the single training slot.
    initialisation, model_argument = resolve_initialisation(
        strategy,
        foundation_checkpoint,
    )
    selected_device = choose_device(requested_device)

    run_id = (
        f"train-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-"
        f"{uuid.uuid4().hex[:8]}"
    )

    current_owner = training_lock.acquire(run_id)
    if current_owner:
        raise RuntimeError(
            "Another training run is already active "
            f"({current_owner}). Wait for it to finish before starting "
            "another."
        )

    run = rdir(run_id)

    try:
        run.mkdir(parents=True, exist_ok=False)

        value = {
            "run_id": run_id,
            "state": "downloading",
            "created_utc": utc(),
            "transfer_started_utc": utc(),
            "release_id": release_id,
            "dataset_revision": None,
            "strategy": strategy,
            "architecture_label": architecture_label,
            "initialisation": initialisation,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": selected_device,
            "patience": patience,
            "workers": workers,
            "promotion_status": "not_promoted",
        }
        atomic(run / "status.json", value)

        worker = threading.Thread(
            target=_prepare_and_train,
            args=(run_id, model_argument),
            name=f"yolo-training-{run_id}",
            daemon=True,
        )
        worker.start()

        return value

    except Exception:
        training_lock.release(run_id)
        raise


def status(run_id: str) -> dict[str, Any]:
    value = status_file(run_id)
    log = rdir(run_id) / "training.log"

    value["log_tail"] = (
        log.read_text(
            errors="replace",
            encoding="utf-8",
        ).splitlines()[-120:]
        if log.exists()
        else []
    )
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
        # Do not silently clear a lock if status is missing; that could allow
        # a second run while the original worker is still active.
        return {
            "active": True,
            "run_id": run_id,
            "state": "starting",
        }


def cancel(run_id: str) -> dict[str, Any]:
    value = status_file(run_id)

    if value.get("state") in {"downloading", "running"}:
        value.update(
            state="cancelling",
            cancellation_requested_utc=utc(),
        )
        atomic(rdir(run_id) / "status.json", value)

        process = PROCS.get(run_id)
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

        cuda_available = torch.cuda.is_available()
        gpu_name = (
            torch.cuda.get_device_name(0)
            if cuda_available
            else None
        )
        available = True
    except Exception:
        cuda_available = False
        gpu_name = None
        available = False

    return {
        "available": available,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "incumbent_path": settings.incumbent_path,
        "incumbent_exists": Path(
            settings.incumbent_path
        ).is_file(),
        "supported_presets": [
            "yolo11n-seg.pt",
            "yolo11s-seg.pt",
            "yolo11m-seg.pt",
        ],
        "custom_checkpoint_allowed": True,
        "note": (
            "Custom Ultralytics segmentation checkpoint names are accepted. "
            "Availability is verified only when training starts."
        ),
    }