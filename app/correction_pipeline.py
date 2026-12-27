from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import store
from .a1_operator import A1Operator
from .a5_n88_operator import A5N88Runner

import logging
import time

log = logging.getLogger(__name__)


APP_VERSION = "4.8.0-alpha-n88-heavyworker"
A1_POLICY_ID = "Notebook87-A1-from-frozen-V8.9"
V78_POLICY_ID = "V7.8-geometry-t80"
A5_N88_POLICY_ID = "Notebook88-contextual-safe-cleanup-alpha"
CORRECTION_CONTRACT = (
    "frozen-v8.9-notebook87-a1-plus-notebook88-safe-cleanup-alpha"
)
A5_N88_APPLY_TO_OPERATIONAL_OUTPUT = True
A5_N88_CHANNEL_ORDER = (
    "obs",
    "norm",
    "mask",
    "depth",
    "ambiguous",
    "p_annotation",
    "p_print_value",
    "p_print_available",
    "edge",
    "horizontal",
    "vertical",
    "compact",
)

# Files published by a successful HeavyWorker correction job. They are first
# written into a job-specific staging directory and promoted only after every
# validation and audit check has passed.
CORRECTION_OUTPUT_FILES = (
    "a1_corrected.png",
    "a5_n88_corrected.png",
    "operational_corrected.png",
    "p_annotation.npy",
    "a5_n88_decision_overlay.png",
    "a5_n88_live_pixel_diagnostics.csv",
    "a5_n88_final_clean_diagnostics.csv",
    "a5_n88_diagnostic_export_manifest.json",
    "operational_correction_audit.json",
)


class StaleCorrectionJob(RuntimeError):
    """Raised when a queued HeavyWorker job is no longer authoritative."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def binary_u8(mask: np.ndarray) -> np.ndarray:
    return np.where(mask, 255, 0).astype(np.uint8)


def require_image(
    value: np.ndarray | None,
    name: str,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    if value is None:
        raise RuntimeError(f"Missing image result: {name}")

    result = np.asarray(value)
    if result.ndim != 2:
        raise RuntimeError(
            f"{name} must be a two-dimensional greyscale array; "
            f"found shape {result.shape}"
        )
    if expected_shape is not None and result.shape != expected_shape:
        raise RuntimeError(
            f"{name} shape mismatch: expected {expected_shape}, "
            f"found {result.shape}"
        )
    if not np.issubdtype(result.dtype, np.number) and result.dtype != bool:
        raise RuntimeError(f"{name} must contain numeric or boolean values")
    if np.issubdtype(result.dtype, np.floating) and not np.isfinite(result).all():
        raise RuntimeError(f"{name} contains non-finite values")
    return result


def require_bool_mask(
    value: np.ndarray | None,
    name: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    return require_image(value, name, expected_shape).astype(bool)


def write_png(path: Path, image: np.ndarray) -> None:
    value = np.asarray(image)
    if value.ndim not in (2, 3):
        raise RuntimeError(f"PNG image has unsupported shape: {value.shape}")
    if value.ndim == 3 and value.shape[2] not in (1, 3, 4):
        raise RuntimeError(f"PNG image has unsupported colour shape: {value.shape}")
    if value.dtype == bool:
        value = binary_u8(value)
    elif value.dtype != np.uint8:
        if not np.issubdtype(value.dtype, np.number):
            raise RuntimeError("PNG image must contain numeric values")
        if not np.isfinite(value).all():
            raise RuntimeError("PNG image contains non-finite values")
        value = np.clip(value, 0, 255).astype(np.uint8)
    value = np.ascontiguousarray(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), value):
        raise RuntimeError(f"Could not write image: {path}")


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def a5_n88_decision_overlay(
    observed: np.ndarray,
    clean_mask: np.ndarray,
    eligible_mask: np.ndarray,
    alpha: float = 0.55,
    display_radius: int = 1,
) -> np.ndarray:
    observed = require_image(observed, "A5-N88 overlay observed page")
    clean_mask = require_bool_mask(
        clean_mask,
        "A5-N88 CLEAN mask",
        observed.shape,
    )
    eligible_mask = require_bool_mask(
        eligible_mask,
        "A5-N88 eligibility",
        observed.shape,
    )
    keep_mask = eligible_mask & ~clean_mask

    if display_radius > 0:
        size = 2 * display_radius + 1
        kernel = np.ones((size, size), np.uint8)
        clean_display = cv2.dilate(clean_mask.astype(np.uint8), kernel) > 0
        keep_display = cv2.dilate(keep_mask.astype(np.uint8), kernel) > 0
    else:
        clean_display = clean_mask
        keep_display = keep_mask

    base = cv2.cvtColor(
        np.clip(observed, 0, 255).astype(np.uint8),
        cv2.COLOR_GRAY2BGR,
    )
    colour = base.copy()
    colour[clean_display] = (0, 255, 0)
    colour[keep_display] = (0, 255, 255)
    active = clean_display | keep_display
    output = base.copy()
    blended = cv2.addWeighted(base, 1.0 - alpha, colour, alpha, 0)
    output[active] = blended[active]
    return output


def validate_operational_result(
    observed: np.ndarray,
    result: dict,
) -> dict:
    required = {
        "mask",
        "telea",
        "paper",
        "routes",
        "geometry_t80",
        "v8_9_corrected",
        "a1",
        "a5_n88",
        "eligible_a5_n88",
        "cleanup_probability",
        "clean_mask",
    }
    missing = sorted(required - set(result))
    if missing:
        raise RuntimeError(
            f"Operational result omitted required fields: {missing}"
        )

    observed = require_image(observed, "observed page")
    shape = observed.shape
    mask = require_bool_mask(result["mask"], "authoritative mask", shape)
    paper = require_image(result["paper"], "paper estimate", shape)
    a1 = require_image(result["a1"], "Notebook 87 A1", shape)
    a5_n88 = require_image(
        result["a5_n88"],
        "A5-N88 corrected page",
        shape,
    )
    eligible = require_bool_mask(
        result["eligible_a5_n88"],
        "A5-N88 eligibility",
        shape,
    )
    clean_mask = require_bool_mask(
        result["clean_mask"],
        "A5-N88 CLEAN mask",
        shape,
    )

    routes = result["routes"]
    if not isinstance(routes, dict):
        raise RuntimeError("Operational routes must be a dictionary")
    ambiguous = require_bool_mask(
        routes.get("ambiguous"),
        "V7.8 AMBIGUOUS",
        shape,
    )

    if not np.array_equal(eligible, mask & ambiguous):
        raise RuntimeError(
            "A5-N88 eligibility is not exactly authoritative AMBIGUOUS"
        )
    if np.any(clean_mask & ~eligible):
        raise RuntimeError("A5-N88 CLEAN exists outside eligibility")
    if np.any(a5_n88[clean_mask] != paper[clean_mask]):
        raise RuntimeError(
            "A5-N88 CLEAN output does not equal paper estimate"
        )
    if np.any(a5_n88[~clean_mask] != a1[~clean_mask]):
        raise RuntimeError(
            "A5-N88 non-CLEAN output differs from Notebook 87 A1"
        )
    if np.any(a5_n88[~mask] != observed[~mask]):
        raise RuntimeError("A5-N88 changed pixels outside authority")

    probability = np.asarray(
        result["cleanup_probability"],
        dtype=np.float32,
    )
    if probability.shape != shape:
        raise RuntimeError("A5-N88 cleanup probability shape mismatch")
    if eligible.any() and not np.isfinite(probability[eligible]).all():
        raise RuntimeError(
            "A5-N88 cleanup probability is non-finite on eligibility"
        )
    if eligible.any() and (
        float(np.min(probability[eligible])) < 0.0
        or float(np.max(probability[eligible])) > 1.0
    ):
        raise RuntimeError(
            "A5-N88 cleanup probability is outside [0, 1] on eligibility"
        )

    operational = (
        a5_n88.copy()
        if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
        else a1.copy()
    )
    if np.any(operational[~mask] != observed[~mask]):
        raise RuntimeError(
            "Operational correction changed pixels outside the authoritative mask"
        )

    result.update(
        {
            "mask": mask,
            "paper": paper,
            "a1": a1,
            "a5_n88": a5_n88,
            "eligible_a5_n88": eligible,
            "clean_mask": clean_mask,
            "cleanup_probability": probability,
            "operational": operational,
            "operational_stage": (
                "A5_N88"
                if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
                else "NOTEBOOK87_A1"
            ),
            "a5_n88_applied_to_operational_output": bool(
                A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
            ),
        }
    )
    return result


def _check_job_current(
    validate_current: Callable[[], bool] | None,
    *,
    phase: str,
) -> None:
    if validate_current is None:
        return
    try:
        current = bool(validate_current())
    except Exception as exc:
        raise StaleCorrectionJob(
            f"Could not validate correction job during {phase}: {exc}"
        ) from exc
    if not current:
        raise StaleCorrectionJob(
            f"Correction job is no longer current during {phase}"
        )


def _validate_authoritative_revision(
    sid: str,
    expected_revision: int,
) -> dict:
    audit = store.audit(sid)
    stored = audit.get("authoritative_revision")
    if stored is None:
        raise StaleCorrectionJob(
            "Session has no authoritative mask revision"
        )
    if int(stored) != int(expected_revision):
        raise StaleCorrectionJob(
            "Correction job is stale: expected authoritative revision "
            f"{expected_revision}, found {stored}"
        )
    return audit


def _prepare_staging_directory(
    directory: Path,
    *,
    job_id: str | None,
    authoritative_revision: int,
) -> Path:
    identity = job_id or uuid.uuid4().hex
    safe_identity = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in str(identity)
    )
    staging = directory / (
        f".correction-r{authoritative_revision}-{safe_identity}.staging"
    )
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=False, exist_ok=False)
    return staging


def _write_pixel_diagnostics(
    staging: Path,
    *,
    observed: np.ndarray,
    eligible: np.ndarray,
    clean_mask: np.ndarray,
    probability: np.ndarray,
    p_annotation: np.ndarray,
    a1: np.ndarray,
    paper: np.ndarray,
    a5_n88: np.ndarray,
) -> int:
    fields = [
        "y",
        "x",
        "cleanup_probability",
        "clean_decision",
        "yolo_confidence",
        "observed_byte",
        "a1_byte",
        "paper_byte",
        "a5_n88_byte",
    ]
    all_path = staging / "a5_n88_live_pixel_diagnostics.csv"
    clean_path = staging / "a5_n88_final_clean_diagnostics.csv"
    ys, xs = np.where(eligible)
    clean_rows = 0

    with all_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as all_handle, clean_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as clean_handle:
        all_writer = csv.DictWriter(all_handle, fieldnames=fields)
        clean_writer = csv.DictWriter(clean_handle, fieldnames=fields)
        all_writer.writeheader()
        clean_writer.writeheader()

        for y, x in zip(ys, xs):
            row = {
                "y": int(y),
                "x": int(x),
                "cleanup_probability": float(probability[y, x]),
                "clean_decision": bool(clean_mask[y, x]),
                "yolo_confidence": float(p_annotation[y, x]),
                "observed_byte": int(observed[y, x]),
                "a1_byte": int(a1[y, x]),
                "paper_byte": int(paper[y, x]),
                "a5_n88_byte": int(a5_n88[y, x]),
            }
            all_writer.writerow(row)
            if clean_mask[y, x]:
                clean_writer.writerow(row)
                clean_rows += 1

    return clean_rows


def _promote_outputs(
    staging: Path,
    directory: Path,
) -> dict[str, str]:
    missing = [
        name
        for name in CORRECTION_OUTPUT_FILES
        if not (staging / name).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"Correction staging omitted required outputs: {missing}"
        )

    hashes = {
        name: sha256_file(staging / name)
        for name in CORRECTION_OUTPUT_FILES
    }

    # Each file replacement is atomic. HeavyWorker must not mark the page
    # SUCCEEDED until this function returns. Consumers should expose results
    # only when QueueStore says SUCCEEDED, so a failed promotion cannot be
    # mistaken for a completed correction.
    for name in CORRECTION_OUTPUT_FILES:
        os.replace(staging / name, directory / name)

    return hashes


def run_correction_stage(
    sid: str,
    *,
    authoritative_revision: int,
    a1_operator: A1Operator,
    a5_n88_runner: A5N88Runner,
    job_id: str | None = None,
    worker_id: str | None = None,
    validate_current: Callable[[], bool] | None = None,
) -> dict:
    """Run the synchronous HeavyWorker correction job.

    HeavyWorker is responsible for claiming the durable queue job, setting the
    page to RUNNING, supplying the queued authoritative revision, and recording
    SUCCEEDED or FAILED after this function returns or raises.

    validate_current, when supplied by HeavyWorker, must return True only while
    the job still belongs to a live batch and the page remains authorised at the
    same correction generation. It is checked before model work and again
    immediately before output publication.
    """



    directory = store.folder(sid)
    staging: Path | None = None

    _check_job_current(validate_current, phase="startup")
    _validate_authoritative_revision(sid, authoritative_revision)

    try:
        session = store.load(sid)
        observed = require_image(
            session.get("gray"),
            "observed session page",
        )

        frozen_path = directory / "reviewed_authoritative_seed_mask.png"
        if not frozen_path.is_file():
            raise RuntimeError(
                "Reviewed authoritative seed mask does not exist"
            )

        reviewed_seed = cv2.imread(
            str(frozen_path),
            cv2.IMREAD_GRAYSCALE,
        )
        reviewed_seed = require_image(
            reviewed_seed,
            "reviewed authoritative seed",
            observed.shape,
        )
        reviewed_seed = binary_u8(reviewed_seed > 0)

        p_annotation = np.asarray(
            session.get("confidence"),
            dtype=np.float32,
        )
        if p_annotation.shape != observed.shape:
            raise RuntimeError("YOLO confidence map shape mismatch")
        if not np.isfinite(p_annotation).all():
            raise RuntimeError("YOLO confidence map contains non-finite values")
        if p_annotation.size and (
            float(np.min(p_annotation)) < 0.0
            or float(np.max(p_annotation)) > 1.0
        ):
            raise RuntimeError(
                "YOLO confidence map is outside the expected [0, 1] range"
            )

        staging = _prepare_staging_directory(
            directory,
            job_id=job_id,
            authoritative_revision=authoritative_revision,
        )

        _check_job_current(validate_current, phase="before model execution")
        _validate_authoritative_revision(sid, authoritative_revision)

        a1_started = time.perf_counter()

        a1_result = a1_operator.run(
            observed=observed,
            reviewed_seed=reviewed_seed,
            page=sid,
        )

        a1_seconds = time.perf_counter() - a1_started

        if not isinstance(a1_result, dict):
            raise RuntimeError("A1 operator returned a non-dictionary result")

        mask = require_bool_mask(
            a1_result.get("mask"),
            "authoritative mask",
            observed.shape,
        )
        routes = a1_result.get("routes")
        if not isinstance(routes, dict):
            raise RuntimeError("A1 result omitted routing maps")

        ambiguous = require_bool_mask(
            routes.get("ambiguous"),
            "V7.8 AMBIGUOUS",
            observed.shape,
        )
        horizontal = require_bool_mask(
            routes.get("horizontal"),
            "horizontal support",
            observed.shape,
        )
        vertical = require_bool_mask(
            routes.get("vertical"),
            "vertical support",
            observed.shape,
        )
        compact = require_bool_mask(
            routes.get("compact"),
            "compact support",
            observed.shape,
        )
        paper = require_image(
            a1_result.get("paper"),
            "paper estimate",
            observed.shape,
        )
        a1 = require_image(
            a1_result.get("a1"),
            "Notebook 87 A1",
            observed.shape,
        )

        a5_started = time.perf_counter()

        n88 = a5_n88_runner.run(
            observed=observed,
            a1_output=a1,
            authoritative_mask=mask,
            ambiguous_mask=ambiguous,
            paper_estimate=paper,
            horizontal_support=horizontal,
            vertical_support=vertical,
            compact_support=compact,
            p_annotation=p_annotation,
            p_print_value=np.zeros(observed.shape, np.float32),
            p_print_available=np.zeros(observed.shape, np.float32),
            eligible_mask=mask & ambiguous,
        )

        a5_seconds = time.perf_counter() - a5_started

        log.info(
            "Correction timings page=%s A1=%.3fs A5-N88=%.3fs "
            "mask_pixels=%d eligible_pixels=%d",
            sid,
            a1_seconds,
            a5_seconds,
            int(mask.sum()),
            int((mask & ambiguous).sum()),
        )

        result = dict(a1_result)
        result.update(
            {
                "a5_n88": n88.output,
                "eligible_a5_n88": n88.eligible_mask,
                "cleanup_probability": n88.cleanup_probability,
                "fold_probability_min": n88.fold_probability_min,
                "fold_probability_max": n88.fold_probability_max,
                "fold_probability_std": n88.fold_probability_std,
                "clean_mask": n88.clean_mask,
                "a5_n88_diagnostics": n88.diagnostics,
                "a5_n88_fold_files": n88.fold_files,
            }
        )
        result = validate_operational_result(observed, result)

        operational = result["operational"]
        a5_n88 = result["a5_n88"]
        clean_mask = result["clean_mask"]
        eligible = result["eligible_a5_n88"]
        probability = result["cleanup_probability"]

        overlay_image = a5_n88_decision_overlay(
            observed,
            clean_mask,
            eligible,
        )

        write_png(staging / "a1_corrected.png", a1)
        write_png(staging / "a5_n88_corrected.png", a5_n88)
        write_png(staging / "operational_corrected.png", operational)
        np.save(staging / "p_annotation.npy", np.asarray(p_annotation, dtype=np.float32), allow_pickle=False)
        write_png(
            staging / "a5_n88_decision_overlay.png",
            overlay_image,
        )

        clean_rows = _write_pixel_diagnostics(
            staging,
            observed=observed,
            eligible=eligible,
            clean_mask=clean_mask,
            probability=probability,
            p_annotation=p_annotation,
            a1=a1,
            paper=paper,
            a5_n88=a5_n88,
        )

        diagnostic_manifest = {
            "created_utc": utc_now(),
            "session_id": sid,
            "job_id": job_id,
            "worker_id": worker_id,
            "authoritative_revision": int(authoritative_revision),
            "policy_id": A5_N88_POLICY_ID,
            "page_shape": list(observed.shape),
            "channel_order": A5_N88_CHANNEL_ORDER,
            "ensemble_reducer": "mean",
            "clean_threshold": 0.995,
            "minimum_clean_run": 2,
            "eligible_rows": int(eligible.sum()),
            "final_clean_rows": int(clean_rows),
            "fold_files": list(n88.fold_files),
            "diagnostics": n88.diagnostics,
        }
        write_json_atomic(
            staging / "a5_n88_diagnostic_export_manifest.json",
            diagnostic_manifest,
        )

        audit = {
            "created_utc": utc_now(),
            "session_id": sid,
            "job_id": job_id,
            "worker_id": worker_id,
            "authoritative_revision": int(authoritative_revision),
            "app_version": APP_VERSION,
            "correction_contract": CORRECTION_CONTRACT,
            "v7_8_policy_id": V78_POLICY_ID,
            "a1_policy_id": result.get("a1_policy_id", A1_POLICY_ID),
            "a5_n88_policy_id": A5_N88_POLICY_ID,
            "a5_n88_action": (
                "REPLACE_SELECTED_A1_PIXEL_WITH_LOCAL_PAPER_ESTIMATE"
            ),
            "a5_n88_fallback": "Notebook87 A1",
            "operational_output_stage": result["operational_stage"],
            "a5_n88_applied_to_operational_output": bool(
                A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
            ),
            "observed_array_sha256": array_sha256(observed),
            "authoritative_seed_file_sha256": sha256_file(frozen_path),
            "authoritative_mask_array_sha256": array_sha256(mask.astype(np.uint8)),
            "confidence_array_sha256": array_sha256(p_annotation),
            "operational_array_sha256": array_sha256(operational),
            "prepared_mask_pixels": int(mask.sum()),
            "ambiguous_pixels": int(ambiguous.sum()),
            "a5_n88_eligible_pixels": int(eligible.sum()),
            "a5_n88_final_clean_pixels": int(clean_mask.sum()),
            "a5_n88_changed_from_a1_pixels": int(np.sum(a5_n88 != a1)),
            "a5_n88_outside_mask_drift": int(
                np.sum(a5_n88[~mask] != observed[~mask])
            ),
            "operational_outside_mask_drift": int(
                np.sum(operational[~mask] != observed[~mask])
            ),
            "a5_n88_non_clean_a1_regression": int(
                np.sum(a5_n88[~clean_mask] != a1[~clean_mask])
            ),
            "a5_n88_clean_not_equal_paper": int(
                np.sum(a5_n88[clean_mask] != paper[clean_mask])
            ),
            "clean_image_used_at_runtime": False,
            "notebook88_alpha_test": True,
            "publication_state": "STAGED",
        }

        zero_fields = [
            "a5_n88_outside_mask_drift",
            "operational_outside_mask_drift",
            "a5_n88_non_clean_a1_regression",
            "a5_n88_clean_not_equal_paper",
        ]
        failures = {
            key: audit[key]
            for key in zero_fields
            if audit[key] != 0
        }
        if failures:
            raise RuntimeError(
                "A5-N88 correction contract failed: "
                + json.dumps(failures, sort_keys=True)
            )

        write_json_atomic(
            staging / "operational_correction_audit.json",
            audit,
        )

        # HeavyWorker may have received deletion/invalidation while model work
        # was running. Nothing becomes visible as a successful result until the
        # job and authoritative revision pass this final gate.
        _check_job_current(validate_current, phase="before publication")
        _validate_authoritative_revision(sid, authoritative_revision)

        published_hashes = _promote_outputs(staging, directory)
        staging.rmdir()
        staging = None

        failure_path = directory / "correction_failure.json"
        if failure_path.exists():
            failure_path.unlink()

        audit["publication_state"] = "PUBLISHED"
        audit["published_utc"] = utc_now()
        audit["published_file_sha256"] = published_hashes
        write_json_atomic(
            directory / "operational_correction_audit.json",
            audit,
        )
        return audit

    except Exception as exc:
        failure = {
            "utc": utc_now(),
            "session_id": sid,
            "job_id": job_id,
            "worker_id": worker_id,
            "authoritative_revision": int(authoritative_revision),
            "contract": CORRECTION_CONTRACT,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "stale_job": isinstance(exc, StaleCorrectionJob),
            "staging_directory": str(staging) if staging is not None else None,
        }
        write_json_atomic(
            directory / "correction_failure.json",
            failure,
        )
        raise

    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
