from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import store
from .a1_operator import A1Operator
from .a5_n88_operator import A5N88Config, run_a5_n88


APP_VERSION = "4.8.0-alpha-n88"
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
    return result


def require_bool_mask(
    value: np.ndarray | None,
    name: str,
    expected_shape: tuple[int, int],
) -> np.ndarray:
    return require_image(value, name, expected_shape).astype(bool)


def write_png(path: Path, image: np.ndarray) -> None:
    value = np.asarray(image)
    if value.dtype == bool:
        value = binary_u8(value)
    elif value.dtype != np.uint8:
        value = np.clip(value, 0, 255).astype(np.uint8)
    value = np.ascontiguousarray(value)
    if not cv2.imwrite(str(path), value):
        raise RuntimeError(f"Could not write image: {path}")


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

    base = cv2.cvtColor(observed, cv2.COLOR_GRAY2BGR)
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
    ambiguous = require_bool_mask(
        routes["ambiguous"],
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

    operational = (
        a5_n88.copy()
        if A5_N88_APPLY_TO_OPERATIONAL_OUTPUT
        else a1.copy()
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


def run_correction_stage(
    sid: str,
    *,
    a1_operator: A1Operator,
    a5_n88_config: A5N88Config,
) -> dict:
    """Run A1 plus A5-N88 from the frozen authoritative mask."""
    session = store.load(sid)
    directory = store.folder(sid)

    observed = require_image(session["gray"], "observed session page")
    frozen_path = directory / "reviewed_authoritative_seed_mask.png"
    reviewed_seed = cv2.imread(str(frozen_path), cv2.IMREAD_GRAYSCALE)
    reviewed_seed = require_image(
        reviewed_seed,
        "reviewed authoritative seed",
        observed.shape,
    )

    try:
        a1_result = a1_operator.run(
            observed=observed,
            reviewed_seed=reviewed_seed,
            page=sid,
        )
        mask = require_bool_mask(
            a1_result["mask"],
            "authoritative mask",
            observed.shape,
        )
        routes = a1_result["routes"]
        ambiguous = require_bool_mask(
            routes["ambiguous"],
            "V7.8 AMBIGUOUS",
            observed.shape,
        )
        horizontal = require_bool_mask(
            routes["horizontal"],
            "horizontal support",
            observed.shape,
        )
        vertical = require_bool_mask(
            routes["vertical"],
            "vertical support",
            observed.shape,
        )
        compact = require_bool_mask(
            routes["compact"],
            "compact support",
            observed.shape,
        )
        paper = require_image(
            a1_result["paper"],
            "paper estimate",
            observed.shape,
        )
        a1 = require_image(
            a1_result["a1"],
            "Notebook 87 A1",
            observed.shape,
        )

        p_annotation = np.asarray(
            session["confidence"],
            dtype=np.float32,
        )
        if p_annotation.shape != observed.shape:
            raise RuntimeError("YOLO confidence map shape mismatch")

        n88 = run_a5_n88(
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
            config=a5_n88_config,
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

        write_png(directory / "a1_corrected.png", a1)
        write_png(directory / "a5_n88_corrected.png", a5_n88)
        write_png(directory / "operational_corrected.png", operational)
        write_png(directory / "a5_n88_decision_overlay.png", overlay_image)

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
        all_path = directory / "a5_n88_live_pixel_diagnostics.csv"
        clean_path = directory / "a5_n88_final_clean_diagnostics.csv"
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

        diagnostic_manifest = {
            "created_utc": utc_now(),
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
        (
            directory / "a5_n88_diagnostic_export_manifest.json"
        ).write_text(
            json.dumps(diagnostic_manifest, indent=2),
            encoding="utf-8",
        )

        audit = {
            "created_utc": utc_now(),
            "session_id": sid,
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
            "prepared_mask_pixels": int(mask.sum()),
            "ambiguous_pixels": int(ambiguous.sum()),
            "a5_n88_eligible_pixels": int(eligible.sum()),
            "a5_n88_final_clean_pixels": int(clean_mask.sum()),
            "a5_n88_changed_from_a1_pixels": int(np.sum(a5_n88 != a1)),
            "a5_n88_outside_mask_drift": int(
                np.sum(a5_n88[~mask] != observed[~mask])
            ),
            "a5_n88_non_clean_a1_regression": int(
                np.sum(a5_n88[~clean_mask] != a1[~clean_mask])
            ),
            "a5_n88_clean_not_equal_paper": int(
                np.sum(a5_n88[clean_mask] != paper[clean_mask])
            ),
            "clean_image_used_at_runtime": False,
            "notebook88_alpha_test": True,
        }
        zero_fields = [
            "a5_n88_outside_mask_drift",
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

        (directory / "operational_correction_audit.json").write_text(
            json.dumps(audit, indent=2),
            encoding="utf-8",
        )
        return audit

    except Exception as exc:
        failure = {
            "utc": utc_now(),
            "session_id": sid,
            "contract": CORRECTION_CONTRACT,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        (directory / "correction_failure.json").write_text(
            json.dumps(failure, indent=2),
            encoding="utf-8",
        )
        raise
