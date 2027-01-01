"""Alpha-only wrapper for the Notebook 88 contextual safe-cleanup CNN ensemble."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import cv2
import joblib
import numpy as np
import torch
from torch import nn


Array = np.ndarray
PathLike = Union[str, Path]


DEFAULT_CHANNELS: Tuple[str, ...] = (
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


@dataclass(frozen=True)
class A5N88Config:
    bundle_dir: PathLike = Path("frozen/a5_notebook88")
    patch_size: int = 33
    batch_size: int = 512
    clean_threshold: float = 0.995
    minimum_clean_run: int = 2
    ensemble_reducer: str = "mean"
    device: Optional[str] = None
    channel_names: Tuple[str, ...] = DEFAULT_CHANNELS


@dataclass
class A5N88Result:
    output: Array
    clean_mask: Array
    eligible_mask: Array
    cleanup_probability: Array
    fold_probability_min: Array
    fold_probability_max: Array
    fold_probability_std: Array
    fold_files: Tuple[str, ...]
    diagnostics: Dict[str, object]


class Notebook88CNN(nn.Module):
    def __init__(self, input_channels: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(input_channels, 24, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(24),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(48),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x).flatten(1))


def _as_gray_u8(
    name: str,
    value: Array,
    shape: Optional[Tuple[int, int]] = None,
) -> Array:
    array = np.asarray(value)

    if array.ndim == 3:
        if array.shape[2] == 4:
            array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
        else:
            array = cv2.cvtColor(array.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    if array.ndim != 2:
        raise ValueError(
            f"{name} must be a 2-D greyscale array; got shape {array.shape}."
        )

    if shape is not None and array.shape != shape:
        raise ValueError(
            f"{name} shape {array.shape} does not match required shape {shape}."
        )

    if array.dtype != np.uint8:
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains non-finite values.")
        array = np.clip(np.rint(array), 0, 255).astype(np.uint8)

    return array


def _as_bool(
    name: str,
    value: Array,
    shape: Tuple[int, int],
) -> Array:
    array = np.asarray(value)

    if array.shape != shape:
        raise ValueError(
            f"{name} shape {array.shape} does not match required shape {shape}."
        )

    return array.astype(bool)


def _as_probability(
    name: str,
    value: Array,
    shape: Tuple[int, int],
) -> Array:
    array = np.asarray(value, dtype=np.float32)

    if array.shape != shape:
        raise ValueError(
            f"{name} shape {array.shape} does not match required shape {shape}."
        )

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values.")

    if array.min(initial=0.0) < 0.0 or array.max(initial=0.0) > 1.0:
        raise ValueError(f"{name} must be in [0, 1].")

    return array


def _premove_channels(value: Array, available: Array, shape: Tuple[int, int]) -> Tuple[Array, Array]:
    values = _as_probability("p_remove_value", value, shape)
    availability = np.asarray(available)
    if availability.shape != shape or not np.isin(availability, (0, 1)).all():
        raise ValueError("p_remove_available must be a binary array matching the page.")
    availability = availability.astype(bool)
    if np.any(values[~availability] != 0):
        raise ValueError("p_remove_value must be zero where it is unavailable.")
    return values, availability


def _read_channel_schema(
    bundle: Path,
    fallback: Sequence[str],
) -> Tuple[str, ...]:
    candidates = (
        bundle / "channel_schema.json",
        bundle / "inputs" / "channel_schema.json",
    )

    for path in candidates:
        if not path.exists():
            continue

        obj = json.loads(path.read_text(encoding="utf-8"))
        channels = (
            obj.get("channels")
            or obj.get("ordered_channels")
            or obj.get("channel_names")
        )

        if channels:
            return tuple(str(channel) for channel in channels)

    return tuple(fallback)


def _fold_number(path: Path) -> int:
    match = re.search(
        r"fold[_-]?(\d+)",
        path.name,
        flags=re.IGNORECASE,
    )

    if not match:
        raise ValueError(
            f"Cannot determine fold number from {path.name!r}."
        )

    return int(match.group(1))


def _inventory_paths(
    bundle: Path,
    subdir: str,
    suffix: str,
    inventory_name: str,
) -> Sequence[Path]:
    folder = bundle / subdir

    if not folder.exists():
        raise FileNotFoundError(
            f"Missing Notebook 88 directory: {folder}"
        )

    inventory_candidates = (
        bundle / inventory_name,
        bundle / "audit" / inventory_name,
    )

    for inventory in inventory_candidates:
        if not inventory.exists():
            continue

        rows = list(
            csv.DictReader(
                inventory.open(
                    "r",
                    encoding="utf-8-sig",
                    newline="",
                )
            )
        )

        names = []

        for row in rows:
            for key in (
                "checkpoint",
                "joblib",
                "path",
                "file",
                "filename",
                "source_file",
            ):
                raw = row.get(key)

                if raw and str(raw).lower().endswith(suffix):
                    names.append(Path(str(raw)).name)
                    break

        paths = [folder / name for name in names]

        if paths and all(path.exists() for path in paths):
            return sorted(paths, key=_fold_number)

    paths = sorted(folder.glob(f"*{suffix}"), key=_fold_number)

    if not paths:
        raise FileNotFoundError(
            f"No {suffix} files found in {folder}"
        )

    return paths


def _extract_state_dict(
    checkpoint: object,
) -> Mapping[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        for key in ("state_dict", "model_state_dict"):
            candidate = checkpoint.get(key)

            if isinstance(candidate, Mapping):
                return candidate

        if checkpoint and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        ):
            return checkpoint  # type: ignore[return-value]

    raise ValueError(
        "Checkpoint is not a plain state_dict or supported "
        "wrapper dictionary."
    )


def _normalise_state_keys(
    state: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    output = {}

    for key, value in state.items():
        normalised_key = str(key)

        for prefix in ("module.", "model."):
            if normalised_key.startswith(prefix):
                normalised_key = normalised_key[len(prefix):]

        output[normalised_key] = value

    return output


def _build_channels(
    observed: Array,
    authoritative_mask: Array,
    ambiguous: Array,
    paper: Array,
    horizontal: Array,
    vertical: Array,
    compact: Array,
    p_annotation: Array,
    p_print_value: Array,
    p_print_available: Array,
    channel_names: Sequence[str],
    depth_divisor: Optional[float] = None,
    p_remove_value: Optional[Array] = None,
    p_remove_available: Optional[Array] = None,
) -> Dict[str, Array]:
    shape = observed.shape
    mask = authoritative_mask.astype(bool)
    paper_safe = np.maximum(paper, 1)

    norm = (
        cv2.divide(
            observed,
            paper_safe,
            scale=255,
        ).astype(np.float32)
        / 255.0
    )

    depth = cv2.distanceTransform(
        mask.astype(np.uint8),
        cv2.DIST_L2,
        5,
    ).astype(np.float32)

    if depth_divisor is None:
        max_depth = float(depth.max())
        if max_depth > 0:
            depth /= max_depth
    else:
        depth = np.clip(depth / depth_divisor, 0.0, 1.0)

    edge = (
        cv2.Canny(observed, 70, 170) > 0
    ).astype(np.float32)

    all_channels: Dict[str, Array] = {
        "obs": observed.astype(np.float32) / 255.0,
        "observed": observed.astype(np.float32) / 255.0,
        "norm": norm,
        "normalised": norm,
        "normalized": norm,
        "local_normalised": norm,
        "local_normalized": norm,
        "mask": mask.astype(np.float32),
        "reviewed_mask": mask.astype(np.float32),
        "authoritative_mask": mask.astype(np.float32),
        "depth": depth,
        "mask_depth": depth,
        "ambiguous": ambiguous.astype(np.float32),
        "p_annotation": p_annotation.astype(np.float32),
        "p_print_value": p_print_value.astype(np.float32),
        "p_print": p_print_value.astype(np.float32),
        "p_print_available": p_print_available.astype(np.float32),
        "edge": edge,
        "horizontal": horizontal.astype(np.float32),
        "horizontal_support": horizontal.astype(np.float32),
        "vertical": vertical.astype(np.float32),
        "vertical_support": vertical.astype(np.float32),
        "compact": compact.astype(np.float32),
        "compact_support": compact.astype(np.float32),
    }

    if "p_remove_value" in channel_names or "p_remove_available" in channel_names:
        if p_remove_value is None or p_remove_available is None:
            raise ValueError("p_remove-aware N88 requires probability and availability channels.")
        values, available = _premove_channels(p_remove_value, p_remove_available, shape)
        all_channels["p_remove_value"] = values
        all_channels["p_remove_available"] = available.astype(np.float32)

    missing = [
        name
        for name in channel_names
        if name not in all_channels
    ]

    if missing:
        raise RuntimeError(
            f"Unsupported Notebook 88 channel name(s): {missing}"
        )

    for name in channel_names:
        if (
            all_channels[name].shape != shape
            or not np.isfinite(all_channels[name]).all()
        ):
            raise RuntimeError(f"Invalid channel {name!r}.")

    return all_channels


def _extract_patches(
    channels: Mapping[str, Array],
    names: Sequence[str],
    ys: Array,
    xs: Array,
    patch: int,
) -> Array:
    if patch % 2 != 1:
        raise ValueError("patch_size must be odd.")

    half = patch // 2

    padded = {
        name: np.pad(
            channels[name],
            half,
            mode="reflect",
        )
        for name in names
    }

    return np.stack(
        [
            np.stack(
                [
                    padded[name][
                        int(y):int(y) + patch,
                        int(x):int(x) + patch,
                    ]
                    for name in names
                ]
            )
            for y, x in zip(ys, xs)
        ],
        axis=0,
    ).astype(np.float32)


def _predict_raw(
    model: nn.Module,
    patches: Array,
    batch_size: int,
    device: str,
) -> Array:
    output = []

    model.eval()

    with torch.inference_mode():
        for start in range(0, len(patches), batch_size):
            batch = torch.from_numpy(
                patches[start:start + batch_size]
            ).to(device)

            probabilities = torch.softmax(
                model(batch),
                dim=1,
            )[:, 1]

            output.append(
                probabilities.detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

    if not output:
        return np.empty(0, dtype=np.float64)

    return np.concatenate(output)


def _calibrate(
    calibrator: object,
    raw_probability: Array,
) -> Array:
    if hasattr(calibrator, "predict"):
        calibrated = calibrator.predict(raw_probability)
    elif hasattr(calibrator, "transform"):
        calibrated = calibrator.transform(raw_probability)
    else:
        raise TypeError(
            "Unsupported calibrator type: "
            f"{type(calibrator).__name__}"
        )

    calibrated = np.asarray(
        calibrated,
        dtype=np.float64,
    )

    if (
        calibrated.shape != raw_probability.shape
        or not np.isfinite(calibrated).all()
    ):
        raise RuntimeError(
            "Calibrator returned invalid probabilities."
        )

    return np.clip(calibrated, 0.0, 1.0)


def _remove_small_runs(
    mask: Array,
    minimum_run: int,
) -> Tuple[Array, int]:
    mask = mask.astype(bool)

    if minimum_run <= 1 or not mask.any():
        return mask, 0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        8,
    )

    keep = np.zeros_like(mask)
    demoted = 0

    for component_id in range(1, count):
        area = int(
            stats[
                component_id,
                cv2.CC_STAT_AREA,
            ]
        )

        component = labels == component_id

        if area >= minimum_run:
            keep[component] = True
        else:
            demoted += area

    return keep, demoted


class A5N88Runner:
    """Loads the Notebook 88 fold ensemble once and processes many pages."""

    def __init__(self, config: Optional[A5N88Config] = None):
        self.config = config or A5N88Config()

        if self.config.patch_size % 2 != 1:
            raise ValueError("patch_size must be odd.")

        if self.config.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.bundle = Path(self.config.bundle_dir)

        if not self.bundle.exists():
            raise FileNotFoundError(
                f"Notebook 88 bundle not found: {self.bundle}"
            )

        self.channel_names = _read_channel_schema(
            self.bundle,
            self.config.channel_names,
        )

        remove_channels = {"p_remove_value", "p_remove_available"}
        valid_legacy = len(self.channel_names) == 12 and not remove_channels.intersection(self.channel_names)
        valid_remove = len(self.channel_names) == 14 and remove_channels.issubset(self.channel_names)
        if len(set(self.channel_names)) != len(self.channel_names) or not (valid_legacy or valid_remove):
            raise RuntimeError(
                "Notebook 88 requires 12 legacy channels or 14 channels including "
                "p_remove_value and p_remove_available."
            )

        model_paths = _inventory_paths(
            self.bundle,
            "models",
            ".pt",
            "model_inventory.csv",
        )
        calibrator_paths = _inventory_paths(
            self.bundle,
            "calibrators",
            ".joblib",
            "calibrator_inventory.csv",
        )

        model_by_fold = {
            _fold_number(path): path
            for path in model_paths
        }
        calibrator_by_fold = {
            _fold_number(path): path
            for path in calibrator_paths
        }

        if set(model_by_fold) != set(calibrator_by_fold):
            raise RuntimeError(
                "Model/calibrator fold mismatch: "
                f"models={sorted(model_by_fold)}, "
                f"calibrators={sorted(calibrator_by_fold)}"
            )

        self.device = (
            self.config.device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        self.models: Dict[int, Notebook88CNN] = {}
        self.calibrators: Dict[int, object] = {}
        self.fold_files: Dict[int, str] = {}

        for fold in sorted(model_by_fold):
            model_path = model_by_fold[fold]
            calibrator_path = calibrator_by_fold[fold]

            checkpoint = torch.load(
                model_path,
                map_location="cpu",
                weights_only=False,
            )
            state = _normalise_state_keys(
                _extract_state_dict(checkpoint)
            )

            model = Notebook88CNN(
                input_channels=len(self.channel_names)
            )
            model.load_state_dict(state, strict=True)
            model.to(self.device)
            model.eval()

            self.models[fold] = model
            self.calibrators[fold] = joblib.load(
                calibrator_path
            )
            self.fold_files[fold] = (
                f"fold{fold}:"
                f"{model_path.name}|{calibrator_path.name}"
            )

    def run(
        self,
        observed: Array,
        a1_output: Array,
        authoritative_mask: Array,
        ambiguous_mask: Array,
        paper_estimate: Array,
        horizontal_support: Array,
        vertical_support: Array,
        compact_support: Array,
        p_annotation: Array,
        p_print_value: Optional[Array] = None,
        p_print_available: Optional[Array] = None,
        eligible_mask: Optional[Array] = None,
        reviewed_mask: Optional[Array] = None,
        p_remove_value: Optional[Array] = None,
        p_remove_available: Optional[Array] = None,
    ) -> A5N88Result:
        observed = _as_gray_u8("observed", observed)
        shape = observed.shape

        a1 = _as_gray_u8(
            "a1_output",
            a1_output,
            shape,
        )
        paper = _as_gray_u8(
            "paper_estimate",
            paper_estimate,
            shape,
        )
        authority = _as_bool(
            "authoritative_mask",
            authoritative_mask,
            shape,
        )
        channel_mask = authority if reviewed_mask is None else _as_bool(
            "reviewed_mask",
            reviewed_mask,
            shape,
        )
        ambiguous = _as_bool(
            "ambiguous_mask",
            ambiguous_mask,
            shape,
        )
        horizontal = _as_bool(
            "horizontal_support",
            horizontal_support,
            shape,
        )
        vertical = _as_bool(
            "vertical_support",
            vertical_support,
            shape,
        )
        compact = _as_bool(
            "compact_support",
            compact_support,
            shape,
        )
        p_ann = _as_probability(
            "p_annotation",
            p_annotation,
            shape,
        )

        if "p_remove_value" in self.channel_names:
            if p_remove_value is None or p_remove_available is None:
                raise ValueError("p_remove-aware N88 requires probability and availability channels.")
            p_remove_value, p_remove_available = _premove_channels(
                p_remove_value, p_remove_available, shape)

        if p_print_value is None:
            p_print = np.zeros(shape, dtype=np.float32)
        else:
            p_print = _as_probability(
                "p_print_value",
                p_print_value,
                shape,
            )

        if p_print_available is None:
            p_print_available_value = np.zeros(
                shape,
                dtype=np.float32,
            )
        else:
            p_print_available_value = _as_probability(
                "p_print_available",
                p_print_available,
                shape,
            )

        if eligible_mask is None:
            eligible = authority & ambiguous
        else:
            eligible = _as_bool(
                "eligible_mask",
                eligible_mask,
                shape,
            )

        if np.any(eligible & ~authority):
            raise ValueError(
                "eligible_mask contains pixels outside authoritative_mask."
            )

        if np.any(eligible & ~ambiguous):
            raise ValueError(
                "eligible_mask contains pixels outside ambiguous_mask."
            )

        channel_paper = paper
        channel_support = (horizontal, vertical, compact)
        if reviewed_mask is not None:
            from app.a5_dataset_release.n88_dataset_builder import background, support

            channel_paper = background(observed, channel_mask)
            channel_support = support(observed, channel_mask)

        ys, xs = np.where(eligible)

        probability = np.full(
            shape,
            np.nan,
            dtype=np.float32,
        )
        p_min = np.full(
            shape,
            np.nan,
            dtype=np.float32,
        )
        p_max = np.full(
            shape,
            np.nan,
            dtype=np.float32,
        )
        p_std = np.full(
            shape,
            np.nan,
            dtype=np.float32,
        )

        if len(ys) == 0:
            return A5N88Result(
                output=a1.copy(),
                clean_mask=np.zeros(shape, dtype=bool),
                eligible_mask=eligible,
                cleanup_probability=probability,
                fold_probability_min=p_min,
                fold_probability_max=p_max,
                fold_probability_std=p_std,
                fold_files=tuple(),
                diagnostics={
                    "eligible_pixels": 0,
                    "clean_pixels": 0,
                    "folds": 0,
                },
            )

        remove_args = {}
        if "p_remove_value" in self.channel_names:
            remove_args = {"p_remove_value": p_remove_value, "p_remove_available": p_remove_available}
        channels = _build_channels(
            observed,
            channel_mask,
            ambiguous,
            channel_paper,
            *channel_support,
            p_ann,
            p_print,
            p_print_available_value,
            self.channel_names,
            16.0 if reviewed_mask is not None else None,
            **remove_args,
        )

        fold_probabilities = []

        for fold in sorted(self.models):
            model = self.models[fold]
            calibrator = self.calibrators[fold]
            fold_chunks = []

            for start in range(
                0,
                len(ys),
                self.config.batch_size,
            ):
                end = min(
                    start + self.config.batch_size,
                    len(ys),
                )

                patches = _extract_patches(
                    channels,
                    self.channel_names,
                    ys[start:end],
                    xs[start:end],
                    self.config.patch_size,
                )

                raw = _predict_raw(
                    model,
                    patches,
                    self.config.batch_size,
                    self.device,
                )
                calibrated = _calibrate(
                    calibrator,
                    raw,
                )

                fold_chunks.append(calibrated)

            fold_probabilities.append(
                np.concatenate(fold_chunks)
            )

        fold_stack = np.stack(
            fold_probabilities,
            axis=0,
        )

        if self.config.ensemble_reducer == "mean":
            combined = fold_stack.mean(axis=0)
        elif self.config.ensemble_reducer == "median":
            combined = np.median(fold_stack, axis=0)
        elif self.config.ensemble_reducer == "minimum":
            combined = fold_stack.min(axis=0)
        else:
            raise ValueError(
                "ensemble_reducer must be "
                "'mean', 'median' or 'minimum'."
            )

        probability[ys, xs] = combined.astype(np.float32)
        p_min[ys, xs] = fold_stack.min(axis=0).astype(np.float32)
        p_max[ys, xs] = fold_stack.max(axis=0).astype(np.float32)
        p_std[ys, xs] = fold_stack.std(axis=0).astype(np.float32)

        provisional_clean = np.zeros(
            shape,
            dtype=bool,
        )
        provisional_clean[ys, xs] = (
            combined
            >= float(self.config.clean_threshold)
        )

        clean_mask, demoted = _remove_small_runs(
            provisional_clean,
            int(self.config.minimum_clean_run),
        )
        clean_mask &= eligible

        output = a1.copy()
        output[clean_mask] = paper[clean_mask]

        if not np.array_equal(
            output[~clean_mask],
            a1[~clean_mask],
        ):
            raise AssertionError(
                "A5-N88 changed A1 outside final CLEAN pixels."
            )

        if not np.array_equal(
            output[~authority],
            observed[~authority],
        ):
            raise AssertionError(
                "A5-N88 output differs from observed "
                "outside authoritative mask."
            )

        if np.any(clean_mask & ~eligible):
            raise AssertionError(
                "A5-N88 cleaned an ineligible pixel."
            )

        diagnostics: Dict[str, object] = {
            "bundle_dir": str(self.bundle),
            "device": self.device,
            "channels": list(self.channel_names),
            "patch_size": int(self.config.patch_size),
            "batch_size": int(self.config.batch_size),
            "folds": len(fold_stack),
            "ensemble_reducer": self.config.ensemble_reducer,
            "clean_threshold": float(
                self.config.clean_threshold
            ),
            "minimum_clean_run": int(
                self.config.minimum_clean_run
            ),
            "eligible_pixels": int(eligible.sum()),
            "provisional_clean_pixels": int(
                provisional_clean.sum()
            ),
            "singleton_or_short_run_demotions": int(demoted),
            "clean_pixels": int(clean_mask.sum()),
            "outside_mask_drift": int(
                np.sum(
                    output[~authority]
                    != observed[~authority]
                )
            ),
            "non_clean_a1_regression": int(
                np.sum(
                    output[~clean_mask]
                    != a1[~clean_mask]
                )
            ),
        }

        return A5N88Result(
            output=output,
            clean_mask=clean_mask,
            eligible_mask=eligible,
            cleanup_probability=probability,
            fold_probability_min=p_min,
            fold_probability_max=p_max,
            fold_probability_std=p_std,
            fold_files=tuple(
                self.fold_files[fold]
                for fold in sorted(self.models)
            ),
            diagnostics=diagnostics,
        )


def run_a5_n88(
    observed: Array,
    a1_output: Array,
    authoritative_mask: Array,
    ambiguous_mask: Array,
    paper_estimate: Array,
    horizontal_support: Array,
    vertical_support: Array,
    compact_support: Array,
    p_annotation: Array,
    p_print_value: Optional[Array] = None,
    p_print_available: Optional[Array] = None,
    eligible_mask: Optional[Array] = None,
    reviewed_mask: Optional[Array] = None,
    config: Optional[A5N88Config] = None,
    p_remove_value: Optional[Array] = None,
    p_remove_available: Optional[Array] = None,
) -> A5N88Result:
    """Compatibility wrapper that creates a runner for one page."""
    return A5N88Runner(config).run(
        observed=observed,
        a1_output=a1_output,
        authoritative_mask=authoritative_mask,
        ambiguous_mask=ambiguous_mask,
        paper_estimate=paper_estimate,
        horizontal_support=horizontal_support,
        vertical_support=vertical_support,
        compact_support=compact_support,
        p_annotation=p_annotation,
        p_print_value=p_print_value,
        p_print_available=p_print_available,
        eligible_mask=eligible_mask,
        reviewed_mask=reviewed_mask,
        p_remove_value=p_remove_value,
        p_remove_available=p_remove_available,
    )


__all__ = [
    "A5N88Config",
    "A5N88Result",
    "A5N88Runner",
    "Notebook88CNN",
    "run_a5_n88",
]