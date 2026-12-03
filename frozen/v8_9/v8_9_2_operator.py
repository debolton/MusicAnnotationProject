"""Unified V8.8 observed-print / SAFE_REMOVE operator with V8.9 Ring-2 extension.

V8.9.2 patch:
Add in extra returns to avoid a1 having to recompute 
    prepared_u8 = self._prepare_mask(seed_u8)
    telea = self._telea_reconstruct(...)
    rebuilt_baseline, routes = self._geometry_t80(...)
that have already been computed by v8_9_1

V8.9.1 patch:
- an authorised seed mask containing zero pixels is a valid no-op page;
- the corrected output is exactly the observed input;
- no model inference or reconstruction is performed for that page;
- the no-op is explicitly recorded in the audit output.

Runtime inputs: observed uint8 grayscale page + authoritative undilated seed mask.
Clean/truth prohibited.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import hashlib
import importlib.util
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

OPERATOR_VERSION = "8.9.2"
PARENT_OPERATOR_VERSION = "8.9"
OPERATOR_POLICY = "Notebook75_C1_PRESERVE_RING2"

MASK_DILATION = 2
CROP_MARGIN = 48
GEOMETRY_THRESHOLD = 80
BAND_WIDTH = 4
P_PRINT_BATCH = 512

EXPECTED_CHANNELS = [
    "obs",
    "norm",
    "mask",
    "depth",
    "horizontal",
    "vertical",
    "compact",
    "preserve",
    "remove",
    "ambiguous",
    "edge",
]

EXPECTED_PREDICTORS = [
    "observed_value",
    "normalised_value",
    "paper_value",
    "mask_depth",
    "boundary_distance",
    "distance_to_protected",
    "edge",
    "local_edge_fraction",
    "local_dark_fraction",
    "local_preserve_fraction",
    "local_remove_fraction",
    "local_ambiguous_fraction",
    "local_horizontal_fraction",
    "local_vertical_fraction",
    "local_compact_fraction",
    "p_print",
    "component_id",
]


def _require(value: Any, message: str) -> None:
    if not bool(value):
        raise RuntimeError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def _object_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _verify(path: Path, expected: str | None, label: str) -> None:
    _require(path.exists(), f"Missing {label}: {path}")
    if expected:
        _require(
            _sha256(path) == expected,
            f"{label} SHA-256 mismatch: {path}",
        )


def _load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        "v8_2f_p_print_provider",
        path,
    )
    _require(
        spec is not None and spec.loader is not None,
        f"Cannot import provider source: {path}",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _empty_features() -> pd.DataFrame:
    columns = [
        "page",
        "y",
        "x",
        *EXPECTED_PREDICTORS,
        "raw_remove_score",
        "p_remove",
        "safe_remove",
    ]
    return pd.DataFrame({column: pd.Series(dtype="object") for column in columns})


def binary(mask: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8)


def prepare_mask(
    seed: np.ndarray,
    dilation: int = MASK_DILATION,
) -> np.ndarray:
    output = binary(seed)
    if dilation > 0:
        output = cv2.dilate(
            output,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * dilation + 1, 2 * dilation + 1),
            ),
        )
    return output


def immutable(
    original: np.ndarray,
    candidate: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    output = original.copy()
    output[mask > 0] = candidate[mask > 0]
    _require(
        np.array_equal(output[mask == 0], original[mask == 0]),
        "Outside-mask immutability failure.",
    )
    return output


def padded_components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8),
        8,
    )
    height, width = mask.shape
    boxes: list[tuple[int, int, int, int]] = []

    for component_id in range(1, count):
        x, y, box_width, box_height, area = stats[component_id]
        if area >= 8:
            boxes.append(
                (
                    max(0, x - CROP_MARGIN),
                    max(0, y - CROP_MARGIN),
                    min(width, x + box_width + CROP_MARGIN),
                    min(height, y + box_height + CROP_MARGIN),
                )
            )

    changed = True
    while changed:
        changed = False
        merged: list[tuple[int, int, int, int]] = []
        while boxes:
            ax0, ay0, ax1, ay1 = boxes.pop()
            remainder: list[tuple[int, int, int, int]] = []
            for bx0, by0, bx1, by1 in boxes:
                overlaps = not (
                    ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0
                )
                if overlaps:
                    ax0 = min(ax0, bx0)
                    ay0 = min(ay0, by0)
                    ax1 = max(ax1, bx1)
                    ay1 = max(ay1, by1)
                    changed = True
                else:
                    remainder.append((bx0, by0, bx1, by1))
            boxes = remainder
            merged.append((ax0, ay0, ax1, ay1))
        boxes = merged

    return boxes


def telea_reconstruct(observed: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = observed.copy()
    for x0, y0, x1, y1 in padded_components(mask):
        image_crop = observed[y0:y1, x0:x1]
        mask_crop = mask[y0:y1, x0:x1]
        candidate = cv2.inpaint(
            image_crop,
            mask_crop,
            3,
            cv2.INPAINT_TELEA,
        )
        local = result[y0:y1, x0:x1]
        local[mask_crop > 0] = candidate[mask_crop > 0]
    return immutable(observed, result, mask)


def background_surface(
    observed: np.ndarray,
    mask: np.ndarray,
    sigma: float = 45.0,
) -> np.ndarray:
    masked = np.asarray(mask) > 0
    visible = (~masked) & (observed >= 200)
    numerator = cv2.GaussianBlur(
        observed.astype(np.float32) * visible,
        (0, 0),
        sigma,
    )
    denominator = cv2.GaussianBlur(
        visible.astype(np.float32),
        (0, 0),
        sigma,
    )
    fallback = cv2.GaussianBlur(observed, (0, 0), sigma)
    return np.clip(
        np.where(
            denominator > 0.02,
            numerator / np.maximum(denominator, 1e-4),
            fallback,
        ),
        0,
        255,
    ).astype(np.uint8)


def support_maps(
    observed: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dark = (observed < 190) & (mask == 0)
    horizontal = cv2.morphologyEx(
        dark.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((1, 35), np.uint8),
    ) > 0
    vertical = cv2.morphologyEx(
        dark.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        np.ones((15, 1), np.uint8),
    ) > 0

    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        dark.astype(np.uint8),
        8,
    )
    compact = np.zeros_like(dark)
    for component_id in range(1, count):
        _x, _y, width, height, area = stats[component_id]
        if 3 <= area <= 650 and width <= 40 and height <= 40:
            compact[labels == component_id] = True

    kernel = np.ones(
        (2 * BAND_WIDTH + 1, 2 * BAND_WIDTH + 1),
        np.uint8,
    )
    return (
        cv2.dilate(horizontal.astype(np.uint8), kernel) > 0,
        cv2.dilate(vertical.astype(np.uint8), kernel) > 0,
        cv2.dilate(compact.astype(np.uint8), kernel) > 0,
    )


def geometry_t80(
    observed: np.ndarray,
    mask: np.ndarray,
    telea: np.ndarray,
) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    paper = background_surface(observed, mask)
    normalised = cv2.divide(observed, np.maximum(paper, 1), scale=255)
    horizontal, vertical, compact = support_maps(observed, mask)
    inside = mask > 0
    preserve = (
        inside
        & (horizontal | vertical | compact)
        & (observed < 200)
    )
    remove = (
        inside
        & ~preserve
        & (observed >= GEOMETRY_THRESHOLD)
        & (normalised >= GEOMETRY_THRESHOLD)
    )
    ambiguous = inside & ~preserve & ~remove

    result = observed.copy()
    result[remove] = paper[remove]
    result[ambiguous] = telea[ambiguous]
    result[preserve] = observed[preserve]

    return immutable(observed, result, mask), {
        "preserve": preserve,
        "remove": remove,
        "ambiguous": ambiguous,
        "horizontal": horizontal,
        "vertical": vertical,
        "compact": compact,
        "paper": paper,
        "normalised": normalised,
    }


def frac(array: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    return cv2.blur(
        np.asarray(array).astype(np.float32),
        (kernel_size, kernel_size),
    )


def dist_to(mask: np.ndarray) -> np.ndarray:
    boolean_mask = np.asarray(mask, bool)
    if boolean_mask.any():
        return cv2.distanceTransform(
            (~boolean_mask).astype(np.uint8),
            cv2.DIST_L2,
            5,
        )
    return np.full(
        boolean_mask.shape,
        float(max(boolean_mask.shape)),
        np.float32,
    )


@dataclass(frozen=True)
class OperatorCapabilities:
    unseen_page_inference: bool = True
    registered_replay: bool = True
    requires_external_decisions: bool = False
    uses_clean_truth: bool = False
    requires_authoritative_seed_mask: bool = True


@dataclass
class PageResult:
    corrected: np.ndarray
    observed: np.ndarray
    authoritative_mask: np.ndarray
    baseline_v78: np.ndarray
    m3_mask: np.ndarray
    m5_remove_mask: np.ndarray
    safe_remove_mask: np.ndarray
    p_print: np.ndarray
    p_remove: np.ndarray
    reason_map: np.ndarray
    features: pd.DataFrame
    audit: Dict[str, Any]
    telea: np.ndarray
    baseline_routes: Dict[str, np.ndarray]


class V88Operator:
    def __init__(
        self,
        p_print_bundle: str | Path,
        remove_bundle: str | Path,
        device: str | None = None,
    ) -> None:
        self.p_root = Path(p_print_bundle)
        self.r_root = Path(remove_bundle)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.capabilities = OperatorCapabilities()

        p_manifest = _read_json(self.p_root / "bundle_manifest.json")
        p_policy = _read_json(self.p_root / "provider_policy.json")
        r_manifest = _read_json(self.r_root / "bundle_manifest.json")
        r_policy = _read_json(self.r_root / "policy.json")
        r_schema = _read_json(self.r_root / "predictor_schema.json")

        _verify(
            self.p_root / p_manifest["model"],
            p_manifest.get("model_sha256"),
            "p_print model",
        )
        _verify(
            self.p_root / p_manifest["calibrator"],
            p_manifest.get("calibrator_sha256"),
            "p_print calibrator",
        )
        _verify(
            self.p_root / "channel_schema.json",
            p_manifest.get("channel_schema_sha256"),
            "channel schema",
        )
        _verify(
            self.p_root / "p_print_provider.py",
            p_manifest.get("provider_source_sha256"),
            "p_print provider source",
        )
        _verify(
            self.r_root / r_manifest["estimator"],
            r_manifest.get("estimator_sha256"),
            "REMOVE estimator",
        )
        _verify(
            self.r_root / r_manifest["calibrator"],
            r_manifest.get("calibrator_sha256"),
            "REMOVE calibrator",
        )
        _verify(
            self.r_root / r_manifest["predictor_schema"],
            r_manifest.get("predictor_schema_sha256"),
            "REMOVE schema",
        )
        _verify(
            self.r_root / r_manifest["policy"],
            r_manifest.get("policy_sha256"),
            "REMOVE policy",
        )

        channels = _read_json(self.p_root / "channel_schema.json").get("channels")
        predictors = r_schema.get("ordered_predictors")
        _require(channels == EXPECTED_CHANNELS, "Unexpected p_print channel order.")
        _require(predictors == EXPECTED_PREDICTORS, "Unexpected REMOVE predictor order.")
        _require(
            p_policy.get("clean_truth_required_at_inference") is False,
            "p_print provider is not truth-free.",
        )
        _require(
            r_policy.get("clean_truth_required_at_inference") is False,
            "REMOVE provider is not truth-free.",
        )
        _require(
            r_policy.get("safe_protect_runtime_enabled") is False,
            "SAFE_PROTECT must remain disabled.",
        )

        self.p_manifest = p_manifest
        self.r_manifest = r_manifest
        self.r_policy = r_policy
        self.predictors = predictors

        module = _load_module(self.p_root / "p_print_provider.py")
        self.p_model = module.TopologyCNN().to(self.device)
        self.p_model.load_state_dict(
            torch.load(
                self.p_root / p_manifest["model"],
                map_location=self.device,
            ),
            strict=True,
        )
        self.p_model.eval()
        self.p_cal = joblib.load(self.p_root / p_manifest["calibrator"])
        self.r_model = joblib.load(self.r_root / r_manifest["estimator"])
        self.r_cal = joblib.load(self.r_root / r_manifest["calibrator"])

        identity = {
            "operator_version": OPERATOR_VERSION,
            "operator_policy": OPERATOR_POLICY,
            "p_print_bundle_id": p_manifest["bundle_id"],
            "remove_bundle_id": r_manifest["bundle_id"],
            "mask_dilation": MASK_DILATION,
            "crop_margin": CROP_MARGIN,
            "geometry_threshold": GEOMETRY_THRESHOLD,
            "band_width": BAND_WIDTH,
            "expected_channels": EXPECTED_CHANNELS,
            "expected_predictors": EXPECTED_PREDICTORS,
            "empty_authorised_mask_semantics": "NO_OP_SUCCEEDED",
        }
        self.bundle_id = _object_sha256(identity)
        self.operator_identity = identity

    def _score_p_print(
        self,
        observed: np.ndarray,
        mask: np.ndarray,
        routes: Dict[str, np.ndarray],
        ys: np.ndarray,
        xs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        arrays = {
            "obs": observed,
            "norm": routes["normalised"],
            "mask": mask > 0,
            "depth": cv2.distanceTransform(
                (mask > 0).astype(np.uint8),
                cv2.DIST_L2,
                5,
            ),
            "horizontal": routes["horizontal"],
            "vertical": routes["vertical"],
            "compact": routes["compact"],
            "preserve": routes["preserve"],
            "remove": routes["remove"],
            "ambiguous": routes["ambiguous"],
            "edge": cv2.Canny(observed, 70, 170) > 0,
        }
        padded: Dict[str, np.ndarray] = {}
        for key in EXPECTED_CHANNELS:
            array = np.asarray(arrays[key], dtype=np.float32)
            if key in ("obs", "norm"):
                array = array / 255.0
            padded[key] = np.pad(array, 16, mode="reflect")

        output: list[float] = []
        with torch.no_grad():
            for start in range(0, len(ys), P_PRINT_BATCH):
                batch = np.stack(
                    [
                        np.stack(
                            [
                                padded[key][
                                    int(y) : int(y) + 33,
                                    int(x) : int(x) + 33,
                                ]
                                for key in EXPECTED_CHANNELS
                            ]
                        )
                        for y, x in zip(
                            ys[start : start + P_PRINT_BATCH],
                            xs[start : start + P_PRINT_BATCH],
                        )
                    ]
                ).astype(np.float32)
                probabilities = torch.softmax(
                    self.p_model(torch.from_numpy(batch).to(self.device)),
                    1,
                )[:, 1]
                output.extend(probabilities.cpu().numpy())

        raw = np.asarray(output, np.float64)
        calibrated = np.asarray(self.p_cal.predict(raw), np.float64)
        return raw, calibrated

    def _build_features(
        self,
        page: str,
        observed: np.ndarray,
        m3: np.ndarray,
        protected: np.ndarray,
        routes: Dict[str, np.ndarray],
        p_print: np.ndarray,
    ) -> pd.DataFrame:
        ys, xs = np.where(m3)
        edge = cv2.Canny(observed, 70, 170) > 0
        depth = cv2.distanceTransform(m3.astype(np.uint8), cv2.DIST_L2, 5)
        boundary = m3 & ~cv2.erode(
            m3.astype(np.uint8),
            np.ones((3, 3), np.uint8),
        ).astype(bool)
        local = {
            key: frac(routes[key])
            for key in [
                "preserve",
                "remove",
                "ambiguous",
                "horizontal",
                "vertical",
                "compact",
            ]
        }
        local["edge"] = frac(edge)
        local["dark"] = frac(observed < 200)
        _count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(
            m3.astype(np.uint8),
            8,
        )

        return pd.DataFrame(
            {
                "page": page,
                "y": ys,
                "x": xs,
                "observed_value": observed[ys, xs],
                "normalised_value": routes["normalised"][ys, xs],
                "paper_value": routes["paper"][ys, xs],
                "mask_depth": depth[ys, xs],
                "boundary_distance": dist_to(boundary)[ys, xs],
                "distance_to_protected": dist_to(protected)[ys, xs],
                "edge": edge[ys, xs].astype(np.uint8),
                "local_edge_fraction": local["edge"][ys, xs],
                "local_dark_fraction": local["dark"][ys, xs],
                "local_preserve_fraction": local["preserve"][ys, xs],
                "local_remove_fraction": local["remove"][ys, xs],
                "local_ambiguous_fraction": local["ambiguous"][ys, xs],
                "local_horizontal_fraction": local["horizontal"][ys, xs],
                "local_vertical_fraction": local["vertical"][ys, xs],
                "local_compact_fraction": local["compact"][ys, xs],
                "p_print": p_print[ys, xs],
                "component_id": labels[ys, xs].astype(int),
            }
        )

    def _safe_remove(self, features: pd.DataFrame) -> np.ndarray:
        probability = features.p_remove.to_numpy(float)
        threshold = float(self.r_policy["remove_probability_threshold"])
        candidate = probability >= threshold
        height = int(features.y.max()) + 1
        width = int(features.x.max()) + 1
        mask = np.zeros((height, width), np.uint8)
        mask[
            features.y.to_numpy(int)[candidate],
            features.x.to_numpy(int)[candidate],
        ] = 1

        count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
            mask,
            int(self.r_policy["connectivity"]),
        )
        selected = np.zeros(len(features), bool)
        lookup = {
            (int(row.y), int(row.x)): index
            for index, row in features[["y", "x"]].iterrows()
        }

        for component_id in range(1, count):
            ys, xs = np.where(labels == component_id)
            indices = [
                lookup[(int(y), int(x))]
                for y, x in zip(ys, xs)
                if (int(y), int(x)) in lookup
            ]
            if not indices:
                continue
            values = probability[indices]
            if (
                len(indices) >= int(self.r_policy["minimum_remove_run"])
                and float(values.mean())
                >= float(
                    self.r_policy[
                        "remove_region_minimum_mean_probability"
                    ]
                )
                and float((values >= threshold).mean())
                >= float(
                    self.r_policy[
                        "remove_region_minimum_pixel_fraction_above_threshold"
                    ]
                )
            ):
                selected[indices] = True

        return selected

    def _empty_mask_result(
        self,
        observed: np.ndarray,
        seed: np.ndarray,
        page: str,
    ) -> PageResult:
        empty_bool = np.zeros(observed.shape, dtype=bool)
        empty_probability = np.full(
            observed.shape,
            np.nan,
            dtype=np.float64,
        )
        corrected = observed.copy()

        _require(
            np.array_equal(corrected, observed),
            "Empty-mask no-op changed the observed page.",
        )

        audit = {
            "page": page,
            "operator_version": OPERATOR_VERSION,
            "operator_policy": OPERATOR_POLICY,
            "operator_bundle_id": self.bundle_id,
            "p_print_bundle_id": self.p_manifest["bundle_id"],
            "remove_bundle_id": self.r_manifest["bundle_id"],
            "authoritative_seed_mask_pixels": int((seed > 0).sum()),
            "authoritative_mask_pixels": 0,
            "m3_candidate_pixels": 0,
            "safe_remove_pixels": 0,
            "m5_remove_pixels": 0,
            "changed_pixels": 0,
            "outside_mask_drift": 0,
            "correction_no_op": True,
            "no_op_reason": "EMPTY_AUTHORISED_MASK",
            "uses_clean_truth": False,
        }

        empty_routes = {
            name: np.zeros(observed.shape, dtype=bool)
            for name in (
                "preserve",
                "remove",
                "ambiguous",
                "horizontal",
                "vertical",
                "compact",
            )
        }
        empty_routes["paper"] = observed.copy()
        empty_routes["normalised"] = observed.copy()        

        return PageResult(
            corrected=corrected,
            observed=observed.copy(),
            authoritative_mask=empty_bool.copy(),
            baseline_v78=observed.copy(),
            telea=observed.copy(),
            baseline_routes=empty_routes,
            m3_mask=empty_bool.copy(),
            m5_remove_mask=empty_bool.copy(),
            safe_remove_mask=empty_bool.copy(),
            p_print=empty_probability.copy(),
            p_remove=empty_probability.copy(),
            reason_map=np.zeros(observed.shape, dtype=np.uint8),
            features=_empty_features(),
            audit=audit,

        )

    def run_page(
        self,
        observed: np.ndarray,
        authoritative_seed_mask: np.ndarray,
        page: str = "page",
    ) -> PageResult:
        observed = np.asarray(observed)
        seed = np.asarray(authoritative_seed_mask)
        _require(
            observed.ndim == 2 and observed.dtype == np.uint8,
            "Observed page must be 2D uint8 grayscale.",
        )
        _require(
            seed.shape == observed.shape,
            "Observed and seed-mask shapes differ.",
        )

        mask = prepare_mask(seed)

        # V8.9.1: an authorised empty mask is a valid no-op page.
        # There is no permissible correction region, so the output must be
        # exactly the observed page and no learned inference is necessary.
        if not np.any(mask):
            return self._empty_mask_result(observed, seed, page)

        telea = telea_reconstruct(observed, mask)
        baseline, routes = geometry_t80(observed, mask, telea)

        eligible = (
            (mask > 0)
            & (observed < 200)
            & ~routes["preserve"]
        )
        eligible_y, eligible_x = np.where(eligible)
        p_print = np.full(observed.shape, np.nan, np.float64)

        if len(eligible_y):
            _raw_print, calibrated_print = self._score_p_print(
                observed,
                mask,
                routes,
                eligible_y,
                eligible_x,
            )
            p_print[eligible_y, eligible_x] = calibrated_print

        strict = np.zeros(observed.shape, bool)
        if len(eligible_y):
            provisional = calibrated_print >= 0.995
            provisional_mask = np.zeros(observed.shape, np.uint8)
            provisional_mask[
                eligible_y[provisional],
                eligible_x[provisional],
            ] = 1
            count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
                provisional_mask,
                8,
            )
            for component_id in range(1, count):
                if stats[component_id, cv2.CC_STAT_AREA] >= 2:
                    strict |= labels == component_id

        protected = routes["preserve"] | strict
        m3 = (mask > 0) & ~protected
        features = self._build_features(
            page,
            observed,
            m3,
            protected,
            routes,
            p_print,
        )
        _require(
            len(features) > 0,
            "Non-empty authoritative mask produced no M3 candidate pixels.",
        )

        predictors = (
            features[self.predictors]
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        raw_remove = self.r_model.predict_proba(predictors)[:, 1]
        probability_remove = np.asarray(
            self.r_cal.predict(raw_remove),
            np.float64,
        )
        features["raw_remove_score"] = raw_remove
        features["p_remove"] = probability_remove
        selected = self._safe_remove(features)
        features["safe_remove"] = selected

        safe_remove = np.zeros(observed.shape, bool)
        safe_remove[
            features.y.to_numpy(int)[selected],
            features.x.to_numpy(int)[selected],
        ] = True
        m5_remove = m3 & ~safe_remove

        corrected = observed.copy()
        corrected[m5_remove] = baseline[m5_remove]
        corrected[safe_remove] = routes["paper"][safe_remove]

        _require(
            np.array_equal(corrected[~m3], observed[~m3]),
            "Outside-M3 drift.",
        )
        _require(
            np.array_equal(corrected[mask == 0], observed[mask == 0]),
            "Outside-mask drift.",
        )

        p_remove = np.full(observed.shape, np.nan, np.float64)
        p_remove[
            features.y.to_numpy(int),
            features.x.to_numpy(int),
        ] = probability_remove

        reason = np.zeros(observed.shape, np.uint8)
        reason[routes["preserve"]] = 1
        reason[strict] = 2
        reason[m3 & ~safe_remove] = 3
        reason[safe_remove] = 4

        audit = {
            "page": page,
            "operator_version": OPERATOR_VERSION,
            "operator_policy": OPERATOR_POLICY,
            "operator_bundle_id": self.bundle_id,
            "p_print_bundle_id": self.p_manifest["bundle_id"],
            "remove_bundle_id": self.r_manifest["bundle_id"],
            "authoritative_seed_mask_pixels": int((seed > 0).sum()),
            "authoritative_mask_pixels": int((mask > 0).sum()),
            "m3_candidate_pixels": int(m3.sum()),
            "safe_remove_pixels": int(safe_remove.sum()),
            "m5_remove_pixels": int(m5_remove.sum()),
            "changed_pixels": int((corrected != observed).sum()),
            "outside_mask_drift": 0,
            "correction_no_op": False,
            "no_op_reason": None,
            "uses_clean_truth": False,
        }

        return PageResult(
            corrected=corrected,
            observed=observed.copy(),
            authoritative_mask=mask > 0,
            baseline_v78=baseline,
            telea=telea,
            baseline_routes=routes,
            m3_mask=m3,
            m5_remove_mask=m5_remove,
            safe_remove_mask=safe_remove,
            p_print=p_print,
            p_remove=p_remove,
            reason_map=reason,
            features=features,
            audit=audit,
        )


@dataclass
class V89PageResult(PageResult):
    parent_v88_corrected: np.ndarray
    ring2_mask: np.ndarray
    v89_delta_mask: np.ndarray
    v89_audit: Dict[str, Any]


def ring2_from_m3(m3_mask: np.ndarray) -> np.ndarray:
    m3 = np.asarray(m3_mask, bool)
    depth = cv2.distanceTransform(
        m3.astype(np.uint8),
        cv2.DIST_C,
        3,
    )
    return m3 & (depth == 2)


class V89Operator(V88Operator):
    def run_page(
        self,
        observed: np.ndarray,
        authoritative_seed_mask: np.ndarray,
        page: str = "page",
    ) -> V89PageResult:
        parent = super().run_page(
            observed,
            authoritative_seed_mask,
            page,
        )
        ring2 = ring2_from_m3(parent.m3_mask)
        corrected = parent.corrected.copy()
        corrected[ring2] = parent.observed[ring2]
        delta = corrected != parent.corrected

        _require(
            np.array_equal(
                delta,
                ring2 & (parent.observed != parent.corrected),
            ),
            "V8.9.2 delta is not exactly Ring-2 delta.",
        )
        _require(
            np.array_equal(
                corrected[~ring2],
                parent.corrected[~ring2],
            ),
            "V8.9.2 changed non-Ring-2 pixel.",
        )
        _require(
            np.array_equal(
                corrected[ring2],
                parent.observed[ring2],
            ),
            "V8.9.2 failed exact Ring-2 preservation.",
        )

        v89_audit = {
            "version": OPERATOR_VERSION,
            "parent_version": PARENT_OPERATOR_VERSION,
            "policy": OPERATOR_POLICY,
            "page": page,
            "ring2_pixels": int(ring2.sum()),
            "effective_delta_pixels": int(delta.sum()),
            "uses_clean_truth": False,
            "requires_external_decisions": False,
            "correction_no_op": bool(
                parent.audit.get("correction_no_op", False)
            ),
            "no_op_reason": parent.audit.get("no_op_reason"),
        }
        audit = dict(parent.audit)
        audit["v8_9_2"] = v89_audit

        return V89PageResult(
            corrected=corrected,
            observed=parent.observed,
            authoritative_mask=parent.authoritative_mask,
            baseline_v78=parent.baseline_v78,
            telea=parent.telea,
            baseline_routes=parent.baseline_routes,
            m3_mask=parent.m3_mask,
            m5_remove_mask=parent.m5_remove_mask,
            safe_remove_mask=parent.safe_remove_mask,
            p_print=parent.p_print,
            p_remove=parent.p_remove,
            reason_map=parent.reason_map,
            features=parent.features,
            audit=audit,
            parent_v88_corrected=parent.corrected.copy(),
            ring2_mask=ring2,
            v89_delta_mask=delta,
            v89_audit=v89_audit,
        )


def load_operator(
    p_print_bundle_root: str | Path,
    remove_bundle_root: str | Path,
    device: str | None = None,
) -> V89Operator:
    return V89Operator(
        Path(p_print_bundle_root),
        Path(remove_bundle_root),
        device=device,
    )


def load_v89_operator(
    p_print_bundle_root: str | Path,
    remove_bundle_root: str | Path,
    device: str | None = None,
) -> V89Operator:
    return load_operator(
        p_print_bundle_root,
        remove_bundle_root,
        device=device,
    )
