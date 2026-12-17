import cv2
import numpy as np
import pandas as pd


PRINT_THRESHOLD = 0.995
PRINT_MARGIN = 0.990
MIN_PRINT_RUN = 2


def frozen_print_map(p_print):
    """Reconstruct the registered binary PRINT decision rule."""

    p = np.asarray(p_print, dtype=np.float64)

    if p.ndim != 2:
        raise ValueError("Expected a two-dimensional probability map")

    if not np.isfinite(p).all():
        raise ValueError("Non-finite PRINT probabilities")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("PRINT probabilities outside [0, 1]")

    q = 1.0 - p

    provisional = (
        (p >= PRINT_THRESHOLD)
        & ((p - q) >= PRINT_MARGIN)
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        provisional.astype(np.uint8),
        connectivity=8,
    )

    accepted = np.zeros(provisional.shape, dtype=bool)

    for component in range(1, count):
        if stats[component, cv2.CC_STAT_AREA] >= MIN_PRINT_RUN:
            accepted[labels == component] = True

    return accepted


def compare_incumbent(
    page_result,
    adapter_result,
    *,
    dataset_id,
    page,
):
    """Compare frozen decisions with adapter decisions at exact coordinates."""

    if not isinstance(adapter_result, pd.DataFrame):
        raise TypeError("Adapter must return a DataFrame")

    required = {"dataset_id", "page", "y", "x", "incumbent_print"}

    missing = required - set(adapter_result.columns)

    if missing:
        return {
            "status": "SCHEMA_UNVERIFIED",
            "missing_columns": sorted(missing),
            "available_columns": list(adapter_result.columns),
        }

    rows = adapter_result.copy()

    if rows.empty:
        raise ValueError("No adapter coordinates supplied")

    if not (
        (rows["dataset_id"].astype(str) == dataset_id).all()
        and (rows["page"].astype(str) == page).all()
    ):
        raise ValueError("Adapter returned another dataset or page")

    for col in ("y", "x"):
        values = pd.to_numeric(rows[col], errors="raise")

        if not np.isfinite(values).all():
            raise ValueError(f"Invalid {col} coordinates")

        if not (values == np.floor(values)).all():
            raise ValueError(f"Non-integer {col} coordinates")

        rows[col] = values.astype(np.int64)

    if rows.duplicated(["y", "x"]).any():
        raise ValueError("Duplicate adapter coordinates")

    frozen = frozen_print_map(page_result.p_print)

    height, width = frozen.shape

    ys = rows["y"].to_numpy()
    xs = rows["x"].to_numpy()

    if (
        (ys < 0).any()
        or (xs < 0).any()
        or (ys >= height).any()
        or (xs >= width).any()
    ):
        raise ValueError("Coordinates outside frozen image")

    values = rows["incumbent_print"]

    if values.isna().any():
        raise ValueError("Null incumbent decisions")

    if not values.isin([True, False, 0, 1]).all():
        raise ValueError("Incumbent decisions must be binary")

    actual = values.to_numpy(dtype=bool)
    expected = frozen[ys, xs]

    mismatch = expected != actual

    examples = [
        {
            "y": int(y),
            "x": int(x),
            "frozen_print": bool(f),
            "adapter_print": bool(a),
        }
        for y, x, f, a in zip(
            ys[mismatch][:20],
            xs[mismatch][:20],
            expected[mismatch][:20],
            actual[mismatch][:20],
        )
    ]

    return {
        "status": (
            "PASS_COORDINATE_EQUIVALENCE"
            if not mismatch.any()
            else "FAIL_COORDINATE_EQUIVALENCE"
        ),
        "dataset_id": dataset_id,
        "page": page,
        "coordinates_checked": int(len(rows)),
        "frozen_print_at_coordinates": int(expected.sum()),
        "adapter_print_at_coordinates": int(actual.sum()),
        "disagreements": int(mismatch.sum()),
        "frozen_print_whole_page": int(frozen.sum()),
        "maximum_p_print": float(page_result.p_print.max()),
        "mismatch_examples": examples,
    }