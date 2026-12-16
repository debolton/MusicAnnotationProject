"""Read-only adapters for the Step 5 paired V8.2f assessment.

Call configure_adaptors(...) once from the application composition root.
The page loader must return verified observed and reviewed seed arrays for the
exact dataset_id/page. The truth loader must return the committed eligible
manifest for the same dataset IDs. No truth is passed to model inference.
"""
from __future__ import annotations
from pathlib import Path
from threading import Lock
from typing import Callable
import cv2
import numpy as np
import pandas as pd

KEYS = ['dataset_id', 'page', 'y', 'x']
_page_loader: Callable | None = None
_truth_loader: Callable | None = None
_operator = None
_lock = Lock()


def configure_adaptors(*, page_loader: Callable, truth_loader: Callable,
                       p_print_bundle: str | Path,
                       remove_bundle: str | Path,
                       device: str = 'cpu') -> None:
    """Install verified loaders and load the frozen provider lazily.

    page_loader(dataset_id, page) -> (observed_uint8_2d, reviewed_seed_uint8_2d)
    truth_loader(dataset_id) -> DataFrame(dataset_id,page,y,x,label)
    """
    global _page_loader, _truth_loader, _operator
    if not callable(page_loader) or not callable(truth_loader):
        raise TypeError('page_loader and truth_loader must be callables')
    if not (Path(p_print_bundle) / 'bundle_manifest.json').is_file():
        raise FileNotFoundError('Frozen V8.2f P_PRINT bundle manifest not found')
    if not (Path(remove_bundle) / 'bundle_manifest.json').is_file():
        raise FileNotFoundError('Frozen REMOVE bundle manifest not found')
    from frozen.v8_9.v8_9_2_operator import V88Operator
    with _lock:
        _page_loader = page_loader
        _truth_loader = truth_loader
        _operator = V88Operator(p_print_bundle, remove_bundle, device=device)


def _check(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(KEYS) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f'Invalid challenger coordinate roster; missing={sorted(missing)}')
    if frame.duplicated(KEYS).any():
        raise ValueError('Duplicate challenger coordinates')
    for col in ('y', 'x'):
        vals = pd.to_numeric(frame[col], errors='raise').to_numpy()
        if not np.isfinite(vals).all() or (vals < 0).any() or (vals != vals.astype(np.int64)).any():
            raise ValueError(f'Invalid {col} coordinates')
    return frame


def incumbent_adapter(challenger: pd.DataFrame) -> pd.DataFrame:
    """Recompute V8.2f on each WHOLE page, then select challenger coordinates.

    Uses frozen prepare_mask/geometry_t80 and the V88Operator._score_p_print
    method, with the same page-global >=0.995 and connected-run >=2 policy
    observed in V88Operator.run_page. Does not invoke the REMOVE estimator.
    """
    if _operator is None or _page_loader is None:
        raise RuntimeError('Call configure_adaptors before incumbent_adapter')
    from frozen.v8_9.v8_9_2_operator import prepare_mask, telea_reconstruct, geometry_t80
    frame = _check(challenger)
    outputs = []
    for (ds, page), group in frame.groupby(['dataset_id', 'page'], sort=False):
        observed, seed = _page_loader(str(ds), str(page))
        observed, seed = np.asarray(observed), np.asarray(seed)
        if observed.ndim != 2 or observed.dtype != np.uint8 or seed.shape != observed.shape:
            raise ValueError(f'{ds}/{page}: observed/seed shape or dtype mismatch')
        mask = prepare_mask(seed)
        strict = np.zeros(observed.shape, dtype=bool)
        if np.any(mask):
            telea = telea_reconstruct(observed, mask)
            _baseline, routes = geometry_t80(observed, mask, telea)
            eligible = (mask > 0) & (observed < 200) & ~routes['preserve']
            ys, xs = np.where(eligible)
            if len(ys):
                _raw, calibrated = _operator._score_p_print(observed, mask, routes, ys, xs)
                calibrated = np.asarray(calibrated)
                if len(calibrated) != len(ys) or not np.isfinite(calibrated).all():
                    raise ValueError(f'{ds}/{page}: invalid frozen probabilities')
                provisional = np.zeros(observed.shape, np.uint8)
                selected = calibrated >= 0.995
                provisional[ys[selected], xs[selected]] = 1
                count, labels, stats, _ = cv2.connectedComponentsWithStats(provisional, 8)
                for cid in range(1, count):
                    if stats[cid, cv2.CC_STAT_AREA] >= 2:
                        strict |= labels == cid
        y = group.y.to_numpy(dtype=np.int64)
        x = group.x.to_numpy(dtype=np.int64)
        if (y >= observed.shape[0]).any() or (x >= observed.shape[1]).any():
            raise ValueError(f'{ds}/{page}: coordinate outside page')
        if not ((mask[y, x] > 0) & (observed[y, x] < 200)).all():
            raise ValueError(f'{ds}/{page}: challenger coordinate outside authorised dark population')
        # The incumbent's V7.8 geometry preserve route is separate from
        # its learned V8.2f PRINT decisions. This column measures the latter.
        q = group[KEYS].copy()
        q['incumbent_print'] = strict[y, x]
        outputs.append(q)
    return pd.concat(outputs, ignore_index=True)


def truth_adapter(challenger: pd.DataFrame) -> pd.DataFrame:
    """Join committed eligible manifest labels without inferring truth from model outputs."""
    if _truth_loader is None:
        raise RuntimeError('Call configure_adaptors before truth_adapter')
    frame = _check(challenger)
    chunks = []
    for ds in frame.dataset_id.astype(str).unique():
        labels = _truth_loader(ds)
        if not isinstance(labels, pd.DataFrame):
            raise TypeError('truth_loader must return a DataFrame')
        if 'dataset_id' not in labels:
            labels = labels.copy()
            labels['dataset_id'] = ds
        if 'truth' not in labels and 'label' in labels:
            labels = labels.rename(columns={'label': 'truth'})
        if set(KEYS + ['truth']) - set(labels.columns):
            raise ValueError(f'{ds}: missing authoritative truth columns')
        if not labels.dataset_id.astype(str).eq(ds).all():
            raise ValueError(f'{ds}: truth release identity mismatch')
        chunks.append(labels[KEYS + ['truth']])
    truth = pd.concat(chunks, ignore_index=True)
    if truth.duplicated(KEYS).any():
        raise ValueError('Duplicate authoritative truth coordinates')
    joined = frame[KEYS].merge(truth, on=KEYS, how='left', validate='one_to_one')
    if joined.truth.isna().any() or not joined.truth.isin([0, 1, 2]).all():
        raise ValueError('Missing or invalid authoritative truth labels')
    return joined
