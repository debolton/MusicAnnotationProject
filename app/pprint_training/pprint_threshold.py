"""Development-only pooled, grouped OOF precision-constrained print threshold."""
import math
import numpy as np


def select_page_policy(frame, *, target_precision=0.995, min_predicted=30):
    """Select a development threshold after the page-local two-pixel rule.

    All eligible pixels, including uncertain truth, participate in connectivity.
    Only binary truth contributes to precision and the minimum support.
    """
    required = {'dataset_id', 'page', 'y', 'x', 'label', 'p_print'}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError('Missing eligible OOF evidence')
    if frame[list(required)].isna().any().any():
        raise ValueError('Null eligible OOF evidence')
    if frame.duplicated(['dataset_id', 'page', 'y', 'x']).any():
        raise ValueError('Duplicate eligible coordinates')
    if not frame.label.isin([0, 1, 2]).all():
        raise ValueError('Invalid truth label')
    if not (0 < target_precision <= 1) or min_predicted < 1:
        raise ValueError('Invalid precision constraint or minimum support')
    scores = frame.p_print.to_numpy(dtype=float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Invalid calibrated probabilities')
    coords = frame[['y', 'x']].to_numpy(dtype=float)
    if not np.isfinite(coords).all() or (coords < 0).any() or (coords != np.floor(coords)).any():
        raise ValueError('Invalid pixel coordinates')
    labels = frame.label.to_numpy(dtype=np.int8)
    page_keys = list(zip(frame.dataset_id.astype(str), frame.page.astype(str)))
    keys = [(ds, page, int(y), int(x)) for (ds, page), (y, x) in zip(page_keys, coords)]
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError('Ambiguous eligible coordinates')
    n = len(frame)
    parent = np.arange(n)
    size = np.ones(n, dtype=np.int64)
    true = (labels == 1).astype(np.int64)
    false = (labels == 0).astype(np.int64)
    active = np.zeros(n, dtype=bool)
    total_true = total_false = 0

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(-scores, kind='stable')
    best = None
    start = 0
    while start < n:
        end = start + 1
        while end < n and scores[order[end]] == scores[order[start]]:
            end += 1
        for i in order[start:end]:
            i = int(i)
            active[i] = True
            ds, page, y, x = keys[i]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not (dy or dx):
                        continue
                    j = index.get((ds, page, y + dy, x + dx))
                    if j is None or not active[j]:
                        continue
                    a, b = root(i), root(j)
                    if a == b:
                        continue
                    for r in (a, b):
                        if size[r] >= 2:
                            total_true -= int(true[r])
                            total_false -= int(false[r])
                    if size[a] < size[b]:
                        a, b = b, a
                    parent[b] = a
                    size[a] += size[b]
                    true[a] += true[b]
                    false[a] += false[b]
                    total_true += int(true[a])
                    total_false += int(false[a])
        selected = total_true + total_false
        if selected >= min_predicted and total_true / selected >= target_precision:
            best = (float(scores[order[start]]), total_true, total_false)
        start = end

    result = {
        'schema': 'pprint-page-oof-threshold-v1',
        'status': 'SELECTED_DEVELOPMENT_ONLY' if best else 'NO_FEASIBLE_THRESHOLD',
        'target_precision': float(target_precision), 'minimum_predicted': int(min_predicted),
        'minimum_component_pixels': 2, 'connectivity': 8,
        'selection_population': 'all eligible OOF pixels; binary truth for precision',
        'uncertain_truth': 'included in connectivity; excluded from precision and support',
        'independent_validation': 'NOT_TESTED', 'model_promotion_authorised': False,
        'precision_estimate_is_selection_biased': True,
        'threshold': None,
    }
    if best:
        threshold, tp, fp = best
        result.update(threshold=threshold, tp=tp, fp=fp, selected=tp + fp,
                      pooled_precision=tp / (tp + fp),
                      pooled_recall=tp / int((labels == 1).sum()))
    return result


def apply_page_policy(frame, threshold):
    """Apply the fixed threshold and 8-connected minimum-size rule per page."""
    import cv2
    if threshold is None:
        return np.zeros(len(frame), dtype=bool)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Invalid policy threshold')
    if frame.duplicated(['dataset_id', 'page', 'y', 'x']).any():
        raise ValueError('Duplicate eligible coordinates')
    result = np.zeros(len(frame), dtype=bool)
    frame = frame.reset_index(drop=True)
    for _, group in frame.groupby(['dataset_id', 'page'], sort=False):
        coords = group[['y', 'x']].to_numpy(dtype=float)
        if not np.isfinite(coords).all() or (coords < 0).any() or (coords != np.floor(coords)).any():
            raise ValueError('Invalid pixel coordinates')
        scores = group.p_print.to_numpy(dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError('Invalid calibrated probabilities')
        coords = coords.astype(np.int64)
        # Translate to the page's eligible bounding box without changing connectivity.
        coords -= coords.min(axis=0)
        image = np.zeros(tuple(coords.max(axis=0) + 1), dtype=np.uint8)
        provisional = scores >= threshold
        image[coords[provisional, 0], coords[provisional, 1]] = 1
        count, components, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=8)
        accepted = np.zeros(count, dtype=bool)
        accepted[1:] = stats[1:, cv2.CC_STAT_AREA] >= 2
        result[group.index.to_numpy()] = accepted[components[coords[:, 0], coords[:, 1]]]
    return result


def select_threshold(frame, *, target_precision=0.995, min_predicted=30, expected_folds=10):
    """Select maximum recall subject to pooled empirical precision >= target.

    Uses only labelled, stable, held-out OOF rows. The resulting threshold is a
    development candidate, NOT an independent validation result or deployment policy.
    """
    if not (0 < target_precision <= 1) or min_predicted < 1:
        raise ValueError('Invalid precision constraint or minimum support')
    required = {'fold', 'source_group', 'label', 'p_print'}
    if not required.issubset(frame.columns):
        raise ValueError('Missing OOF columns: ' + str(sorted(required - set(frame.columns))))
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError('Missing OOF rows or values')
    if set(frame.label.unique()) != {0, 1}:
        raise ValueError('Both ground-truth classes required')
    folds = set(frame.fold.astype(int).unique())
    if folds != set(range(1, expected_folds + 1)):
        raise ValueError('Expected all ten completed folds')
    if frame.groupby('source_group').fold.nunique().max() != 1 or frame.groupby('fold').source_group.nunique().min() < 1:
        raise ValueError('Invalid source-group to fold mapping')
    scores = frame.p_print.to_numpy(dtype=float)
    labels = frame.label.to_numpy(dtype=int)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Invalid calibrated OOF probabilities')
    order = np.argsort(-scores, kind='stable')
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(scores) - 1]
    tp = np.cumsum(sorted_labels)[ends]
    selected = ends + 1
    fp = selected - tp
    precision = tp / selected
    feasible = (selected >= min_predicted) & (precision >= target_precision)
    result = {'schema': 'pprint-pooled-oof-threshold-v1',
              'status': 'SELECTED_DEVELOPMENT_ONLY' if feasible.any() else 'NO_FEASIBLE_THRESHOLD',
              'score_column': 'p_print', 'rule': 'p_print >= threshold',
              'target_precision': float(target_precision), 'minimum_predicted': int(min_predicted),
              'folds': expected_folds, 'pooled_rows': int(len(scores)),
              'positives': int(labels.sum()), 'independent_validation': 'NOT_TESTED',
              'model_promotion_authorised': False, 'incumbent_modified': False,
              'precision_estimate_is_selection_biased': True}
    if feasible.any():
        # Largest selected set maximizes pooled recall; equal scores stay together.
        idx = np.flatnonzero(feasible)[-1]
        result.update(threshold=float(sorted_scores[ends[idx]]), tp=int(tp[idx]),
                      fp=int(fp[idx]), selected=int(selected[idx]),
                      pooled_precision=float(precision[idx]),
                      pooled_recall=float(tp[idx] / labels.sum()))
    else:
        result['threshold'] = None
    return result
