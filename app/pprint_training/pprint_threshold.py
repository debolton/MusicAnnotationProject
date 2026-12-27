"""Development-only pooled, grouped OOF precision-constrained print threshold."""
import math
import numpy as np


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
