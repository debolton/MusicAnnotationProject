"""Immutable deterministic source-group fold plans for MART.

Legacy 'logo' and 'grouped10' are retained for existing run recovery.
New runs use 'c1_grouped10', balanced by sample and PRINT-positive counts.
"""
import hashlib
import json


def build(stable, mode='c1_grouped10'):
    counts = {str(k): int(v) for k, v in stable.groupby('source_group').size().items()}
    groups = sorted(counts)
    if mode == 'logo':
        if len(groups) < 3:
            raise ValueError('At least 3 source groups required for legacy LOGO')
        mapping = {g: i + 1 for i, g in enumerate(groups)}
    elif mode == 'grouped10':
        if len(groups) < 10:
            raise ValueError('Ten groups required')
        sizes = [0] * 10
        mapping = {}
        for g in sorted(groups, key=lambda g: (-counts[g], g)):
            i = min(range(10), key=lambda i: (sizes[i], i))
            mapping[g] = i + 1
            sizes[i] += counts[g]
    elif mode == 'c1_grouped10':
        if len(groups) < 10:
            raise ValueError('C.1 requires at least 10 independent source groups')
        labels = stable['label']
        if not set(labels.dropna().unique()).issubset({0, 1}):
            raise ValueError('C.1 requires binary 0/1 labels')
        positives = {str(k): int(v) for k, v in stable.groupby('source_group')['label'].sum().items()}
        total = sum(counts.values())
        positive_total = sum(positives.values())
        if not positive_total or positive_total == total:
            raise ValueError('C.1 requires both PRINT and non-PRINT samples')
        # Seed each fold with one source group, then assign the remaining groups.
        # Largest and most positive-heavy groups are placed first, deterministically.
        order = sorted(groups, key=lambda g: (-counts[g], -positives[g], g))
        mapping = {}
        sizes = [0] * 10
        pos = [0] * 10
        group_counts = [0] * 10
        target_size = total / 10.0
        target_pos = positive_total / 10.0
        for n, g in enumerate(order):
            candidates = [n] if n < 10 else list(range(10))
            def score(i):
                # Balance both dimensions in units of their target fold totals.
                new_size = sizes[i] + counts[g]
                new_pos = pos[i] + positives[g]
                return ((new_size / target_size) ** 2 +
                        (new_pos / target_pos) ** 2,
                        group_counts[i], i)
            i = min(candidates, key=score)
            mapping[g] = i + 1
            sizes[i] += counts[g]
            pos[i] += positives[g]
            group_counts[i] += 1
        if set(mapping.values()) != set(range(1, 11)):
            raise ValueError('C.1 must populate exactly ten folds')
    else:
        raise ValueError('Unknown fold mode')
    result = {'schema': 'pprint-fold-plan-v1', 'mode': mode,
              'groups': mapping, 'folds': len(set(mapping.values()))}
    result['sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    return mapping, result


def calibration_groups(stable, foldmap):
    """Reserve one binary-labelled source group outside each held-out fold."""
    groups = sorted(stable.source_group.astype(str).unique())
    if set(groups) != set(foldmap):
        raise ValueError('Fold plan and stable source groups differ')
    result = {}
    for fold in sorted(set(foldmap.values())):
        heldout = {g for g in groups if foldmap[g] == fold}
        for candidate in groups:
            if candidate in heldout:
                continue
            calibration = stable[stable.source_group.astype(str) == candidate]
            training = stable[~stable.source_group.astype(str).isin(heldout | {candidate})]
            if set(calibration.label.unique()) == {0, 1} and set(training.label.unique()) == {0, 1}:
                result[fold] = candidate
                break
        else:
            raise ValueError(f'Fold {fold}: no disjoint calibration source group with both classes')
    return result
