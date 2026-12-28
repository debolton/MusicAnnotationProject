"""B1 scalar p_remove challenger: source-group OOF, cross-fitted calibration, region policy.

Development only. Thresholds reported here are sensitivity evidence and are not frozen.
"""
import hashlib
import io
import json
import threading
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import make_pipeline

from . import premove_cohorts as cohorts
from . import premove_spec as spec

RUNS = 'music_annotation_evidence/v89_p_remove/runs/'
MODEL_ID = 'premove-b1-hgb-isotonic-v1'
INCUMBENT_THRESHOLD = 0.995
THRESHOLD_GRID = (0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
MAX_FOLDS = 10
FALSE_REMOVE = ('PROTECT', 'RECONSTRUCT')


def load_frame(s3, bucket, cohort_id):
    """Join predictors, labels and the incumbent audit for every dataset in a verified cohort."""
    cohort = cohorts.load(s3, bucket, cohort_id)
    parts = []
    for ref in cohort['datasets']:
        release = cohorts.committed(s3, bucket, ref['dataset_id'])
        base = cohorts.DATASETS + ref['dataset_id'] + '/'
        files = json.loads(cohorts.get(s3, bucket, base + 'COMMIT.json'))['files']
        read = lambda name: pd.read_parquet(io.BytesIO(cohorts.get(s3, bucket, base + name, files[name])))
        predictors, audit = read('candidate_predictors.parquet'), read('incumbent_audit.parquet')
        labels = release['labels'][['candidate_id', 'label']]
        frame = predictors.merge(labels, on='candidate_id', validate='one_to_one')
        frame = frame.merge(audit[['page', 'y', 'x', 'safe_remove']], on=['page', 'y', 'x'], validate='one_to_one')
        if len(frame) != len(predictors):
            raise ValueError('Predictors, labels and incumbent audit do not align')
        parts.append(frame.assign(dataset_id=ref['dataset_id']))
    return cohort, pd.concat(parts, ignore_index=True)


def fold_assignment(groups, n_folds):
    """Deterministic source-group folds balanced by candidate count."""
    sizes = groups.value_counts().sort_index()
    order = sorted(sizes.index, key=lambda g: (-sizes[g], str(g)))
    load = [0] * n_folds
    mapping = {}
    for g in order:
        fold = min(range(n_folds), key=lambda i: (load[i], i))
        mapping[g] = fold
        load[fold] += int(sizes[g])
    return groups.map(mapping).to_numpy()


def new_model():
    # Hyperparameters mirror the frozen incumbent bundle; the incumbent's component_id predictor is excluded.
    return make_pipeline(SimpleImputer(strategy='median'),
                         HistGradientBoostingClassifier(max_iter=300, max_leaf_nodes=15, l2_regularization=2.0,
                                                        min_samples_leaf=20, random_state=42))


def grouped_oof(frame, n_folds=None):
    y = (frame.label.to_numpy() == 0).astype(int)
    folds = fold_assignment(frame.source_group, n_folds or min(MAX_FOLDS, frame.source_group.nunique()))
    k = int(folds.max()) + 1
    x = frame[spec.PREDICTOR_ALLOWLIST].to_numpy(dtype=float)
    raw = np.zeros(len(frame))
    for f in range(k):
        test = folds == f
        if y[~test].min() == y[~test].max():
            raise ValueError('A training fold contains only one class')
        raw[test] = new_model().fit(x[~test], y[~test]).predict_proba(x[test])[:, 1]
    # Cross-fitted calibration: each fold is calibrated using only other folds' out-of-fold scores.
    calibrated = np.zeros(len(frame))
    for f in range(k):
        test = folds == f
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(raw[~test], y[~test])
        calibrated[test] = iso.predict(raw[test])
    return folds, raw, calibrated


def region_policy(frame, probability, threshold):
    """Page-global 8-connected runs of candidates at or above threshold, minimum run size 2."""
    removed = np.zeros(len(frame), dtype=bool)
    region = np.full(len(frame), -1, dtype=np.int64)
    next_id = 0
    for _, index in frame.groupby('page', sort=False).indices.items():
        ys, xs = frame.y.to_numpy()[index], frame.x.to_numpy()[index]
        above = probability[index] >= threshold
        if not above.any():
            continue
        canvas = np.zeros((ys.max() + 1, xs.max() + 1), dtype=np.uint8)
        canvas[ys[above], xs[above]] = 1
        count, components = cv2.connectedComponents(canvas, connectivity=8)
        ids = components[ys, xs]
        sizes = np.bincount(components.ravel(), minlength=count)
        keep = above & (ids > 0) & (sizes[ids] >= 2)
        removed[index[keep]] = True
        region[index[keep]] = ids[keep] + next_id
        next_id += count
    return removed, region


def metrics(frame, removed, region=None):
    labels = frame.label.map(cohorts.LABEL_NAMES).to_numpy()
    total_remove = int((labels == 'REMOVE').sum())
    out = {'removed': int(removed.sum()),
           'correct_remove': int((removed & (labels == 'REMOVE')).sum()),
           'false_remove': int((removed & np.isin(labels, FALSE_REMOVE)).sum()),
           'false_remove_protect': int((removed & (labels == 'PROTECT')).sum()),
           'uncertain_removed': int((removed & (labels == 'UNCERTAIN')).sum())}
    out['remove_coverage'] = out['correct_remove'] / total_remove if total_remove else None
    if region is not None:
        bad = np.unique(region[removed & np.isin(labels, FALSE_REMOVE)])
        out['regions'] = int(len(np.unique(region[removed])))
        out['regions_with_false_remove'] = int(len(bad))
    return out


def per_group(frame, removed, region=None):
    return {str(g): metrics(frame.iloc[i], removed[i], None if region is None else region[i])
            for g, i in frame.groupby('source_group').indices.items()}


def evaluate(frame, probability):
    thresholds = {}
    for t in THRESHOLD_GRID:
        removed, region = region_policy(frame, probability, t)
        thresholds[str(t)] = {'pooled': metrics(frame, removed, region), 'by_group': per_group(frame, removed, region)}
    headline = thresholds[str(INCUMBENT_THRESHOLD)]
    incumbent = frame.safe_remove.to_numpy().astype(bool)
    return {'challenger_b1': headline, 'incumbent_b0': {'pooled': metrics(frame, incumbent),
                                                        'by_group': per_group(frame, incumbent)},
            'threshold_sensitivity': {t: v['pooled'] for t, v in thresholds.items()},
            'headline_threshold': INCUMBENT_THRESHOLD, 'thresholds_frozen': False}


def run_id(cohort_id):
    return hashlib.sha256(f'{cohort_id}|{spec.spec_lock_id()}|{MODEL_ID}'.encode()).hexdigest()


def train_oof(s3, bucket, cohort_id):
    cohort, frame = load_frame(s3, bucket, cohort_id)
    if not cohort.get('enough_groups_for_grouped_oof'):
        raise ValueError(f"Grouped OOF needs at least {cohorts.OOF_GROUPS} source groups; cohort has "
                         f"{cohort['source_groups']}")
    folds, raw, calibrated = grouped_oof(frame)
    result = {'schema': 'premove-oof-run-v1', 'run_id': run_id(cohort_id), 'cohort_id': cohort_id,
              'model': MODEL_ID, 'spec_lock_id': spec.spec_lock_id(), 'role': 'DEVELOPMENT_ONLY',
              'folds': int(folds.max()) + 1, 'candidates': len(frame),
              'target': 'REMOVE vs not REMOVE', 'decision_unit': 'page-global 8-connected run, minimum size 2',
              'evaluation': evaluate(frame, calibrated), 'promotion': 'NOT_AUTHORISED'}
    s3.put_object(Bucket=bucket, Key=RUNS + result['run_id'] + '/result.json',
                  Body=json.dumps(result, sort_keys=True).encode())
    return result


def saved(s3, bucket, rid):
    try:
        return json.loads(cohorts.get(s3, bucket, RUNS + rid + '/result.json'))
    except Exception as exc:
        if getattr(exc, 'response', {}).get('Error', {}).get('Code') in ('NoSuchKey', '404'):
            return None
        raise


_lock = threading.Lock()
_jobs = {}


def start(s3, bucket, cohort_id):
    rid = run_id(cohort_id)
    with _lock:
        if any(j['state'] == 'running' for j in _jobs.values()):
            raise ValueError('A p_remove training job is already running')
        _jobs[rid] = {'run_id': rid, 'state': 'running', 'started': time.time()}

    def work():
        try:
            train_oof(s3, bucket, cohort_id)
            state = {'state': 'completed'}
        except Exception as exc:
            state = {'state': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
        with _lock:
            _jobs[rid].update(state, finished=time.time())
    threading.Thread(target=work, daemon=True).start()
    return dict(_jobs[rid])


def status(s3, bucket, rid):
    with _lock:
        job = dict(_jobs.get(rid, {}))
    result = saved(s3, bucket, rid)
    if job.get('state') in ('running', 'failed'):
        return job
    if result:
        return {'run_id': rid, 'state': 'completed', 'result': result}
    return job or {'run_id': rid, 'state': 'not_found'}
