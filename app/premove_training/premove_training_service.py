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
MODEL_IDS = {'b1': 'premove-b1-hgb-isotonic-v1', 't1': 'premove-t1-cnn33-isotonic-v1'}
PATCH = 33
T1_TRAIN_CAP = 200_000
T1_EPOCHS = 6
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


def b1_fit_predict(frame):
    x = frame[spec.PREDICTOR_ALLOWLIST].to_numpy(dtype=float)
    y = (frame.label.to_numpy() == 0).astype(int)
    return lambda train, test: new_model().fit(x[train], y[train]).predict_proba(x[test])[:, 1]


def grouped_oof(frame, n_folds=None, fit_predict=None):
    y = (frame.label.to_numpy() == 0).astype(int)
    folds = fold_assignment(frame.source_group, n_folds or min(MAX_FOLDS, frame.source_group.nunique()))
    k = int(folds.max()) + 1
    fit_predict = fit_predict or b1_fit_predict(frame)
    raw = np.zeros(len(frame))
    for f in range(k):
        test = folds == f
        if y[~test].min() == y[~test].max():
            raise ValueError('A training fold contains only one class')
        raw[test] = fit_predict(np.flatnonzero(~test), np.flatnonzero(test))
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


def evaluate(frame, probability, arm='b1'):
    thresholds = {}
    for t in THRESHOLD_GRID:
        removed, region = region_policy(frame, probability, t)
        thresholds[str(t)] = {'pooled': metrics(frame, removed, region), 'by_group': per_group(frame, removed, region)}
    headline = thresholds[str(INCUMBENT_THRESHOLD)]
    incumbent = frame.safe_remove.to_numpy().astype(bool)
    return {'challenger_' + arm: headline, 'incumbent_b0': {'pooled': metrics(frame, incumbent),
                                                        'by_group': per_group(frame, incumbent)},
            'threshold_sensitivity': {t: v['pooled'] for t, v in thresholds.items()},
            'headline_threshold': INCUMBENT_THRESHOLD, 'thresholds_frozen': False}


def run_id(cohort_id, arm='b1'):
    return hashlib.sha256(f'{cohort_id}|{spec.spec_lock_id()}|{MODEL_IDS[arm]}'.encode()).hexdigest()


def load_pages(s3, bucket, cohort):
    """Observed page pixels, verified against the observable lock written before any truth was read."""
    pages = {}
    for ref in cohort['datasets']:
        base = cohorts.DATASETS + ref['dataset_id'] + '/'
        files = json.loads(cohorts.get(s3, bucket, base + 'COMMIT.json'))['files']
        if 'observed_pages.npz' not in files:
            raise ValueError(f"Dataset {ref['dataset_id'][:8]} has no observed pages; rebuild it for T1")
        lock = json.loads(cohorts.get(s3, bucket, base + 'observable_lock.json'))
        expected = {r['page']: r.get('observed_pixels_sha256') for r in lock['pages']}
        with np.load(io.BytesIO(cohorts.get(s3, bucket, base + 'observed_pages.npz', files['observed_pages.npz']))) as z:
            for page in z.files:
                array = z[page]
                if hashlib.sha256(array.tobytes()).hexdigest() != expected.get(page):
                    raise ValueError(f'{page}: observed pixels differ from the observable lock')
                pages[(ref['dataset_id'], page)] = array
    return pages


def page_stacks(frame, pages):
    """Per page: observed, candidate mask and p_print rasters, padded so every patch is in range."""
    pad = PATCH // 2
    stacks = {}
    for (dataset, page), index in frame.groupby(['dataset_id', 'page'], sort=False).indices.items():
        observed = pages[(dataset, page)]
        stack = np.zeros((3,) + observed.shape, np.uint8)
        ys, xs = frame.y.to_numpy()[index], frame.x.to_numpy()[index]
        stack[0] = observed
        stack[1, ys, xs] = 255
        stack[2, ys, xs] = np.clip(frame.p_print.to_numpy()[index] * 255, 0, 255).astype(np.uint8)
        stacks[(dataset, page)] = np.pad(stack, ((0, 0), (pad, pad), (pad, pad)), constant_values=0)
        stacks[(dataset, page)][0, :pad] = stacks[(dataset, page)][0, -pad:] = 255
        stacks[(dataset, page)][0, :, :pad] = stacks[(dataset, page)][0, :, -pad:] = 255
    return stacks


def gather(frame, stacks, index):
    """Float32 patches (n, 3, 33, 33) for the candidates at `index`, in order."""
    offsets = np.arange(PATCH)
    out = np.empty((len(index), 3, PATCH, PATCH), np.float32)
    keys = list(zip(frame.dataset_id.to_numpy()[index], frame.page.to_numpy()[index]))
    ys, xs = frame.y.to_numpy()[index], frame.x.to_numpy()[index]
    groups = {}
    for position, key in enumerate(keys):
        groups.setdefault(key, []).append(position)
    for key, positions in groups.items():
        positions = np.array(positions)
        rows = ys[positions][:, None, None] + offsets[None, :, None]
        cols = xs[positions][:, None, None] + offsets[None, None, :]
        out[positions] = stacks[key][:, rows, cols].transpose(1, 0, 2, 3) / 255.0
    return out


def t1_fit_predict(frame, pages, seed=42, epochs=None):
    import torch
    from torch import nn
    stacks = page_stacks(frame, pages)
    y = (frame.label.to_numpy() == 0).astype(np.float32)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    def fit_predict(train, test):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if len(train) > T1_TRAIN_CAP:
            train = rng.choice(train, T1_TRAIN_CAP, replace=False)
        net = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), nn.AdaptiveAvgPool2d(1),
                            nn.Flatten(), nn.Linear(64, 1)).to(device)
        positive = float(y[train].mean())
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - positive) / max(positive, 1e-6), device=device))
        optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(epochs or T1_EPOCHS):
            net.train()
            order = rng.permutation(train)
            for start in range(0, len(order), 512):
                batch = order[start:start + 512]
                x = torch.from_numpy(gather(frame, stacks, batch)).to(device)
                optimiser.zero_grad()
                loss_fn(net(x).squeeze(1), torch.from_numpy(y[batch]).to(device)).backward()
                optimiser.step()
        net.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(test), 2048):
                x = torch.from_numpy(gather(frame, stacks, test[start:start + 2048])).to(device)
                scores.append(torch.sigmoid(net(x).squeeze(1)).cpu().numpy())
        return np.concatenate(scores)
    return fit_predict


def train_oof(s3, bucket, cohort_id, arm='b1'):
    cohort, frame = load_frame(s3, bucket, cohort_id)
    if not cohort.get('enough_groups_for_grouped_oof'):
        raise ValueError(f"Grouped OOF needs at least {cohorts.OOF_GROUPS} source groups; cohort has "
                         f"{cohort['source_groups']}")
    fit_predict = None
    if arm == 't1':
        fit_predict = t1_fit_predict(frame, load_pages(s3, bucket, cohort))
    folds, raw, calibrated = grouped_oof(frame, fit_predict=fit_predict)
    result = {'schema': 'premove-oof-run-v1', 'run_id': run_id(cohort_id, arm), 'cohort_id': cohort_id,
              'arm': arm, 'model': MODEL_IDS[arm],
              'patch': PATCH if arm == 't1' else None,
              'train_cap_per_fold': T1_TRAIN_CAP if arm == 't1' else None, 'spec_lock_id': spec.spec_lock_id(), 'role': 'DEVELOPMENT_ONLY',
              'folds': int(folds.max()) + 1, 'candidates': len(frame),
              'target': 'REMOVE vs not REMOVE', 'decision_unit': 'page-global 8-connected run, minimum size 2',
              'evaluation': evaluate(frame, calibrated, arm), 'promotion': 'NOT_AUTHORISED'}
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


def start(s3, bucket, cohort_id, arm='b1'):
    if arm not in MODEL_IDS:
        raise ValueError('Unknown arm')
    rid = run_id(cohort_id, arm)
    with _lock:
        if any(j['state'] == 'running' for j in _jobs.values()):
            raise ValueError('A p_remove training job is already running')
        _jobs[rid] = {'run_id': rid, 'state': 'running', 'started': time.time()}

    def work():
        try:
            train_oof(s3, bucket, cohort_id, arm)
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
