"""B1 scalar p_remove challenger: source-group OOF, cross-fitted calibration, region policy.

Development only. Thresholds reported here are sensitivity evidence and are not frozen.
"""
import contextlib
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
T1_TRAIN_CAP = 600_000
T1_EPOCHS = 10
# A region is catastrophic when it contains enough false-REMOVE pixels, absolutely or as a fraction of its size.
# Proposed development definition; not frozen.
CATASTROPHIC_MIN_FALSE_PIXELS = 5
CATASTROPHIC_MIN_FALSE_FRACTION = 0.25
# Reference share of REMOVE rows in the incumbent's Notebook 50 development population (25,469 of 34,444).
INCUMBENT_REMOVE_SHARE = 25469 / 34444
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


def b1_fit_predict(frame, models=None):
    x = frame[spec.PREDICTOR_ALLOWLIST].to_numpy(dtype=float)
    y = (frame.label.to_numpy() == 0).astype(int)

    def fit_predict(train, test):
        model = new_model().fit(x[train], y[train])
        if models is not None:
            models.append(model)
        return model.predict_proba(x[test])[:, 1]
    return fit_predict


def grouped_oof(frame, n_folds=None, fit_predict=None, cancelled=None, report=None, calibrators=None):
    y = (frame.label.to_numpy() == 0).astype(int)
    folds = fold_assignment(frame.source_group, n_folds or min(MAX_FOLDS, frame.source_group.nunique()))
    k = int(folds.max()) + 1
    fit_predict = fit_predict or b1_fit_predict(frame)
    raw = np.zeros(len(frame))
    for f in range(k):
        if cancelled and cancelled():
            raise RuntimeError('Cancelled')
        if report:
            report(stage='training_fold', fold=f + 1, folds_total=k, epoch=0, progress_percent=int(90 * f / k))
        test = folds == f
        if y[~test].min() == y[~test].max():
            raise ValueError('A training fold contains only one class')
        raw[test] = fit_predict(np.flatnonzero(~test), np.flatnonzero(test))
    if report:
        report(stage='calibrating', progress_percent=92)
    # Cross-fitted calibration: each fold is calibrated using only other folds' out-of-fold scores.
    calibrated = np.zeros(len(frame))
    for f in range(k):
        test = folds == f
        iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(raw[~test], y[~test])
        if calibrators is not None:
            calibrators.append(iso)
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
    out = {'pages': int(frame.page.nunique()), 'removed': int(removed.sum()),
           'correct_remove': int((removed & (labels == 'REMOVE')).sum()),
           'false_remove': int((removed & np.isin(labels, FALSE_REMOVE)).sum()),
           'false_remove_protect': int((removed & (labels == 'PROTECT')).sum()),
           'uncertain_removed': int((removed & (labels == 'UNCERTAIN')).sum())}
    out['remove_coverage'] = out['correct_remove'] / total_remove if total_remove else None
    if region is not None:
        ids, size = np.unique(region[removed], return_counts=True)
        false_ids, false = np.unique(region[removed & np.isin(labels, FALSE_REMOVE)], return_counts=True)
        fraction = false / size[np.searchsorted(ids, false_ids)]
        out['regions'] = int(len(ids))
        out['regions_with_false_remove'] = int(len(false_ids))
        out['catastrophic_regions'] = int(((false >= CATASTROPHIC_MIN_FALSE_PIXELS)
                                           | (fraction >= CATASTROPHIC_MIN_FALSE_FRACTION)).sum())
    return out


def worst_regions(frame, removed, region, limit=25):
    """Regions with false-REMOVE pixels, largest first, for manual inspection."""
    labels = frame.label.map(cohorts.LABEL_NAMES).to_numpy()
    false = removed & np.isin(labels, FALSE_REMOVE)
    if not false.any():
        return []
    ids, size = np.unique(region[removed], return_counts=True)
    sizes = dict(zip(ids.tolist(), size.tolist()))
    rows = []
    for rid in np.unique(region[false]):
        inside = np.flatnonzero(removed & (region == rid))
        bad = int(false[inside].sum())
        first = frame.iloc[inside[0]]
        rows.append({'source_group': str(first.source_group), 'page': str(first.page), 'region_size': sizes[int(rid)],
                     'false_pixels': bad, 'false_fraction': bad / sizes[int(rid)],
                     'y_range': [int(frame.y.to_numpy()[inside].min()), int(frame.y.to_numpy()[inside].max())],
                     'x_range': [int(frame.x.to_numpy()[inside].min()), int(frame.x.to_numpy()[inside].max())],
                     'catastrophic': bool(bad >= CATASTROPHIC_MIN_FALSE_PIXELS
                                          or bad / sizes[int(rid)] >= CATASTROPHIC_MIN_FALSE_FRACTION)})
    return sorted(rows, key=lambda r: (-r['false_pixels'], r['page']))[:limit]


def label_diagnostics(frame):
    """Label mix for sanity-checking the label rule. The incumbent's per-pixel diagnostic_class table is not in
    the repository, so only the aggregate REMOVE share can be compared."""
    names = frame.label.map(cohorts.LABEL_NAMES)
    counts = names.value_counts()
    total = int(len(frame))
    share = lambda c: {n: float(c.get(n, 0) / max(int(c.sum()), 1)) for n in cohorts.LABEL_NAMES.values()}
    return {'candidates': total, 'counts': {n: int(counts.get(n, 0)) for n in cohorts.LABEL_NAMES.values()},
            'shares': share(counts),
            'by_group_shares': {str(g): share(names.iloc[i].value_counts())
                                for g, i in frame.groupby('source_group').indices.items()},
            'incumbent_population_remove_share': INCUMBENT_REMOVE_SHARE,
            'note': 'RECONSTRUCT is expected to be near-empty inside M3; a large share suggests the label rule '
                    'or registration needs review'}


def per_group(frame, removed, region=None):
    return {str(g): metrics(frame.iloc[i], removed[i], None if region is None else region[i])
            for g, i in frame.groupby('source_group').indices.items()}


def wilson_upper(errors, n, z=1.96):
    if n == 0:
        return None
    p = errors / n
    centre = p + z * z / (2 * n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre + margin) / (1 + z * z / n))


def score_gates(evaluation, gates=None):
    """Score the proposed, unfrozen gates. Indicative only; never an approval."""
    gates = gates or spec.specification()['design']['proposed_numeric_gates']
    arm = next(k for k in evaluation if k.startswith('challenger_'))
    pooled, groups = evaluation[arm]['pooled'], evaluation[arm]['by_group']
    n, bad, good = pooled['removed'], pooled['false_remove'], pooled['correct_remove']
    rate, upper = (bad / n if n else None), wilson_upper(bad, n)
    ratio = bad / good if good else None
    eligible = {g: m for g, m in groups.items() if m['pages'] >= gates['per_group_min_eligible_pages']}
    group_ratios = {g: (m['false_remove'] / m['correct_remove'] if m['correct_remove'] else None)
                    for g, m in eligible.items()}
    catastrophic = sum(m.get('catastrophic_regions', 0) for m in groups.values())

    def check(name, value, ok, limit):
        status = 'NOT_EVALUATED' if value is None else ('PASS' if ok else 'FAIL')
        return {'gate': name, 'value': value, 'limit': limit, 'status': status}

    results = [
        check('pooled_false_remove_rate', rate, rate is not None and rate <= gates['pooled_false_remove_rate_max'],
              gates['pooled_false_remove_rate_max']),
        check('pooled_false_remove_rate_wilson95_upper', upper,
              upper is not None and upper <= gates['pooled_false_remove_rate_wilson95_upper_max'],
              gates['pooled_false_remove_rate_wilson95_upper_max']),
        check('false_to_true_ratio_pooled', ratio, ratio is not None and ratio <= gates['false_to_true_ratio_pooled_max'],
              gates['false_to_true_ratio_pooled_max']),
        check('false_to_true_ratio_per_group', (max(v for v in group_ratios.values() if v is not None)
                                                if any(v is not None for v in group_ratios.values()) else None),
              all(v is not None and v <= gates['false_to_true_ratio_per_group_max'] for v in group_ratios.values()),
              gates['false_to_true_ratio_per_group_max']),
        check('catastrophic_regions', catastrophic, catastrophic == gates['catastrophic_regions'],
              gates['catastrophic_regions']),
        {'gate': 'sparse_hard_negative_false_rate', 'value': None, 'limit': gates['sparse_hard_negative_false_rate_max'],
         'status': 'NOT_EVALUATED'},
        {'gate': 'minimum_coverage', 'value': pooled['remove_coverage'], 'limit': gates['minimum_coverage'],
         'status': 'NOT_EVALUATED'},
    ]
    failed = [r['gate'] for r in results if r['status'] == 'FAIL']
    return {'status': gates['status'], 'overall': 'FAIL' if failed else 'INDICATIVE_PASS_ON_EVALUATED_GATES',
            'failed': failed, 'results': results,
            'catastrophic_definition': {'min_false_pixels': CATASTROPHIC_MIN_FALSE_PIXELS,
                                        'min_false_fraction': CATASTROPHIC_MIN_FALSE_FRACTION,
                                        'rule': 'region with false-REMOVE pixels >= min_false_pixels or '
                                                'false fraction >= min_false_fraction (proposed, not frozen)'},
            'caveats': ['p_print was trained on these same pages, so the p_print predictor is in-sample and '
                        'results may be optimistic',
                        'no page-clustered bootstrap; sparse/hard-negative and coverage gates not evaluated',
                        'proposed gates are not frozen; this is development evidence, not approval']}


def evaluate(frame, probability, arm='b1'):
    thresholds = {}
    for t in THRESHOLD_GRID:
        removed, region = region_policy(frame, probability, t)
        thresholds[str(t)] = {'pooled': metrics(frame, removed, region), 'by_group': per_group(frame, removed, region)}
    headline = thresholds[str(INCUMBENT_THRESHOLD)]
    removed, region = region_policy(frame, probability, INCUMBENT_THRESHOLD)
    headline = dict(headline, worst_false_regions=worst_regions(frame, removed, region))
    incumbent = frame.safe_remove.to_numpy().astype(bool)
    return {'challenger_' + arm: headline, 'incumbent_b0': {'pooled': metrics(frame, incumbent),
                                                        'by_group': per_group(frame, incumbent)},
            'threshold_sensitivity': {t: v['pooled'] for t, v in thresholds.items()},
            'headline_threshold': INCUMBENT_THRESHOLD, 'thresholds_frozen': False}


def run_id(cohort_id, arm='b1', train_cap=None, epochs=None):
    budget = f'|{train_cap or T1_TRAIN_CAP}|{epochs or T1_EPOCHS}' if arm == 't1' else ''
    return hashlib.sha256(f'{cohort_id}|{spec.spec_lock_id()}|{MODEL_IDS[arm]}{budget}'.encode()).hexdigest()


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


def t1_fit_predict(frame, pages, seed=42, epochs=None, train_cap=None, report=None, models=None):
    import torch
    from torch import nn
    train_cap = train_cap or T1_TRAIN_CAP
    stacks = page_stacks(frame, pages)
    y = (frame.label.to_numpy() == 0).astype(np.float32)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if report:
        report(device=torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu', epochs_total=epochs or T1_EPOCHS,
               train_cap=train_cap)

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    def fit_predict(train, test):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if len(train) > train_cap:
            train = rng.choice(train, train_cap, replace=False)
        net = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), nn.AdaptiveAvgPool2d(1),
                            nn.Flatten(), nn.Linear(64, 1)).to(device)
        positive = float(y[train].mean())
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - positive) / max(positive, 1e-6), device=device))
        optimiser = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
        for epoch in range(epochs or T1_EPOCHS):
            net.train()
            total = 0.0
            order = rng.permutation(train)
            for start in range(0, len(order), 512):
                batch = order[start:start + 512]
                x = torch.from_numpy(gather(frame, stacks, batch)).to(device)
                optimiser.zero_grad()
                loss = loss_fn(net(x).squeeze(1), torch.from_numpy(y[batch]).to(device))
                loss.backward()
                optimiser.step()
                total += float(loss) * len(batch)
            if report:
                report(stage='epoch_complete', epoch=epoch + 1, latest_loss=total / len(order))
        net.eval()
        if models is not None:
            models.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
        if report:
            report(stage='scoring_heldout')
        scores = []
        with torch.no_grad():
            for start in range(0, len(test), 2048):
                x = torch.from_numpy(gather(frame, stacks, test[start:start + 2048])).to(device)
                scores.append(torch.sigmoid(net(x).squeeze(1)).cpu().numpy())
        return np.concatenate(scores)
    return fit_predict


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('T1 training requires a CUDA GPU')


def train_oof(s3, bucket, cohort_id, arm='b1', cancelled=None, report=None, train_cap=None, epochs=None):
    if arm == 't1':
        require_gpu()
    report = report or (lambda **fields: None)
    report(stage='loading_cohort', arm=arm, progress_percent=1)
    cohort, frame = load_frame(s3, bucket, cohort_id)
    report(candidates=len(frame), source_groups=int(frame.source_group.nunique()), pages=int(frame.page.nunique()))
    if not cohort.get('enough_groups_for_grouped_oof'):
        raise ValueError(f"Grouped OOF needs at least {cohorts.OOF_GROUPS} source groups; cohort has "
                         f"{cohort['source_groups']}")
    models, calibrators = [], []
    fit_predict = b1_fit_predict(frame, models)
    lane = contextlib.nullcontext()
    if arm == 't1':
        report(stage='loading_pages', progress_percent=3)
        pages = load_pages(s3, bucket, cohort)
        report(stage='building_patches', progress_percent=5)
        fit_predict = t1_fit_predict(frame, pages, epochs=epochs, train_cap=train_cap, report=report,
                                     models=models)
        from app.pprint_training.pprint_gpu_lane import gpu_lane
        report(stage='waiting_for_gpu')
        lane = gpu_lane(cancelled)
    with lane:
        folds, raw, calibrated = grouped_oof(frame, fit_predict=fit_predict, cancelled=cancelled, report=report,
                                           calibrators=calibrators)
    report(stage='evaluating', progress_percent=95)
    evaluation = evaluate(frame, calibrated, arm)
    result = {'schema': 'premove-oof-run-v1', 'run_id': run_id(cohort_id, arm, train_cap, epochs), 'cohort_id': cohort_id,
              'arm': arm, 'model': MODEL_IDS[arm],
              'patch': PATCH if arm == 't1' else None,
              'train_cap_per_fold': (train_cap or T1_TRAIN_CAP) if arm == 't1' else None,
              'epochs': (epochs or T1_EPOCHS) if arm == 't1' else None, 'label_diagnostics': label_diagnostics(frame), 'spec_lock_id': spec.spec_lock_id(), 'role': 'DEVELOPMENT_ONLY',
              'folds': int(folds.max()) + 1, 'candidates': len(frame),
              'target': 'REMOVE vs not REMOVE', 'decision_unit': 'page-global 8-connected run, minimum size 2',
              'evaluation': evaluation, 'gates': score_gates(evaluation), 'promotion': 'NOT_AUTHORISED'}
    report(stage='publishing', progress_percent=96)
    publish(s3, bucket, result, frame, folds, raw, calibrated, models, calibrators, arm)
    return result


def publish(s3, bucket, result, frame, folds, raw, calibrated, models, calibrators, arm):
    """Store every run artefact under the run prefix; result.json is written last as the completion marker."""
    import joblib
    base = RUNS + result['run_id'] + '/'
    removed, region = region_policy(frame, calibrated, INCUMBENT_THRESHOLD)
    predictions = frame[['dataset_id', 'candidate_id', 'page', 'source_group', 'y', 'x', 'label', 'safe_remove']].assign(
        fold=folds, raw_score=raw, calibrated_score=calibrated, headline_removed=removed, region_id=region)
    files = {}

    def dump(name, writer):
        buffer = io.BytesIO()
        writer(buffer)
        data = buffer.getvalue()
        files[name] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
        s3.put_object(Bucket=bucket, Key=base + name, Body=data)

    dump('oof_predictions.parquet', lambda b: predictions.to_parquet(b, index=False))
    for k, iso in enumerate(calibrators):
        dump(f'calibrators/fold_{k}.joblib', lambda b, m=iso: joblib.dump(m, b))
    for k, model in enumerate(models):
        if arm == 't1':
            import torch
            dump(f'models/fold_{k}.pt', lambda b, m=model: torch.save(m, b))
        else:
            dump(f'models/fold_{k}.joblib', lambda b, m=model: joblib.dump(m, b))
    manifest = {'schema': 'premove-run-artifacts-v1', 'run_id': result['run_id'], 'cohort_id': result['cohort_id'],
                'spec_lock_id': result['spec_lock_id'], 'arm': arm, 'model': result['model'],
                'datasets': sorted(frame.dataset_id.unique().tolist()), 'role': 'DEVELOPMENT_ONLY',
                'fold_models': 'trained on the other folds; fold k scores fold k only', 'files': files}
    s3.put_object(Bucket=bucket, Key=base + 'run_manifest.json', Body=json.dumps(manifest, sort_keys=True).encode())
    result['artifacts'] = sorted(files) + ['run_manifest.json', 'result.json']
    s3.put_object(Bucket=bucket, Key=base + 'result.json', Body=json.dumps(result, sort_keys=True).encode())


def saved(s3, bucket, rid):
    try:
        return json.loads(cohorts.get(s3, bucket, RUNS + rid + '/result.json'))
    except Exception as exc:
        if getattr(exc, 'response', {}).get('Error', {}).get('Code') in ('NoSuchKey', '404'):
            return None
        raise


_lock = threading.Lock()
_jobs = {}
_stops = {}


def start(s3, bucket, cohort_id, arm='b1', train_cap=None, epochs=None):
    if arm not in MODEL_IDS:
        raise ValueError('Unknown arm')
    if arm == 't1':
        require_gpu()
    rid = run_id(cohort_id, arm, train_cap, epochs)
    with _lock:
        if any(j['state'] == 'running' for j in _jobs.values()):
            raise ValueError('A p_remove training job is already running')
        _jobs[rid] = {'run_id': rid, 'state': 'running', 'started': time.time()}
        stop = _stops[rid] = threading.Event()

    def report(**fields):
        with _lock:
            _jobs[rid].update(fields)

    def work():
        try:
            train_oof(s3, bucket, cohort_id, arm, stop.is_set, report, train_cap, epochs)
            state = {'state': 'completed'}
        except Exception as exc:
            state = {'state': 'cancelled' if stop.is_set() else 'failed', 'error': f'{type(exc).__name__}: {exc}'}
        with _lock:
            _jobs[rid].update(state, finished=time.time())
    threading.Thread(target=work, daemon=True).start()
    return dict(_jobs[rid])


def cancel(rid):
    with _lock:
        job = _jobs.get(rid)
        if not job or job['state'] != 'running':
            raise ValueError('No running job with that ID')
        _stops[rid].set()
    return {'run_id': rid, 'state': 'cancelling'}


def list_runs(s3, bucket):
    """Saved runs plus any job active in this process."""
    ids, token = set(), None
    while True:
        kw = {'Bucket': bucket, 'Prefix': RUNS, 'MaxKeys': 1000}
        if token:
            kw['ContinuationToken'] = token
        page = s3.list_objects_v2(**kw)
        for obj in page.get('Contents', []):
            if obj['Key'].endswith('/result.json'):
                ids.add(obj['Key'][len(RUNS):-len('/result.json')])
        token = page.get('NextContinuationToken')
        if not page.get('IsTruncated'):
            break
    runs = []
    for rid in sorted(ids):
        r = saved(s3, bucket, rid)
        if r:
            runs.append({'run_id': rid, 'cohort_id': r['cohort_id'], 'arm': r.get('arm', 'b1'),
                         'gates': r.get('gates', {}).get('overall'), 'state': 'completed'})
    with _lock:
        active = [dict(j) for j in _jobs.values() if j['state'] == 'running']
    return {'runs': runs, 'active': active}


def status(s3, bucket, rid):
    with _lock:
        job = dict(_jobs.get(rid, {}))
    result = saved(s3, bucket, rid)
    if job.get('state') in ('running', 'failed', 'cancelled'):
        return job
    if result:
        return {'run_id': rid, 'state': 'completed', 'result': result}
    return job or {'run_id': rid, 'state': 'not_found'}
