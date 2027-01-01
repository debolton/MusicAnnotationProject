"""B1 scalar p_remove challenger: source-group OOF, cross-fitted calibration, region policy.

Development only. Thresholds reported here are sensitivity evidence and are not frozen.
"""
import contextlib
import hashlib
import io
import json
import re
import threading
import time
import uuid

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import make_pipeline

from app.training_timing import CudaBatchProfile as _T1CudaProfile
from app.training_status import StatusUploader
from app.pprint_training.pprint_cpu_prefetch import prefetch_cpu_batches
from . import premove_cohorts as cohorts
from . import premove_spec as spec

RUNS = 'music_annotation_evidence/v89_p_remove/runs/'
MODEL_IDS = {'b1': 'premove-b1-hgb-isotonic-v2', 't1': 'premove-t1-cnn33-isotonic-v2'}
PATCH = 33
T1_BATCH_SIZE = 512
T1_PROGRESS_INTERVAL = 2.0
T1_CUDA_PROFILE_INTERVAL = 64
T1_TRAIN_CAP = 1_500_000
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


def grouped_oof(frame, n_folds=None, fit_predict=None, cancelled=None, report=None,
                calibrators=None, resume_raw=None, fold_complete=None, models=None, fit_timing=None):
    y = (frame.label.to_numpy() == 0).astype(int)
    folds = fold_assignment(frame.source_group, n_folds or min(MAX_FOLDS, frame.source_group.nunique()))
    k = int(folds.max()) + 1
    fit_predict = fit_predict or b1_fit_predict(frame)
    raw = np.zeros(len(frame))
    for f in range(k):
        if cancelled and cancelled():
            raise RuntimeError('Cancelled')
        if report:
            report(stage='training_fold', fold=f + 1, folds_total=k, epoch=0, batch=0, batches=0,
                   latest_loss=None, progress_percent=int(90 * f / k))
        test = folds == f
        if y[~test].min() == y[~test].max():
            raise ValueError('A training fold contains only one class')
        if resume_raw and f in resume_raw:
            values=np.asarray(resume_raw[f],dtype=np.float64)
            if len(values)!=int(test.sum()) or not np.isfinite(values).all():
                raise ValueError('Saved fold predictions do not match the verified cohort')
            raw[test]=values
            if models is not None:models.append(None)
            if report:report(stage='verified_fold_reused',fold=f+1,folds_total=k,
                             progress_percent=int(90*(f+1)/k))
            continue
        started = time.perf_counter()
        values=fit_predict(np.flatnonzero(~test), np.flatnonzero(test))
        if fit_timing:
            fit_timing(f, time.perf_counter() - started)
        raw[test]=values
        if fold_complete:
            fold_complete(f, np.flatnonzero(test), values)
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
    return {'challenger_' + arm: {'status':'EVALUATED',**headline},
            'incumbent_b0': {'status':'FROZEN_INCUMBENT_EVALUATED',
                             'pooled': metrics(frame, incumbent),
                             'by_group': per_group(frame, incumbent)},
            'threshold_sensitivity': {t: v['pooled'] for t, v in thresholds.items()},
            'headline_threshold': INCUMBENT_THRESHOLD, 'thresholds_frozen': False}


def run_id(cohort_id, arm='b1', train_cap=None, epochs=None, mixed_precision=False):
    budget = f'|{train_cap or T1_TRAIN_CAP}|{epochs or T1_EPOCHS}' if arm == 't1' else ''
    if arm == 't1' and mixed_precision:
        budget += '|cuda-amp-fp16'
    return hashlib.sha256(f'{cohort_id}|{spec.spec_lock_id()}|{MODEL_IDS[arm]}{budget}'.encode()).hexdigest()


def _fold_object_name(fold):
    return f'fold_evidence/fold_{int(fold)}'


def _read_fold(s3,bucket,rid,fold,frame,folds):
    base=RUNS+rid+'/'
    key=base+_fold_object_name(fold)+'_COMMIT.json'
    try:
        commit=json.loads(cohorts.get(s3,bucket,key))
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') in ('NoSuchKey','404','NotFound'):
            return None
        raise
    if (commit.get('schema')!='premove-fold-evidence-v1' or commit.get('run_id')!=rid
            or commit.get('fold')!=int(fold) or commit.get('cohort_id')!=frame.attrs.get('cohort_id')):
        raise ValueError('Saved premove fold identity mismatch')
    indexes=np.flatnonzero(folds==fold)
    expected=frame.iloc[indexes][['dataset_id','candidate_id','page','source_group','y','x','label']].reset_index(drop=True)
    if commit.get('rows')!=len(expected):raise ValueError('Saved premove fold row count mismatch')
    files=commit.get('files',{})
    if set(files)!={'predictions.parquet','model.bin'}:
        raise ValueError('Saved premove fold inventory is incomplete')
    pred_bytes=cohorts.get(s3,bucket,base+_fold_object_name(fold)+'/predictions.parquet',files['predictions.parquet'])
    saved=pd.read_parquet(io.BytesIO(pred_bytes))
    columns=list(expected.columns)
    if len(saved)!=len(expected) or not saved[columns].reset_index(drop=True).equals(expected):
        raise ValueError('Saved premove fold population differs from the verified cohort')
    values=saved.raw_score.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values<0)|(values>1)):
        raise ValueError('Saved premove fold scores are invalid')
    cohorts.get(s3,bucket,base+_fold_object_name(fold)+'/model.bin',files['model.bin'])
    return values


def _save_fold(s3,bucket,rid,fold,frame,indexes,values,model,arm):
    import joblib
    base=RUNS+rid+'/'+_fold_object_name(fold)+'/'
    selected=frame.iloc[indexes][['dataset_id','candidate_id','page','source_group','y','x','label']].copy()
    selected['raw_score']=np.asarray(values,dtype=np.float64)
    buffer=io.BytesIO();selected.to_parquet(buffer,index=False);predictions=buffer.getvalue()
    if arm=='t1':
        import torch
        model_buffer=io.BytesIO();torch.save(model,model_buffer);model_bytes=model_buffer.getvalue()
    else:
        model_buffer=io.BytesIO();joblib.dump(model,model_buffer);model_bytes=model_buffer.getvalue()
    files={}
    for name,data in [('predictions.parquet',predictions),('model.bin',model_bytes)]:
        digest=hashlib.sha256(data).hexdigest()
        s3.put_object(Bucket=bucket,Key=base+name,Body=data)
        files[name]=digest
    commit={'schema':'premove-fold-evidence-v1','run_id':rid,'cohort_id':frame.attrs['cohort_id'],
            'fold':int(fold),'rows':len(selected),'files':files}
    s3.put_object(Bucket=bucket,Key=base[:-1]+'_COMMIT.json',
                  Body=json.dumps(commit,sort_keys=True).encode())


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


def patch_views(stacks):
    return {key: np.lib.stride_tricks.sliding_window_view(stack, (PATCH, PATCH), axis=(1, 2))
            for key, stack in stacks.items()}


def gather(frame, views, index):
    """Float32 patches (n, 3, 33, 33) for the candidates at `index`, in order."""
    out = np.empty((len(index), 3, PATCH, PATCH), np.float32)
    keys = list(zip(frame.dataset_id.to_numpy()[index], frame.page.to_numpy()[index]))
    ys, xs = frame.y.to_numpy()[index], frame.x.to_numpy()[index]
    if np.any(ys < 0) or np.any(xs < 0):
        raise ValueError('Patch coordinates must be nonnegative')
    groups = {}
    for position, key in enumerate(keys):
        groups.setdefault(key, []).append(position)
    for key, positions in groups.items():
        positions = np.array(positions)
        patches = views[key][:, ys[positions], xs[positions]].transpose(1, 0, 2, 3)
        out[positions] = np.divide(patches, np.float32(255), dtype=np.float32)
    return out


def t1_batches(frame, views, order, y, pin_memory=False):
    import torch
    for start in range(0, len(order), T1_BATCH_SIZE):
        batch = order[start:start + T1_BATCH_SIZE]
        tick = time.perf_counter()
        x = torch.from_numpy(gather(frame, views, batch))
        labels = torch.from_numpy(y[batch])
        if pin_memory:
            x = x.pin_memory()
            labels = labels.pin_memory()
        yield x, labels, time.perf_counter() - tick


def t1_batch_progress(report, epoch, batches):
    if report:
        report(stage='training_batch', epoch=epoch, batch=0, batches=batches, loss_is_live=False)
    last_report = time.monotonic()

    def update(batch, get_loss=None):
        nonlocal last_report
        if report and batch < batches and time.monotonic() - last_report >= T1_PROGRESS_INTERVAL:
            fields = {'stage': 'training_batch', 'epoch': epoch, 'batch': batch, 'batches': batches}
            if get_loss is not None:
                fields.update(latest_loss=get_loss(), loss_is_live=True)
            report(**fields)
            last_report = time.monotonic()
    return update


def t1_fit_predict(frame, pages, seed=42, epochs=None, train_cap=None, report=None, models=None,
                   timing=None, mixed_precision=False):
    import torch
    from torch import nn
    train_cap = train_cap or T1_TRAIN_CAP
    views = patch_views(page_stacks(frame, pages))
    y = (frame.label.to_numpy() == 0).astype(np.float32)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if mixed_precision and device != 'cuda':
        raise ValueError('T1 mixed precision requires a CUDA GPU')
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
        scaler = torch.amp.GradScaler('cuda') if mixed_precision else None
        for epoch in range(epochs or T1_EPOCHS):
            epoch_started = time.perf_counter()
            prepare_seconds = wait_seconds = transfer_seconds = compute_seconds = loss_seconds = 0.0
            progress_seconds = 0.0
            progress_loss_seconds = progress_status_seconds = 0.0
            progress_loss_reads = 0
            forward_seconds = backward_seconds = optimizer_seconds = 0.0
            cuda_profile = _T1CudaProfile(torch.cuda, T1_CUDA_PROFILE_INTERVAL) if timing and device == 'cuda' else None
            net.train()
            total = 0.0
            batch_losses = [] if device == 'cuda' else None
            order = rng.permutation(train)
            batches_total = (len(order) + T1_BATCH_SIZE - 1) // T1_BATCH_SIZE
            def timed_report(**fields):
                nonlocal progress_status_seconds
                started = time.perf_counter()
                try:
                    report(**fields)
                finally:
                    progress_status_seconds += time.perf_counter() - started
            tick = time.perf_counter()
            batch_progress = t1_batch_progress(timed_report if report else None, epoch + 1, batches_total)
            progress_seconds += time.perf_counter() - tick
            batches = t1_batches(frame, views, order, y, pin_memory=device == 'cuda')
            pipeline = prefetch_cpu_batches(batches, max_prefetch=1) if device == 'cuda' else contextlib.nullcontext(batches)
            with pipeline as prepared:
                previous = time.perf_counter()
                for number, (x, labels, prepare_time) in enumerate(prepared, 1):
                    wait_seconds += time.perf_counter() - previous
                    prepare_seconds += prepare_time
                    tick = time.perf_counter()
                    if cuda_profile:
                        cuda_profile.start(number)
                    # Stream ordering runs the copy before the compute, so no device-wide sync is needed here.
                    x = x.to(device, non_blocking=device == 'cuda')
                    labels = labels.to(device, non_blocking=device == 'cuda')
                    if cuda_profile:
                        cuda_profile.transfer_complete()
                    transfer_seconds += time.perf_counter() - tick
                    tick = time.perf_counter()
                    if cuda_profile:
                        cuda_profile.mark(2)
                        stage_started = time.perf_counter()
                    optimiser.zero_grad()
                    with torch.autocast(device_type='cuda', dtype=torch.float16) if mixed_precision else contextlib.nullcontext():
                        loss = loss_fn(net(x).squeeze(1), labels)
                    if cuda_profile:
                        forward_seconds += time.perf_counter() - stage_started
                        cuda_profile.mark(3)
                        stage_started = time.perf_counter()
                    if scaler:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    if cuda_profile:
                        backward_seconds += time.perf_counter() - stage_started
                        cuda_profile.mark(4)
                        stage_started = time.perf_counter()
                    if scaler:
                        scaler.step(optimiser)
                        scaler.update()
                    else:
                        optimiser.step()
                    if cuda_profile:
                        optimizer_seconds += time.perf_counter() - stage_started
                        cuda_profile.mark(5)
                    compute_seconds += time.perf_counter() - tick
                    if cuda_profile:
                        cuda_profile.finish()
                    tick = time.perf_counter()
                    if batch_losses is not None:
                        batch_losses.append(loss.detach())
                    else:
                        total += float(loss) * len(labels)
                    loss_seconds += time.perf_counter() - tick
                    tick = time.perf_counter()
                    def current_loss():
                        nonlocal progress_loss_seconds, progress_loss_reads
                        started = time.perf_counter()
                        try:
                            if batch_losses is not None:
                                return float(torch.stack(batch_losses).to(dtype=torch.float64).mean())
                            return total / min(number * T1_BATCH_SIZE, len(order))
                        finally:
                            progress_loss_seconds += time.perf_counter() - started
                            progress_loss_reads += 1
                    batch_progress(number, current_loss)
                    progress_seconds += time.perf_counter() - tick
                    previous = time.perf_counter()
            if batch_losses is not None:
                tick = time.perf_counter()
                losses = torch.stack(batch_losses).to(dtype=torch.float64)
                total = float(losses[:-1].sum() * T1_BATCH_SIZE
                              + losses[-1] * (len(order) - (batches_total - 1) * T1_BATCH_SIZE))
                readback_seconds = time.perf_counter() - tick
                loss_seconds += readback_seconds
            if timing:
                wall_seconds = time.perf_counter() - epoch_started
                fields = {'epoch': epoch + 1, 'device': device,
                          'wall_seconds': round(wall_seconds, 3),
                          'patch_cpu_seconds': round(prepare_seconds, 3),
                          'transfer_seconds': round(transfer_seconds, 3),
                          'cuda_compute_host_seconds' if device == 'cuda' else 'cpu_compute_seconds': round(compute_seconds, 3),
                          'loss_reporting_seconds': round(loss_seconds, 3),
                          'progress_callback_seconds': round(progress_seconds, 3),
                          'progress_loss_readback_seconds': round(progress_loss_seconds, 3),
                          'progress_status_callback_seconds': round(progress_status_seconds, 3),
                          'progress_loss_readbacks': progress_loss_reads,
                          'mixed_precision': mixed_precision,
                          'timings_overlap': device == 'cuda'}
                if device == 'cuda':
                    fields['batch_wait_seconds'] = round(wait_seconds, 3)
                    fields.update(cuda_host_forward_seconds=round(forward_seconds, 3),
                                  cuda_host_backward_seconds=round(backward_seconds, 3),
                                  cuda_host_optimizer_seconds=round(optimizer_seconds, 3),
                                  cuda_loss_readback_seconds=round(readback_seconds, 3))
                    fields['other_serial_seconds'] = round(
                        wall_seconds - wait_seconds - transfer_seconds - compute_seconds
                        - loss_seconds - progress_seconds, 3)
                    fields.update(cuda_profile.fields())
                timing(fields)
            if report:
                report(stage='epoch_complete', epoch=epoch + 1, batch=batches_total, batches=batches_total,
                       latest_loss=total / len(order))
        net.eval()
        if models is not None:
            models.append({k: v.detach().cpu() for k, v in net.state_dict().items()})
        if report:
            report(stage='scoring_heldout')
        scores = []
        with torch.no_grad():
            for start in range(0, len(test), 2048):
                x = torch.from_numpy(gather(frame, views, test[start:start + 2048])).to(device)
                scores.append(torch.sigmoid(net(x).squeeze(1)).cpu().numpy())
        return np.concatenate(scores)
    return fit_predict


def require_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('T1 training requires a CUDA GPU')


def train_oof(s3, bucket, cohort_id, arm='b1', cancelled=None, report=None, train_cap=None, epochs=None,
              mixed_precision=False):
    if mixed_precision and arm != 't1':
        raise ValueError('Mixed precision is only supported for T1')
    if arm == 't1':
        require_gpu()
    report = report or (lambda **fields: None)
    report(stage='loading_cohort', arm=arm, training_phase='oof', progress_percent=1)
    cohort, frame = load_frame(s3, bucket, cohort_id)
    frame.attrs['cohort_id']=cohort_id
    report(candidates=len(frame), source_groups=int(frame.source_group.nunique()), pages=int(frame.page.nunique()))
    if not cohort.get('enough_groups_for_grouped_oof'):
        raise ValueError(f"Grouped OOF needs at least {cohorts.OOF_GROUPS} source groups; cohort has "
                         f"{cohort['source_groups']}")
    rid=run_id(cohort_id,arm,train_cap,epochs,mixed_precision)
    base=RUNS+rid+'/'
    attempt_id=uuid.uuid4().hex
    phase={'training_phase':'oof','fold':None}
    def timing(fields):
        from app import training_timing
        event=training_timing.write(s3,bucket,base+'timings/',
                                    {'run_id':rid,'attempt_id':attempt_id,'arm':arm,**phase,**fields})
        report(training_timing_last_epoch=event)
    def fold_report(**fields):
        if fields.get('stage')=='training_fold':
            phase['fold']=fields['fold']
        report(**fields)
    if saved(s3,bucket,rid) is not None:
        raise ValueError('This training run is already complete')
    models,calibrators=[],[]
    fold_ids=fold_assignment(frame.source_group,min(MAX_FOLDS,frame.source_group.nunique()))
    resume_raw={}
    for fold in sorted(set(fold_ids)):
        scores=_read_fold(s3,bucket,rid,fold,frame,fold_ids)
        if scores is not None:resume_raw[fold]=scores
    started={'schema':'premove-training-run-v1','run_id':rid,'cohort_id':cohort_id,'arm':arm,
             'model':MODEL_IDS[arm],'spec_lock_id':spec.spec_lock_id(),
             'train_cap':train_cap or T1_TRAIN_CAP if arm=='t1' else None,
             'epochs':epochs or T1_EPOCHS if arm=='t1' else None,'state':'RUNNING'}
    if mixed_precision:
        started['mixed_precision'] = True
    try:
        old=json.loads(cohorts.get(s3,bucket,base+'run_started.json'))
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') not in ('NoSuchKey','404','NotFound'):
            raise
        old=None
    if old is not None and old!=started:
        raise ValueError('Saved run configuration differs from this training request')
    if old is None:
        s3.put_object(Bucket=bucket,Key=base+'run_started.json',
                      Body=json.dumps(started,sort_keys=True).encode())
    fit_predict = b1_fit_predict(frame, models)
    lane = contextlib.nullcontext()
    if arm == 't1':
        report(stage='loading_pages', progress_percent=3)
        pages = load_pages(s3, bucket, cohort)
        report(stage='building_patches', progress_percent=5)
        fit_predict = t1_fit_predict(frame, pages, epochs=epochs, train_cap=train_cap, report=report,
                                     models=models,timing=timing,mixed_precision=mixed_precision)
        from app.pprint_training.pprint_gpu_lane import gpu_lane
        report(stage='waiting_for_gpu')
        lane = gpu_lane(cancelled)
    def save_fold(fold,indexes,values):
        model=models[-1]
        _save_fold(s3,bucket,rid,fold,frame,indexes,values,model,arm)
        report(stage='verified_fold_saved',fold=fold+1,folds_total=len(set(fold_ids)),
               progress_percent=int(90*(fold+1)/len(set(fold_ids))))
    lane_started=time.perf_counter()
    with lane:
        try:
            if arm=='t1':
                timing({'gpu_guard_wait_seconds':round(time.perf_counter()-lane_started,3),
                        'timings_overlap':False})
            folds,raw,calibrated=grouped_oof(
                frame,fit_predict=fit_predict,cancelled=cancelled,report=fold_report,
                calibrators=calibrators,resume_raw=resume_raw,fold_complete=save_fold,models=models,
                fit_timing=(lambda fold,seconds:timing({'fold':fold+1,'cpu_fit_and_score_seconds':round(seconds,3),
                                                        'timings_overlap':False})) if arm=='b1' else None)
        finally:
            if arm=='t1':
                import torch
                torch.cuda.synchronize()
    report(stage='training_whole_model', training_phase='whole_model', fold=None, epoch=0,
           batch=0, batches=0, latest_loss=None, progress_percent=91)
    phase.update(training_phase='whole_model',fold=None)
    full_models=[]
    if arm=='b1':
        x=frame[spec.PREDICTOR_ALLOWLIST].to_numpy(dtype=float)
        y=(frame.label.to_numpy()==0).astype(int)
        started=time.perf_counter()
        full_models.append(new_model().fit(x,y))
        timing({'cpu_fit_seconds':round(time.perf_counter()-started,3),'timings_overlap':False})
    else:
        full_predict=t1_fit_predict(frame,pages,epochs=epochs,train_cap=train_cap,
                                   report=report,models=full_models,timing=timing,mixed_precision=mixed_precision)
        from app.pprint_training.pprint_gpu_lane import gpu_lane
        lane_started=time.perf_counter()
        with gpu_lane(cancelled=cancelled):
            try:
                timing({'gpu_guard_wait_seconds':round(time.perf_counter()-lane_started,3),
                        'timings_overlap':False})
                full_predict(np.arange(len(frame)),np.arange(len(frame)))
            finally:
                import torch
                torch.cuda.synchronize()
    if len(full_models)!=1:raise RuntimeError('Whole-model training did not produce exactly one model')
    whole_calibrator=IsotonicRegression(out_of_bounds='clip').fit(
        raw,(frame.label.to_numpy()==0).astype(int))
    report(stage='evaluating', progress_percent=95)
    evaluation = evaluate(frame, calibrated, arm)
    result = {'schema': 'premove-training-run-v1', 'run_id': rid, 'cohort_id': cohort_id,
              'arm': arm, 'model': MODEL_IDS[arm],
              'patch': PATCH if arm == 't1' else None,
              'train_cap_per_fold': (train_cap or T1_TRAIN_CAP) if arm == 't1' else None,
              'epochs': (epochs or T1_EPOCHS) if arm == 't1' else None, 'label_diagnostics': label_diagnostics(frame), 'spec_lock_id': spec.spec_lock_id(), 'role': 'DEVELOPMENT_ONLY',
              'folds': int(folds.max()) + 1, 'candidates': len(frame),
              'target': 'REMOVE vs not REMOVE', 'decision_unit': 'page-global 8-connected run, minimum size 2',
              'oof_status':'COMPLETED','whole_model_status':'TRAINED',
              'evaluation': evaluation, 'gates': score_gates(evaluation), 'promotion': 'NOT_AUTHORISED'}
    if mixed_precision:
        result['mixed_precision'] = True
    report(stage='publishing', progress_percent=96)
    publish(s3,bucket,result,frame,folds,raw,calibrated,models,calibrators,arm,
            full_models[0],whole_calibrator)
    return result


def publish(s3, bucket, result, frame, folds, raw, calibrated, models, calibrators, arm,
            whole_model=None,whole_calibrator=None):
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
        if model is None:
            evidence=json.loads(cohorts.get(s3,bucket,base+_fold_object_name(k)+'_COMMIT.json'))
            model_bytes=cohorts.get(s3,bucket,base+_fold_object_name(k)+'/model.bin',
                                    evidence['files']['model.bin'])
            files[f'models/fold_{k}'+('.pt' if arm=='t1' else '.joblib')]={
                'sha256':hashlib.sha256(model_bytes).hexdigest(),'bytes':len(model_bytes)}
            s3.put_object(Bucket=bucket,Key=base+f'models/fold_{k}'+('.pt' if arm=='t1' else '.joblib'),Body=model_bytes)
            continue
        if arm == 't1':
            import torch
            dump(f'models/fold_{k}.pt', lambda b, m=model: torch.save(m, b))
        else:
            dump(f'models/fold_{k}.joblib', lambda b, m=model: joblib.dump(m, b))
    if whole_model is not None:
        if arm=='t1':
            import torch
            dump('models/whole.pt',lambda b:torch.save(whole_model,b))
        else:
            dump('models/whole.joblib',lambda b:joblib.dump(whole_model,b))
    if whole_calibrator is not None:
        dump('calibrators/whole.joblib',lambda b:joblib.dump(whole_calibrator,b))
    manifest = {'schema': 'premove-run-artifacts-v1', 'run_id': result['run_id'], 'cohort_id': result['cohort_id'],
                'spec_lock_id': result['spec_lock_id'], 'arm': arm, 'model': result['model'],
                'datasets': sorted(frame.dataset_id.unique().tolist()), 'role': 'DEVELOPMENT_ONLY',
                'fold_models': 'trained on the other folds; fold k scores fold k only',
                'whole_model': 'trained on all development candidates; calibration uses OOF scores',
                'files': files}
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


class _StatusUploader(StatusUploader):
    def __init__(self, s3, bucket, rid):
        def write(state):
            s3.put_object(Bucket=bucket, Key=RUNS+rid+'/status.json',
                          Body=json.dumps(state, sort_keys=True, default=str).encode())

        def on_error(exc):
            with _lock:
                if exc is None:
                    _jobs[rid].pop('status_upload_error', None)
                else:
                    _jobs[rid]['status_upload_error'] = f'{type(exc).__name__}: {exc}'

        super().__init__(write, on_error, f'Failed to upload p_remove training status for {rid}')


def start(s3, bucket, cohort_id, arm='b1', train_cap=None, epochs=None, mixed_precision=False):
    if arm not in MODEL_IDS:
        raise ValueError('Unknown arm')
    if mixed_precision and arm != 't1':
        raise ValueError('Mixed precision is only supported for T1')
    if arm == 't1':
        require_gpu()
    rid = run_id(cohort_id, arm, train_cap, epochs, mixed_precision)
    completed=saved(s3,bucket,rid)
    if completed is not None:
        return {'run_id':rid,'state':'completed','result':completed}
    with _lock:
        if any(j['state'] == 'running' for j in _jobs.values()):
            raise ValueError('A p_remove training job is already running')
        _jobs[rid] = {'run_id': rid, 'state': 'running','stage':'queued','started': time.time()}
        if arm == 't1':
            _jobs[rid]['mixed_precision'] = mixed_precision
        stop = _stops[rid] = threading.Event()

    uploader = _StatusUploader(s3, bucket, rid)

    def report(**fields):
        with _lock:
            _jobs[rid].update(fields)
            state=dict(_jobs[rid])
        uploader.submit(state)

    def work():
        try:
            result=train_oof(s3,bucket,cohort_id,arm,stop.is_set,report,train_cap,epochs,mixed_precision)
            state={'state':'completed','stage':'completed','whole_model_status':'TRAINED',
                   'run_id':rid,'result_status':result.get('gates',{}).get('overall')}
        except Exception as exc:
            state={'state':'cancelled' if stop.is_set() else 'failed',
                   'stage':'cancelled' if stop.is_set() else 'failed',
                   'error':f'{type(exc).__name__}: {exc}','run_id':rid}
        with _lock:
            saved_state={**_jobs[rid], **state, 'finished': time.time()}
        uploader.close(saved_state)
        with _lock:
            _jobs[rid].update(state, finished=saved_state['finished'])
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
    """Completed, recoverable and active training runs."""
    ids, token = set(), None
    while True:
        kw = {'Bucket': bucket, 'Prefix': RUNS, 'MaxKeys': 1000}
        if token:
            kw['ContinuationToken'] = token
        page = s3.list_objects_v2(**kw)
        for obj in page.get('Contents', []):
            for suffix in ('/result.json','/run_started.json'):
                if obj['Key'].endswith(suffix):
                    ids.add(obj['Key'][len(RUNS):-len(suffix)])
        token = page.get('NextContinuationToken')
        if not page.get('IsTruncated'):
            break
    runs = []
    with _lock:
        local_active={rid for rid,job in _jobs.items() if job['state']=='running'}
    for rid in sorted(ids):
        r = saved(s3, bucket, rid)
        if r:
            runs.append({'run_id': rid, 'cohort_id': r['cohort_id'], 'arm': r.get('arm', 'b1'),
                         'gates': r.get('gates', {}).get('overall'), 'state': 'completed'})
        else:
            try:
                started=json.loads(cohorts.get(s3,bucket,RUNS+rid+'/run_started.json'))
                status_record=json.loads(cohorts.get(s3,bucket,RUNS+rid+'/status.json'))
            except Exception:
                started,status_record={},{}
            run_state=status_record.get('state','interrupted')
            if run_state=='running' and rid not in local_active:run_state='interrupted'
            runs.append({'run_id':rid,'cohort_id':started.get('cohort_id'),
                         'arm':started.get('arm'),'state':run_state,
                         'stage':status_record.get('stage'),'can_resume':True})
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
        response = {'run_id': rid, 'state': 'completed', 'result': result}
        if job.get('status_upload_error'):
            response['status_upload_error'] = job['status_upload_error']
        return response
    if job:return job
    try:
        stored=json.loads(cohorts.get(s3,bucket,RUNS+rid+'/status.json'))
        if stored.get('state')=='running':
            stored={**stored,'state':'interrupted','stage':'recoverable','can_resume':True}
        return stored
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') not in ('NoSuchKey','404','NotFound'):
            raise
    try:
        started=json.loads(cohorts.get(s3,bucket,RUNS+rid+'/run_started.json'))
        return {'run_id':rid,'cohort_id':started.get('cohort_id'),'state':'interrupted',
                'stage':'recoverable','can_resume':True}
    except Exception as exc:
        if getattr(exc,'response',{}).get('Error',{}).get('Code') not in ('NoSuchKey','404','NotFound'):
            raise
    return {'run_id':rid,'state':'not_found'}


def recovery_metadata(s3,bucket,rid):
    if not re.fullmatch(r'[a-f0-9]{64}',rid):raise ValueError('Invalid run ID')
    if saved(s3,bucket,rid) is not None:raise ValueError('Completed runs cannot be resumed or deleted')
    return json.loads(cohorts.get(s3,bucket,RUNS+rid+'/run_started.json'))


def resume(s3,bucket,rid):
    metadata=recovery_metadata(s3,bucket,rid)
    return start(s3,bucket,metadata['cohort_id'],metadata['arm'],
                 metadata.get('train_cap'),metadata.get('epochs'),metadata.get('mixed_precision', False))


def delete_partial_run(s3,bucket,rid,confirmation):
    if not re.fullmatch(r'[a-f0-9]{64}',rid) or confirmation!=rid:
        raise ValueError('Full run ID confirmation required')
    base=RUNS+rid+'/'
    with _lock:
        if _jobs.get(rid,{}).get('state')=='running':
            raise ValueError('A training job may still own this run')
        keys=[];token=None
        while True:
            request={'Bucket':bucket,'Prefix':base,'MaxKeys':1000}
            if token:request['ContinuationToken']=token
            page=s3.list_objects_v2(**request)
            keys.extend(obj['Key'] for obj in page.get('Contents',[]))
            if not page.get('IsTruncated'):break
            token=page.get('NextContinuationToken')
            if not token:raise RuntimeError('Incomplete run listing')
        if not keys:raise ValueError('Run no longer exists')
        if len(keys)>1000:raise ValueError('Too many run objects; manual evidence review required')
        if base+'result.json' in keys:raise ValueError('Completed runs cannot be deleted')
        try:
            remote_status=json.loads(cohorts.get(s3,bucket,base+'status.json'))
        except Exception as exc:
            if getattr(exc,'response',{}).get('Error',{}).get('Code') not in ('NoSuchKey','404','NotFound'):
                raise
            remote_status={}
        if remote_status.get('state') in ('queued','running','cancelling'):
            raise ValueError('A training job may still own this run')
        metadata=recovery_metadata(s3,bucket,rid)
        if metadata.get('run_id')!=rid:raise ValueError('Run identity mismatch')
        allowed=all(
            key==base+'run_started.json' or key==base+'status.json'
            or re.fullmatch(
                re.escape(base)+r'(?:fold_evidence/fold_\d+(?:_COMMIT\.json|/(?:predictions\.parquet|model\.bin))|'
                r'models/(?:fold_\d+\.(?:pt|joblib)|whole\.(?:pt|joblib))|'
                r'calibrators/(?:fold_\d+\.joblib|whole\.joblib|fold_\d+_diagnostics\.json)|'
                r'timings/[a-f0-9]{32}\.json|oof_predictions\.parquet|run_manifest\.json)',key) is not None
            for key in keys)
        if not allowed:raise ValueError('Unknown run evidence present; deletion prohibited')
        audit=RUNS+'deletion_audit/'+rid+'/'+uuid.uuid4().hex+'.json'
        s3.put_object(Bucket=bucket,Key=audit,Body=json.dumps({
            'run_id':rid,'keys':keys,'deleted_utc':time.time(),
            'schema':'premove-partial-run-deletion-v1'},sort_keys=True).encode(),
            IfNoneMatch='*')
        confirm=[];token=None
        while True:
            request={'Bucket':bucket,'Prefix':base,'MaxKeys':1000}
            if token:request['ContinuationToken']=token
            page=s3.list_objects_v2(**request)
            confirm.extend(obj['Key'] for obj in page.get('Contents',[]))
            if not page.get('IsTruncated'):break
            token=page.get('NextContinuationToken')
            if not token:raise RuntimeError('Incomplete run recheck')
        if set(confirm)!=set(keys):raise ValueError('Run changed during deletion; stopped')
        response=s3.delete_objects(Bucket=bucket,Delete={'Objects':[{'Key':key} for key in keys]})
        if response.get('Errors'):raise RuntimeError('S3 deletion errors: '+str(response['Errors']))
        return {'deleted':True,'run_id':rid,'objects':len(keys)}
