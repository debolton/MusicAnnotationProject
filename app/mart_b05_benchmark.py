"""Read-only CPU MART B0-B5 diagnostic; run as python -m app.mart_b05_benchmark."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import MethodType
import cv2
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_asset(record, base, kind='gray'):
    assert isinstance(record, dict) and record.get('sha256'), 'Path and sha256 required'
    path = (base / record['path']).resolve()
    assert path.is_file(), f'Missing {path}'
    assert sha(path).lower() == record['sha256'].lower(), f'SHA mismatch: {path}'
    if kind == 'array':
        assert path.suffix == '.npy', 'Confidence must be NPY'
        data = np.load(path, allow_pickle=False)
        assert data.ndim == 2 and np.isfinite(data).all() and (data >= 0).all() and (data <= 1).all()
        return np.asarray(data, dtype=np.float32)
    data = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    assert data is not None and data.dtype == np.uint8, f'Not grayscale PNG: {path}'
    return data


def field(obj, name):
    return obj[name] if isinstance(obj, dict) else getattr(obj, name)


def metrics(observed, clean, result, seed, cutoff=160):
    # Thresholded paired-scan proxies, NOT adjudicated symbol-level ground truth.
    ink = (clean < cutoff) & (observed < cutoff)
    annotation = (clean >= 220) & (observed < cutoff) & (seed > 0)
    lost = ink & (result >= 220)
    remaining = annotation & (result < cutoff)
    return dict(print_proxy_pixels=int(ink.sum()), print_proxy_lost=int(lost.sum()),
                print_proxy_loss_rate=float(lost.sum()/ink.sum()) if ink.any() else None,
                annotation_proxy_pixels=int(annotation.sum()), annotation_proxy_remaining=int(remaining.sum()),
                annotation_proxy_removal_rate=float(1-remaining.sum()/annotation.sum()) if annotation.any() else None,
                outside_mask_changed=int(((seed == 0) & (result != observed)).sum()),
                changed_from_observed=int((result != observed).sum()))


def patch_operator(v89, mode, observed, clean, seed):
    if mode in ('B1', 'B5'):
        original = v89._score_p_print
        def score(self, obs, mask, routes, ys, xs):
            if mode == 'B1':
                zero = np.zeros(len(ys), np.float64)
                return zero, zero
            # Truth-informed diagnostic protection proxy: clean dark, observed dark.
            protect = ((clean[ys, xs] < 160) & (observed[ys, xs] < 160)).astype(np.float64)
            return protect.copy(), protect
        v89._score_p_print = MethodType(score, v89)
    if mode in ('B2', 'B4'):
        def safe(self, features):
            if mode == 'B2':
                return np.zeros(len(features), dtype=bool)
            y = features['y'].to_numpy(dtype=int)
            x = features['x'].to_numpy(dtype=int)
            # Oracle PROXY, restricted to definite observed ink absent from clean.
            return ((seed[y, x] > 0) & (observed[y, x] < 160) & (clean[y, x] >= 220))
        v89._safe_remove = MethodType(safe, v89)


def run_page(page, base, output):
    from app.a1_operator import A1Operator
    from app.a5_n88_operator import A5N88Config, A5N88Runner
    obs = load_asset(page['observed'], base)
    clean = load_asset(page['clean'], base)
    seed = load_asset(page['seed'], base)
    confidence = load_asset(page['p_annotation'], base, 'array')
    operational = None
    if not all(a.shape == obs.shape for a in (clean, seed, confidence)):
        raise ValueError('Evidence image/array shape mismatch')
    assert set(np.unique(seed)).issubset({0, 255}), 'Seed must be binary 0/255'
    runner = A5N88Runner(A5N88Config(device='cpu'))
    rows = []
    baseline = None
    for mode in ('B0', 'B0_REPLAY', 'B1', 'B2', 'B3', 'B4', 'B5'):
        a1 = A1Operator(device='cpu')
        patch_operator(a1.v89, 'B0' if mode == 'B0_REPLAY' else mode, obs, clean, seed)
        result = a1.run_page(obs, seed, page=page['page'])
        a1_img = field(result, 'a1')
        if mode == 'B3':
            final = a1_img
        else:
            mask = field(result, 'authoritative_mask').astype(bool)
            ambiguous = field(result, 'ambiguous').astype(bool)
            n88 = runner.run(observed=obs, a1_output=a1_img,
                authoritative_mask=mask, ambiguous_mask=ambiguous,
                paper_estimate=field(result, 'paper'),
                horizontal_support=field(result, 'horizontal'),
                vertical_support=field(result, 'vertical'),
                compact_support=field(result, 'compact'),
                p_annotation=confidence,
                p_print_value=np.zeros(obs.shape, np.float32),
                p_print_available=np.zeros(obs.shape, np.float32),
                eligible_mask=mask & ambiguous)
            final = field(n88, 'output')
        final = np.asarray(final, dtype=np.uint8)
        assert final.shape == obs.shape
        if mode == 'B0':
            operational = final.copy()
            continue
        if mode == 'B0_REPLAY':
            baseline = bool(np.array_equal(final, operational))
            if not baseline:
                raise RuntimeError('Fresh B0 deterministic replay mismatch')
            mode = 'B0'
        target = output / f"{page['artifact_id']}_{mode}.png"
        assert cv2.imwrite(str(target), final)
        rows.append(dict(source=page['source'], page=page['page'], mode=mode,
            b0_exact=bool(baseline), image_sha256=sha(target),
            **metrics(obs, clean, final, seed)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text())
    assert manifest.get('schema') == 'mart-b05-local-evidence-v1'
    assert manifest.get('verified_paired_scan_truth') is True, 'Explicit verified truth approval required'
    assert manifest.get('pages'), 'No pages supplied'
    assert all('artifact_id' in p for p in manifest['pages'])
    output = Path(args.output).resolve()
    assert not output.exists(), 'Output directory must be new; no overwrite'
    output.mkdir(parents=True)
    rows, failures = [], []
    for page in manifest['pages']:
        try:
            rows.extend(run_page(page, manifest_path.parent, output))
        except Exception as exc:
            failures.append(dict(source=page.get('source'), page=page.get('page'), error=repr(exc)))
    if rows:
        with (output / 'results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    valid = bool(rows) and not failures and all(r['b0_exact'] for r in rows)
    report = dict(schema='mart-b05-results-v1', status='B0_REPLAY_VALIDATED' if valid else 'NOT_VALIDATED',
                  attribution_allowed=valid, rows=len(rows), failures=failures,
                  warning='Fresh B0 deterministic replay only, NOT historical operational equivalence. Proxy pixel metrics; B4/B5 use truth at inference and are not deployable models.')
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not valid:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
