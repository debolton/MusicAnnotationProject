"""Read-only CPU MART B0-B5 diagnostic; run as python -m app.mart_b05_benchmark."""
import argparse
import csv
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from types import MethodType
import tempfile
import shutil
import joblib
import cv2
import numpy as np


from app.common import sha256_file as sha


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


def difference_metrics(incumbent, challenger):
    """Signed grayscale pixel differences relative to the C0 incumbent output."""
    delta = challenger.astype(np.int16) - incumbent.astype(np.int16)
    return {
        'changed_vs_c0_pixels': int(np.count_nonzero(delta)),
        'brighter_vs_c0_pixels': int(np.count_nonzero(delta > 0)),
        'darker_vs_c0_pixels': int(np.count_nonzero(delta < 0)),
        'net_intensity_delta_vs_c0': int(delta.sum()),
    }


def write_difference_map(incumbent, challenger, path):
    """Write a visual delta: green is brighter, magenta is darker than C0."""
    delta = challenger.astype(np.int16) - incumbent.astype(np.int16)
    strength = np.minimum(255, 64 + 4 * np.abs(delta)).astype(np.uint8)
    image = np.zeros((*delta.shape, 4), dtype=np.uint8)
    brighter = delta > 0
    darker = delta < 0
    image[brighter, :3] = np.column_stack((
        np.zeros(np.count_nonzero(brighter), dtype=np.uint8),
        strength[brighter],
        np.zeros(np.count_nonzero(brighter), dtype=np.uint8),
    ))
    image[darker, :3] = np.column_stack((
        strength[darker],
        np.zeros(np.count_nonzero(darker), dtype=np.uint8),
        strength[darker],
    ))
    image[brighter | darker, 3] = 255
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not save challenger difference map: {path}')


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


def run_page(page, base, output, advanced=True):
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
    baseline_provenance = None
    modes = ('B0', 'B0_REPLAY', 'B1', 'B2', 'B3', 'B4', 'B5') if advanced else ('B0', 'B0_REPLAY')
    for mode in modes:
        a1 = A1Operator(device='cpu')
        patch_operator(a1.v89, 'B0' if mode == 'B0_REPLAY' else mode, obs, clean, seed)
        captured = {}
        original_run_page = a1.v89.run_page

        def capture_run_page(observed_page, seed_page, page_name='page'):
            result = original_run_page(observed_page, seed_page, page=page_name)
            captured['result'] = result
            return result

        a1.v89.run_page = capture_run_page
        result = a1.run_page(obs, seed, page=page['page'])
        a1_img = field(result, 'a1')
        v89_result = captured['result']
        if mode == 'B3':
            final = a1_img
            n88 = None
        else:
            mask = field(v89_result, 'authoritative_mask').astype(bool)
            ambiguous = field(v89_result, 'baseline_routes')['ambiguous'].astype(bool)
            n88 = runner.run(observed=obs, a1_output=a1_img,
                authoritative_mask=mask, ambiguous_mask=ambiguous,
                paper_estimate=field(v89_result, 'baseline_routes')['paper'],
                horizontal_support=field(v89_result, 'baseline_routes')['horizontal'],
                vertical_support=field(v89_result, 'baseline_routes')['vertical'],
                compact_support=field(v89_result, 'baseline_routes')['compact'],
                p_annotation=confidence,
                p_print_value=np.zeros(obs.shape, np.float32),
                p_print_available=np.zeros(obs.shape, np.float32),
                eligible_mask=mask & ambiguous)
            final = field(n88, 'output')
        final = np.asarray(final, dtype=np.uint8)
        assert final.shape == obs.shape
        if mode == 'B0':
            operational = final.copy()
            baseline_provenance = {
                'v89_bundle_id': v89_result.audit['operator_bundle_id'],
                'v89_operator_sha256': a1.v89_operator_sha256,
                'p_remove_threshold': float(a1.v89.r_policy['remove_probability_threshold']),
                'p_remove_minimum_run': int(a1.v89.r_policy['minimum_remove_run']),
                'n88_fold_files': '|'.join(field(n88, 'fold_files')),
            }
            continue
        if mode == 'B0_REPLAY':
            baseline = bool(np.array_equal(final, operational))
            if not baseline:
                raise RuntimeError('Fresh B0 deterministic replay mismatch')
            mode = 'B0'
        target = output / f"{page['artifact_id']}_{mode}.png"
        assert cv2.imwrite(str(target), final)
        rows.append(dict(artifact_id=page['artifact_id'], source=page['source'], page=page['page'], mode=mode,
            b0_exact=bool(baseline), image_sha256=sha(target),
            incumbent_v89_bundle_id=(v89_result.audit['operator_bundle_id']),
            v89_operator_source_sha256=a1.v89_operator_sha256,
            n88_fold_files=('|'.join(field(n88, 'fold_files')) if n88 is not None else ''),
            **metrics(obs, clean, final, seed)))
    return rows, baseline_provenance


def _t1_model():
    import torch
    from torch import nn

    def block(in_channels, out_channels):
        return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1),
                             nn.BatchNorm2d(out_channels), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(block(3, 16), block(16, 32), block(32, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))


class _T1Predictor:
    def __init__(self, model, observed):
        import torch
        self.model = model
        self.observed = observed
        self.device = next(model.parameters()).device
        self.torch = torch

    def predict_proba(self, features):
        ys = features.y.to_numpy(int)
        xs = features.x.to_numpy(int)
        pp = np.nan_to_num(features.p_print.to_numpy(float), nan=0.0)
        stack = np.zeros((3,) + self.observed.shape, np.uint8)
        stack[0] = self.observed
        stack[1, ys, xs] = 255
        stack[2, ys, xs] = np.clip(pp * 255, 0, 255).astype(np.uint8)
        stack = np.pad(stack, ((0, 0), (16, 16), (16, 16)), constant_values=0)
        stack[0, :16] = stack[0, -16:] = 255
        stack[0, :, :16] = stack[0, :, -16:] = 255
        offsets = np.arange(33)
        scores = np.empty(len(features), np.float64)
        self.model.eval()
        with self.torch.inference_mode():
            for start in range(0, len(features), 512):
                end = min(start + 512, len(features))
                rows = ys[start:end, None, None] + offsets[None, :, None]
                cols = xs[start:end, None, None] + offsets[None, None, :]
                patches = stack[:, rows, cols].transpose(1, 0, 2, 3).astype(np.float32) / 255.0
                logits = self.model(self.torch.from_numpy(patches).to(self.device)).squeeze(1)
                scores[start:end] = self.torch.sigmoid(logits).cpu().numpy()
        return np.column_stack((1.0 - scores, scores))


def load_challengers(descriptor_path, bundle_root):
    import torch
    from app.pprint_training.pprint_trainer import TopologyCNN
    from app.a1_operator import V89_OPERATOR_PATH
    from app.a5_n88_operator import A5N88Config, A5N88Runner

    descriptor = json.loads(Path(descriptor_path).read_text())
    bundle_root = Path(bundle_root)
    bundle_root.mkdir(parents=True, exist_ok=True)
    pprint_model = pprint_cal = premove_model = premove_cal = n88_runner = baseline_n88_runner = None
    if descriptor.get('pprint_run_id'):
        pprint_model = TopologyCNN()
        pprint_model.load_state_dict(torch.load(
            Path(descriptor['pprint_dir']) / 'model.pt', map_location='cpu', weights_only=True), strict=True)
        pprint_model.eval()
        pprint_cal = joblib.load(Path(descriptor['pprint_dir']) / 'calibrator.joblib')
    if descriptor.get('premove_run_id'):
        if descriptor['premove_arm'] == 'b1':
            premove_model = joblib.load(descriptor['premove_model'])
        else:
            premove_model = torch.load(
                descriptor['premove_model'], map_location='cpu', weights_only=False)
            if isinstance(premove_model, dict):
                model = _t1_model()
                model.load_state_dict(premove_model, strict=True)
                premove_model = model
            premove_model.eval()
        premove_cal = joblib.load(descriptor['premove_calibrator'])
    def load_n88(n88_dir, name):
        target = bundle_root / name
        (target / 'models').mkdir(parents=True)
        (target / 'calibrators').mkdir()
        n88_dir = Path(n88_dir)
        shutil.copyfile(n88_dir / 'whole.pt', target / 'models' / 'fold_1.pt')
        shutil.copyfile(n88_dir / 'whole.joblib', target / 'calibrators' / 'fold_1.joblib')
        shutil.copyfile(n88_dir / 'channel_schema.json', target / 'channel_schema.json')
        (target / 'model_inventory.csv').write_text('fold,path\n1,fold_1.pt\n')
        (target / 'calibrator_inventory.csv').write_text('fold,path\n1,fold_1.joblib\n')
        return A5N88Runner(A5N88Config(bundle_dir=target, device='cpu'))
    if descriptor.get('n88_run_id'):
        n88_runner = load_n88(descriptor['n88_dir'], 'n88')
    if descriptor.get('n88_baseline_run_id'):
        baseline_n88_runner = load_n88(descriptor['n88_baseline_dir'], 'n88_baseline')
    source = Path(V89_OPERATOR_PATH).read_text()
    needle = 'provisional = calibrated_print >= 0.995'
    if source.count(needle) != 1:
        raise RuntimeError('Frozen V8.9 p_print threshold source changed; refusing unsafe patch')
    patched_source = source.replace(
        needle,
        "provisional = calibrated_print >= getattr(self, 'p_print_threshold', 0.995)",
    )
    operator_path = bundle_root / 'v8_9_2_challenger_operator.py'
    operator_path.write_text(patched_source)
    descriptor['challenger_operator_sha256'] = hashlib.sha256(
        patched_source.encode()).hexdigest()
    return {
        'descriptor': descriptor,
        'pprint_model': pprint_model,
        'pprint_calibrator': pprint_cal,
        'pprint_threshold': descriptor.get('pprint_threshold'),
        'premove_model': premove_model,
        'premove_calibrator': premove_cal,
        'n88_runner': n88_runner,
        'baseline_n88_runner': baseline_n88_runner,
        'operator_path': operator_path,
    }


def challenger_variants(descriptor, advanced=True):
    selected = (bool(descriptor.get('pprint_run_id')),
                bool(descriptor.get('premove_run_id')),
                bool(descriptor.get('n88_run_id')))
    if not advanced:
        return [('C4_COMBINED', *selected)] if any(selected) else []
    aware = bool(descriptor.get('n88_premove_run_id'))
    variants = [(name, *flags) for name, flags in (
        ('C1_PPRINT', (True, False, False)),
        ('C2_PREMOVE', (False, True, False)),
        ('C3_N88', (False, aware, True)),
    ) if all(not flag or chosen for flag, chosen in zip(flags, selected))]
    if descriptor.get('n88_baseline_run_id'):
        variants.append(('C3_N88_BASELINE', False, False, 'baseline'))
        if descriptor.get('pprint_run_id'):
            variants.append(('C4_NO_PREMOVE', True, False, 'baseline'))
    if sum(selected) > 1:
        variants.append(('C4_COMBINED', *selected))
    return variants


def configure_premove(v89, challengers, observed):
    from app.premove_training.premove_spec import PREDICTOR_ALLOWLIST

    if challengers['descriptor']['premove_arm'] == 't1':
        v89.r_model = _T1Predictor(challengers['premove_model'], observed)
        v89.predictors = ['y', 'x', 'p_print']
    else:
        v89.r_model = challengers['premove_model']
        v89.predictors = PREDICTOR_ALLOWLIST
    v89.r_cal = challengers['premove_calibrator']


def run_challenger_page(page, base, output, incumb_n88, challengers, advanced=True):
    from app.a1_operator import A1Operator

    obs = load_asset(page['observed'], base)
    clean = load_asset(page['clean'], base)
    seed = load_asset(page['seed'], base)
    confidence = load_asset(page['p_annotation'], base, 'array')
    if not all(a.shape == obs.shape for a in (clean, seed, confidence)):
        raise ValueError('Challenger evidence image/array shape mismatch')
    baseline_path = output / f"{page['artifact_id']}_B0.png"
    baseline_image = cv2.imread(str(baseline_path), cv2.IMREAD_GRAYSCALE)
    if baseline_image is None or baseline_image.shape != obs.shape:
        raise RuntimeError('Missing exact B0 output for the incumbent challenger baseline')
    c0_target = output / f"{page['artifact_id']}_C0_INCUMBENTS.png"
    shutil.copyfile(baseline_path, c0_target)
    baseline_info = challengers['baseline_provenance']
    rows = [{
        'artifact_id': page['artifact_id'], 'source': page['source'],
        'page': page['page'], 'mode': 'C0_INCUMBENTS',
        'challenger_operator_sha256': None,
        'incumbent_v89_bundle_id': baseline_info['v89_bundle_id'],
        'v89_operator_source_sha256': baseline_info['v89_operator_sha256'],
        'n88_fold_files': baseline_info['n88_fold_files'],
        'p_print_selection_threshold': 0.995,
        'p_remove_probability_threshold': baseline_info['p_remove_threshold'],
        'p_remove_minimum_run': baseline_info['p_remove_minimum_run'],
        'n88_cleanup_threshold': float(incumb_n88.config.clean_threshold),
        'n88_minimum_clean_run': int(incumb_n88.config.minimum_clean_run),
        'pprint_run_id': None, 'premove_run_id': None, 'n88_run_id': None,
        'image_sha256': sha(c0_target),
        **difference_metrics(baseline_image, baseline_image),
        **metrics(obs, clean, baseline_image, seed),
    }]
    for name, use_pprint, use_premove, use_n88 in challenger_variants(challengers['descriptor'], advanced):
        a1 = A1Operator(device='cpu', v89_operator_path=challengers['operator_path'])
        if use_pprint:
            a1.v89.p_model = challengers['pprint_model']
            a1.v89.p_cal = challengers['pprint_calibrator']
            a1.v89.p_print_threshold = challengers['pprint_threshold']
        if use_premove:
            configure_premove(a1.v89, challengers, obs)
        captured = {}
        original = a1.v89.run_page

        def capture(observed_page, seed_page, page='page'):
            result = original(observed_page, seed_page, page=page)
            captured['result'] = result
            return result

        a1.v89.run_page = capture
        a1_result = a1.run_page(obs, seed, page=page['page'])
        v89 = captured['result']
        runner = (challengers['baseline_n88_runner'] if use_n88 == 'baseline'
                  else challengers['n88_runner'] if use_n88 else incumb_n88)
        remove_args = {}
        if use_n88 is True and challengers['descriptor'].get('n88_premove_run_id'):
            available = np.isfinite(v89.p_remove)
            remove_args = {'p_remove_value': np.where(available, v89.p_remove, 0).astype(np.float32),
                           'p_remove_available': available}
        n88 = runner.run(
            observed=obs,
            a1_output=a1_result.a1,
            authoritative_mask=v89.authoritative_mask,
            ambiguous_mask=v89.baseline_routes['ambiguous'],
            paper_estimate=v89.baseline_routes['paper'],
            horizontal_support=v89.baseline_routes['horizontal'],
            vertical_support=v89.baseline_routes['vertical'],
            compact_support=v89.baseline_routes['compact'],
            p_annotation=confidence,
            p_print_value=(
                np.nan_to_num(v89.p_print, nan=0.0, posinf=0.0, neginf=0.0)
                if use_n88 else np.zeros(obs.shape, np.float32)),
            p_print_available=(
                np.isfinite(v89.p_print).astype(np.float32)
                if use_n88 else np.zeros(obs.shape, np.float32)),
            eligible_mask=v89.authoritative_mask & v89.baseline_routes['ambiguous'],
            reviewed_mask=seed if use_n88 else None,
            **remove_args,
        )
        final = np.asarray(field(n88, 'output'), dtype=np.uint8)
        if final.shape != obs.shape:
            raise ValueError(f'{name}: challenger output dimensions changed')
        target = output / f"{page['artifact_id']}_{name}.png"
        if not cv2.imwrite(str(target), final):
            raise OSError(f'Could not save {name} challenger comparison')
        write_difference_map(
            baseline_image, final, output / f"{page['artifact_id']}_{name}_DELTA.png")
        rows.append({
            'artifact_id': page['artifact_id'], 'source': page['source'],
            'page': page['page'], 'mode': name,
            'challenger_operator_sha256': challengers['descriptor']['challenger_operator_sha256'],
            'incumbent_v89_bundle_id': v89.audit['operator_bundle_id'],
            'v89_operator_source_sha256': a1.v89_operator_sha256,
            'n88_fold_files': '|'.join(field(n88, 'fold_files')),
            'p_print_selection_threshold': (
                challengers['pprint_threshold'] if use_pprint else 0.995),
            'p_remove_probability_threshold': float(a1.v89.r_policy['remove_probability_threshold']),
            'p_remove_minimum_run': int(a1.v89.r_policy['minimum_remove_run']),
            'n88_cleanup_threshold': float(
                runner.config.clean_threshold),
            'n88_minimum_clean_run': int(
                runner.config.minimum_clean_run),
            'pprint_run_id': challengers['descriptor']['pprint_run_id'] if use_pprint else None,
            'premove_run_id': challengers['descriptor']['premove_run_id'] if use_premove else None,
            'n88_run_id': (challengers['descriptor']['n88_baseline_run_id'] if use_n88 == 'baseline'
                           else challengers['descriptor']['n88_run_id'] if use_n88 else None),
            'image_sha256': sha(target),
            **difference_metrics(baseline_image, final),
            **metrics(obs, clean, final, seed),
        })
    return rows, bool(np.array_equal(baseline_image, cv2.imread(str(c0_target), cv2.IMREAD_GRAYSCALE)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--challengers')
    p.add_argument('--quick', action='store_true', help='Run only the incumbent and combined challenger')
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
    challenger_rows, challenger_failures = [], []
    challenger_baseline_matches = []
    with (tempfile.TemporaryDirectory(prefix='mart-b05-challengers-')
          if args.challengers else nullcontext(None)) as temp_root:
        challenger_descriptors = (
            load_challengers(args.challengers, Path(temp_root) / 'n88_bundle')
            if args.challengers else None
        )
        incumbent_runner = None
        if challenger_descriptors:
            from app.a5_n88_operator import A5N88Config, A5N88Runner
            incumbent_runner = A5N88Runner(A5N88Config(device='cpu'))
        for page in manifest['pages']:
            try:
                page_rows, baseline_provenance = run_page(
                    page, manifest_path.parent, output, advanced=not args.quick)
                rows.extend(page_rows)
            except Exception as exc:
                failures.append(dict(source=page.get('source'), page=page.get('page'), error=repr(exc)))
                continue
            if challenger_descriptors:
                try:
                    challenger_descriptors['baseline_provenance'] = baseline_provenance
                    result_rows, baseline_matches = run_challenger_page(
                        page, manifest_path.parent, output, incumbent_runner,
                        challenger_descriptors, advanced=not args.quick)
                    challenger_rows.extend(result_rows)
                    challenger_baseline_matches.append(baseline_matches)
                except Exception as exc:
                    challenger_failures.append(dict(source=page.get('source'), page=page.get('page'), error=repr(exc)))
    if rows:
        with (output / 'results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    valid = bool(rows) and not failures and all(r['b0_exact'] for r in rows)
    if challenger_rows:
        with (output / 'challenger_results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=challenger_rows[0].keys())
            writer.writeheader()
            writer.writerows(challenger_rows)
    challenger_complete = (bool(challenger_descriptors) and not challenger_failures
                           and len(challenger_rows) == len(manifest['pages']) * (
                               1 + len(challenger_variants(challenger_descriptors['descriptor'], not args.quick)))
                           and all(challenger_baseline_matches))
    challenger_provenance = None
    if challenger_descriptors:
        selected = challenger_descriptors['descriptor']
        challenger_provenance = {
            key: selected[key] for key in (
                'pprint_run_id', 'premove_run_id', 'premove_arm', 'n88_run_id',
                'n88_baseline_run_id', 'n88_premove_run_id',
                'pprint_threshold', 'challenger_operator_sha256',
            ) if key in selected
        }
    report = dict(schema='mart-b05-results-v1', advanced=not args.quick,
                  status='B0_REPLAY_VALIDATED' if valid else 'NOT_VALIDATED',
                  attribution_allowed=valid, rows=len(rows), failures=failures,
                  challenger_replays_complete=challenger_complete,
                  challenger_rows=len(challenger_rows), challenger_failures=challenger_failures,
                  challenger_models=challenger_provenance,
                  challenger_baseline='C0 is a byte-exact copy of B0. Quick mode runs only C0 and the combined selected challengers. Advanced C3 and C4 comparisons can use an N88 trained without p_remove; differences include retraining effects. p_remove region rules and N88 cleanup thresholds remain at incumbent settings.',
                  challenger_c0_matches_b0=challenger_baseline_matches,
                  warning='Fresh B0 deterministic replay only, NOT historical operational equivalence. Proxy pixel metrics; B4/B5 use truth at inference and are not deployable models. C0-C4 use whole-development models and source independence is not verified; results do not authorize promotion. If a p_print challenger is selected alongside p_remove, its outputs differ from the frozen p_print inputs used for p_remove training; this combination is diagnostic only.')
    if challenger_descriptors and not challenger_complete:
        report['status'] = 'CHALLENGER_NOT_VALIDATED'
        report['attribution_allowed'] = False
    elif challenger_descriptors and valid:
        report['status'] = 'CHALLENGERS_COMPLETE_DIAGNOSTIC'
    (output / 'summary.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not valid:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
