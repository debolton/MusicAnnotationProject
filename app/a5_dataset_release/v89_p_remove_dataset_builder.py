"""V8.9-derived p_remove residual-population dataset builder (development evidence only).

Input directory: one subdirectory per page with observed.png, reviewed_seed.png,
clean.png and metadata.json {"source_group": "...", "role": "development"}.

Stage A runs the frozen V8.9.2 operator on observable inputs only and locks the
candidate population (operator M3 pixels) and predictors. Stage B opens the clean
page, strictly to label the locked candidates. No model fitting or promotion.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from app.premove_training import premove_spec as spec

LABELS = {'REMOVE': 0, 'PROTECT': 1, 'RECONSTRUCT': 2, 'UNCERTAIN': 3}
INCUMBENT_COLUMNS = ['raw_remove_score', 'p_remove', 'safe_remove']
INK_PIXEL_THRESHOLD = 200  # same observed-ink threshold as the operator candidate rule


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


from app.common import sha256_file as sha


def image(path):
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    require(a is not None, f'Unreadable {path}')
    return a


def load_operator(path, print_bundle, remove_bundle, device='cpu'):
    require(Path(print_bundle).is_dir() and Path(remove_bundle).is_dir(), 'Frozen provider bundle missing')
    loader = importlib.util.spec_from_file_location('v89_premove_frozen_operator', str(path))
    require(loader is not None and loader.loader is not None, 'Invalid frozen operator source')
    module = importlib.util.module_from_spec(loader)
    sys.modules[loader.name] = module
    loader.loader.exec_module(module)
    operator = module.load_v89_operator(Path(print_bundle), Path(remove_bundle), device=device)
    require(isinstance(operator, module.V89Operator), 'Invalid frozen V8.9 operator')
    return operator


def truth_labels(clean, observed, candidates):
    """Label locked candidates from the registered clean page.

    Clean paper -> REMOVE. Clean ink with the observed pixel still dark -> PROTECT.
    Clean ink with the observed pixel already light -> RECONSTRUCT. Ink boundary -> UNCERTAIN.
    """
    ink = cv2.adaptiveThreshold(clean, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 41, 15) > 0
    kernel = np.ones((3, 3), np.uint8)
    near = cv2.dilate(ink.astype(np.uint8), kernel) > 0
    eroded = cv2.erode(ink.astype(np.uint8), kernel) > 0
    boundary = np.logical_xor(near, eroded)
    labels = np.full(clean.shape, -1, np.int8)
    inside = candidates & ~boundary
    labels[inside & ~near] = LABELS['REMOVE']
    labels[inside & near & (observed < INK_PIXEL_THRESHOLD)] = LABELS['PROTECT']
    labels[inside & near & (observed >= INK_PIXEL_THRESHOLD)] = LABELS['RECONSTRUCT']
    labels[candidates & boundary] = LABELS['UNCERTAIN']
    return labels


def build(source, out, operator_path, print_bundle, remove_bundle, device='cpu',
          operator_override=None, pprint_identity=None):
    source = Path(source)
    out = Path(out)
    operator_path = Path(operator_path)
    require(source.is_dir(), 'Input page directory missing')
    require(not out.exists(), 'Output must be a new directory')
    pages = sorted(p for p in source.iterdir() if p.is_dir())
    require(bool(pages), 'No page inputs')
    operator = (operator_override if operator_override is not None
                else load_operator(operator_path, print_bundle, remove_bundle, device))
    out.mkdir(parents=True)
    predictors, incumbent, audit, page_inputs, bundles = [], [], [], [], set()
    observed_pages = {}
    # Stage A: observable only; no clean page is opened.
    for p in pages:
        meta = json.loads((p / 'metadata.json').read_text())
        page = meta.get('page', p.name)
        require(isinstance(page, str) and page not in ('', '.', '..')
                and '/' not in page and '\\' not in page,
                'Unsafe page ID')
        group = str(meta.get('source_group', '')).strip()
        require(group and meta.get('role') == 'development', f'{page}: not an approved development role')
        require(meta.get('intended_use') == 'model_training',
                f'{page}: source is not designated for general model training')
        observed = image(p / 'observed.png')
        seed = image(p / 'reviewed_seed.png')
        require(observed.shape == seed.shape, f'{page}: observed/mask mismatch')
        result = operator.run_page(observed, seed, page=page)
        require(result.audit.get('uses_clean_truth') is False, f'{page}: operator used clean truth')
        bundles.add((result.audit['operator_bundle_id'], result.audit['p_print_bundle_id'],
                     result.audit['remove_bundle_id']))
        features = result.features.sort_values(['y', 'x'], kind='mergesort').reset_index(drop=True)
        require(len(features) == int(result.m3_mask.sum()), f'{page}: features do not cover M3 exactly')
        keep = ['page', 'y', 'x'] + [c for c in spec.PREDICTOR_ALLOWLIST] + ['component_id']
        base = features[keep].copy()
        base.insert(1, 'source_group', group)
        predictors.append(base)
        incumbent.append(features[['page', 'y', 'x'] + INCUMBENT_COLUMNS])
        audit.append({'page': page, 'source_group': group,
                      'intended_use': meta['intended_use'], 'candidates': len(features),
                      'observed_sha256': sha(p / 'observed.png'),
                      'observed_pixels_sha256': hashlib.sha256(observed.tobytes()).hexdigest(),
                      'incumbent_safe_remove': int(features.safe_remove.sum()) if len(features) else 0})
        observed_pages[page] = observed
        page_inputs.append({'page': page, 'clean_path': str(p / 'clean.png'),
                            'observed_sha256': sha(p / 'observed.png'),
                            'reviewed_mask_sha256': sha(p / 'reviewed_seed.png')})
    require(len(bundles) == 1, 'Operator bundle identity changed between pages')
    frame = pd.concat(predictors, ignore_index=True)
    shadow = pd.concat(incumbent, ignore_index=True)
    frame = frame.sort_values(['source_group', 'page', 'y', 'x'], kind='mergesort').reset_index(drop=True)
    shadow = shadow.sort_values(['page', 'y', 'x'], kind='mergesort').reset_index(drop=True)
    spec.validate_predictors([c for c in frame.columns if c not in ('page', 'source_group', 'y', 'x', 'component_id')])
    frame['candidate_id'] = np.arange(len(frame), dtype=np.int64)
    frame.to_parquet(out / 'candidate_predictors.parquet', index=False)
    shadow.to_parquet(out / 'incumbent_audit.parquet', index=False)
    # Observed pixels only; lets spatial challengers rebuild patches without re-reading the source release.
    np.savez_compressed(out / 'observed_pages.npz', **observed_pages)
    operator_bundle, print_id, remove_id = next(iter(bundles))
    lock = {'schema': 'v89-premove-candidate-lock-v1', 'spec_version': spec.SPEC_VERSION,
            'spec_lock_id': spec.spec_lock_id(),
            'operator_source_sha256': sha(operator_path),
            'operator_bundle_id': operator_bundle, 'p_print_bundle_id': print_id,
            'remove_bundle_id': remove_id, 'pages': audit,
            'candidate_predictors_sha256': sha(out / 'candidate_predictors.parquet'),
            'incumbent_audit_sha256': sha(out / 'incumbent_audit.parquet'),
            'truth_read': False, 'model_training': False}
    if pprint_identity:
        lock.update(pprint_identity)
    (out / 'observable_lock.json').write_text(json.dumps(lock, indent=2))
    # Stage B: clean truth, strictly to label the locked candidates.
    parts = []
    for row in page_inputs:
        page = row['page']
        q = frame[frame.page == page]
        if q.empty:
            continue
        observed = image(Path(row['clean_path']).with_name('observed.png'))
        clean = image(row['clean_path'])
        require(clean.shape == observed.shape, f'{page}: clean registration shape mismatch')
        candidates = np.zeros(clean.shape, bool)
        candidates[q.y.to_numpy(int), q.x.to_numpy(int)] = True
        labels = truth_labels(clean, observed, candidates)
        values = labels[q.y.to_numpy(int), q.x.to_numpy(int)]
        parts.append(pd.DataFrame({'candidate_id': q.candidate_id.to_numpy(), 'page': page,
                                   'source_group': q.source_group.to_numpy(),
                                   'y': q.y.to_numpy(), 'x': q.x.to_numpy(), 'label': values}))
    manifest = {'schema': 'v89-premove-dataset-v1', 'development_only': True,
                'training_authorised': False, 'training_ready': False,
                'spec_lock_id': lock['spec_lock_id'],
                'operator_source_sha256': lock['operator_source_sha256'],
                'observable_lock_sha256': sha(out / 'observable_lock.json'),
                'pprint_run_id': lock.get('pprint_run_id'),
                'label_mapping': LABELS,
                'registration_boundary_exclusion': 'NOT_APPLIED',
                'candidate_pages': len(page_inputs), 'candidates': len(frame),
                'source_group_intended_uses': {
                    row['source_group']: 'model_training' for row in audit
                },
                'source_groups': int(frame.source_group.nunique()) if len(frame) else 0}
    if not parts:
        manifest['status'] = 'NO_CANDIDATES'
        (out / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2))
        return manifest
    labelled = pd.concat(parts, ignore_index=True).sort_values('candidate_id', kind='mergesort')
    require(not labelled.duplicated(['page', 'y', 'x']).any(), 'Duplicate candidates')
    require(bool((labelled.label >= 0).all()), 'Unlabelled candidate')
    labelled.to_parquet(out / 'candidate_labels.parquet', index=False)
    counts = labelled.label.value_counts().to_dict()
    manifest.update({
        'pprint_run_id': lock.get('pprint_run_id'),
        'label_counts': {name: int(counts.get(code, 0)) for name, code in LABELS.items()},
        'candidate_labels_sha256': sha(out / 'candidate_labels.parquet'),
        'enough_groups_for_future_fold_design': bool(manifest['source_groups'] >= 3),
        'status': 'BUILD_COMPLETE_TRAINING_BLOCKED'})
    (out / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pages', type=Path, required=True)
    ap.add_argument('--operator-source', type=Path, required=True)
    ap.add_argument('--print-bundle', type=Path, required=True)
    ap.add_argument('--remove-bundle', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    print(json.dumps(build(a.pages, a.output, a.operator_source, a.print_bundle, a.remove_bundle, a.device), indent=2))


if __name__ == '__main__':
    cli()
