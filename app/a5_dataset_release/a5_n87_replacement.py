"""N87 observable evidence for A5_N88, without abandoned threshold candidates.

This replaces the old a5_n87_replacement.py and preserves generate() API.
No training release or model promotion is authorised.
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TILE_SIZE = 640
TILE_STRIDE = 320
MODEL_IMAGE_SIZE = 640
PREDICTION_CONFIDENCE = 0.20


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def tile_positions(length):
    if length <= TILE_SIZE:
        return [0]
    positions = list(range(0, length - TILE_SIZE + 1, TILE_STRIDE))
    if positions[-1] != length - TILE_SIZE:
        positions.append(length - TILE_SIZE)
    return positions


def confidence_map(gray, model, device='cpu'):
    if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError('Expected uint8 grayscale aligned observed page')
    height, width = gray.shape
    ph, pw = max(height, TILE_SIZE), max(width, TILE_SIZE)
    canvas = np.full((ph, pw, 3), 255, np.uint8)
    canvas[:height, :width] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    confidence = np.zeros((ph, pw), np.float32)
    for y in tile_positions(ph):
        for x in tile_positions(pw):
            result = model.predict(
                canvas[y:y + TILE_SIZE, x:x + TILE_SIZE],
                conf=PREDICTION_CONFIDENCE,
                imgsz=MODEL_IMAGE_SIZE,
                device=device,
                verbose=False,
                retina_masks=True,
            )[0]
            if result.masks is None:
                continue
            masks = result.masks.data.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            if len(masks) != len(scores):
                raise RuntimeError('YOLO masks/scores mismatch')
            for mask, score in zip(masks, scores):
                resized = cv2.resize(mask, (TILE_SIZE, TILE_SIZE),
                                     interpolation=cv2.INTER_NEAREST) > 0.5
                region = confidence[y:y + TILE_SIZE, x:x + TILE_SIZE]
                use = resized & (score > region)
                region[use] = score
    result = confidence[:height, :width]
    if not np.isfinite(result).all() or np.any((result < 0) | (result > 1)):
        raise RuntimeError('Invalid YOLO confidence values')
    return result


def load_operator(path, print_bundle, remove_bundle, expected_hash):
    path = Path(path)
    if sha256_file(path) != expected_hash:
        raise RuntimeError('Frozen V8.9 operator SHA-256 mismatch')
    for bundle in (print_bundle, remove_bundle):
        if not Path(bundle).is_dir():
            raise RuntimeError(f'Missing frozen provider bundle: {bundle}')
    spec = importlib.util.spec_from_file_location('a5_n87_v89_frozen', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load frozen operator')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    operator = module.load_v89_operator(
        p_print_bundle_root=Path(print_bundle),
        remove_bundle_root=Path(remove_bundle),
    )
    if not isinstance(operator, module.V89Operator):
        raise RuntimeError('Invalid frozen V8.9 operator')
    return module, operator


def a1_evidence(observed, seed, conf, page, module, operator):
    if observed.shape != seed.shape or observed.shape != conf.shape:
        raise ValueError('Observed, mask and confidence shapes differ')
    result = operator.run_page(observed, seed, page=page)
    prepared = module.prepare_mask(seed) > 0
    telea = module.telea_reconstruct(observed, prepared)
    baseline, routes = module.geometry_t80(observed, prepared, telea)
    if not np.array_equal(baseline, result.baseline_v78):
        raise RuntimeError('Frozen V7.8 baseline mismatch')
    ambiguous = np.asarray(routes['ambiguous'], bool)
    p_print = np.asarray(result.p_print, np.float32)
    if p_print.shape != observed.shape:
        raise RuntimeError('Print probability shape mismatch')
    if not np.isfinite(p_print[np.isfinite(p_print)]).all():
        raise RuntimeError('Invalid finite print probabilities')
    a1 = np.asarray(result.corrected, np.uint8).copy()
    if a1.shape != observed.shape:
        raise RuntimeError('A1 corrected image shape mismatch')
    a1[ambiguous] = observed[ambiguous]
    if not np.array_equal(a1[~prepared], observed[~prepared]):
        raise RuntimeError('A1 changed pixels outside intervention mask')
    return {
        'a1': a1,
        'ambiguous': ambiguous,
        'prepared': prepared,
        'p_print': p_print,
        'p_annotation': conf,
    }


def generate(roster_json, checkpoint, operator_path, print_bundle,
             remove_bundle, contract_json, outdir, device='cpu'):
    contract = json.loads(Path(contract_json).read_text())
    for field, path in (
        ('yolo_checkpoint_sha256', checkpoint),
        ('v89_operator_sha256', operator_path),
    ):
        if contract.get(field) != sha256_file(path):
            raise RuntimeError(f'Frozen hash mismatch: {field}')
    from ultralytics import YOLO
    model = YOLO(str(checkpoint))
    module, operator = load_operator(operator_path, print_bundle, remove_bundle,
                                     contract['v89_operator_sha256'])
    roster = json.loads(Path(roster_json).read_text())
    if not isinstance(roster, list) or not roster:
        raise ValueError('Nonempty reviewed-page roster required')
    if len({r['page'] for r in roster}) != len(roster):
        raise ValueError('Duplicate page names')
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=False)
    audit = []
    try:
        for row in roster:
            page = row['page']
            if ('/' in page or '\\' in page or page in ('', '.', '..')
                    or row.get('role') != 'PAIRED_HITL_DEVELOPMENT'
                    or row.get('review_approved') is not True
                    or not row.get('source_group')):
                raise RuntimeError(f'{page}: invalid reviewed-page roster')
            if sha256_file(row['reviewed_mask']) != row.get('reviewed_mask_sha256'):
                raise RuntimeError(f'{page}: reviewed mask hash mismatch')
            observed = cv2.imread(row['observed'], cv2.IMREAD_GRAYSCALE)
            seed = cv2.imread(row['reviewed_mask'], cv2.IMREAD_GRAYSCALE)
            if observed is None or seed is None or observed.shape != seed.shape:
                raise ValueError(f'{page}: unreadable or misaligned input')
            conf = confidence_map(observed, model, device)
            evidence = a1_evidence(observed, seed, conf, page, module, operator)
            target = out / page
            target.mkdir()
            np.save(target / 'p_annotation_float32.npy', conf)
            np.save(target / 'p_annotation_n87_float16.npy', conf.astype(np.float16))
            if not cv2.imwrite(str(target / 'A1_BASELINE.png'), evidence['a1']):
                raise RuntimeError(f'{page}: unable to save A1 baseline')
            np.savez_compressed(
                target / 'arrays.npz',
                ambiguous=evidence['ambiguous'].astype(np.uint8),
                prepared_mask=evidence['prepared'].astype(np.uint8),
                p_print=evidence['p_print'],
                p_annotation=conf,
            )
            audit.append({
                'page': page,
                'source_group': row['source_group'],
                'observed_sha256': sha256_file(row['observed']),
                'reviewed_mask_sha256': row['reviewed_mask_sha256'],
                'outputs': {p.name: sha256_file(p) for p in sorted(target.iterdir())},
            })
        manifest = {
            'schema': 'a5-n87-a1-evidence-v3',
            'n87_settings': {'tile': 640, 'stride': 320, 'imgsz': 640,
                             'conf': 0.20, 'retina_masks': True},
            'checkpoint_sha256': contract['yolo_checkpoint_sha256'],
            'v89_operator_sha256': contract['v89_operator_sha256'],
            'pages': audit,
            'status': 'GENERATOR_EVIDENCE_ONLY_PENDING_N88_DATASET_AUDIT',
            'dataset_release': False,
            'model_training': False,
            'clean_truth_read': False,
        }
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        return manifest
    except Exception as exc:
        (out / 'FAILED.txt').write_text(f'{type(exc).__name__}: {exc}\n')
        raise
