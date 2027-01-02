"""Verify and align development p_remove scores with N88 training pages."""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.premove_training import premove_cohorts, premove_training_service
from . import a5_native_pipeline as native


def load_scores(s3, bucket, run_id, refs, pages, cache_dir=None):
    if not native.HEX.fullmatch(run_id):
        raise ValueError('Invalid p_remove run ID')
    prefix = premove_training_service.RUNS + run_id + '/'
    result = premove_training_service.saved(s3, bucket, run_id)
    manifest = json.loads(premove_cohorts.get(s3, bucket, prefix + 'run_manifest.json'))
    if (not isinstance(result, dict) or result.get('run_id') != run_id
            or result.get('role') != 'DEVELOPMENT_ONLY'
            or result.get('oof_status') != 'COMPLETED'
            or result.get('whole_model_status') != 'TRAINED'
            or manifest.get('schema') != 'premove-run-artifacts-v1'
            or manifest.get('run_id') != run_id
            or manifest.get('cohort_id') != result.get('cohort_id')):
        raise ValueError('p_remove run is not a completed development run')
    record = (manifest.get('files') or {}).get('oof_predictions.parquet') or {}
    if not isinstance(record.get('sha256'), str):
        raise ValueError('p_remove OOF prediction identity missing')
    scores = pd.read_parquet(io.BytesIO(premove_cohorts.get(
        s3, bucket, prefix + 'oof_predictions.parquet', record['sha256'])))
    cohort, frame = premove_training_service.load_frame(s3, bucket, result['cohort_id'])
    expected_pprint_ids = {ref.get('pprint_run_id') for ref in refs.values()}
    if len(expected_pprint_ids) != 1 or cohort.get('pprint_run_id') not in expected_pprint_ids:
        raise ValueError('p_remove and N88 were built with different p_print runs')
    if any(ref['v89_operator_sha256'] != cohort['operator']['source_sha256'] for ref in refs.values()):
        raise ValueError('p_remove and N88 use different V8.9 operator sources')
    columns = ['dataset_id', 'candidate_id', 'page', 'source_group', 'y', 'x', 'label']
    if (not set(columns + ['fold', 'calibrated_score']).issubset(scores.columns)
            or not scores[columns].reset_index(drop=True).equals(frame[columns].reset_index(drop=True))):
        raise ValueError('p_remove OOF rows do not match the verified cohort')
    folds = premove_training_service.fold_assignment(
        frame.source_group, min(premove_training_service.MAX_FOLDS, frame.source_group.nunique()))
    if not np.array_equal(scores.fold.to_numpy(), folds):
        raise ValueError('p_remove OOF folds do not match source groups')
    values = scores.calibrated_score.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError('Invalid p_remove OOF probabilities')

    upstream = {}
    for ref in cohort['datasets']:
        dataset_id = ref['dataset_id']
        release = premove_cohorts.committed(s3, bucket, dataset_id)
        base = premove_cohorts.DATASETS + dataset_id + '/'
        commit = json.loads(premove_cohorts.get(s3, bucket, base + 'COMMIT.json'))
        identity_hash = commit['files'].get('source_identity.json')
        if not identity_hash:
            raise ValueError('p_remove dataset source identity missing')
        identity = json.loads(premove_cohorts.get(s3, bucket, base + 'source_identity.json', identity_hash))
        if not isinstance(identity.get('source_lock'), str) or not identity['source_lock']:
            raise ValueError('p_remove dataset source lock missing')
        for page in release['observable_lock']['pages']:
            if page['page'] not in identity.get('selected_pages', []):
                raise ValueError('p_remove page is absent from its source identity')
            key = (identity.get('source_lock'), page['page'])
            if key in upstream:
                raise ValueError('Duplicate p_remove source page')
            upstream[key] = (dataset_id, page)

    maps = {}
    for number, (key, ref) in enumerate(refs.items()):
        if not isinstance(ref['source_lock'], str) or not ref['source_lock']:
            raise ValueError(f'{key[1]}: N88 source lock missing')
        match = upstream.get((ref['source_lock'], key[1]))
        if match is None:
            raise ValueError(f'{key[1]}: no matching p_remove OOF page')
        dataset_id, locked = match
        if (locked.get('observed_sha256') != ref['observed_sha256']
                or locked.get('source_group') != ref['source_group']):
            raise ValueError(f'{key[1]}: p_remove and N88 source identities differ')
        selected = (scores.dataset_id == dataset_id) & (scores.page == key[1])
        rows = scores.loc[selected]
        channels = pages.get(*key)
        shape = channels['observed'].shape
        y, x = rows.y.to_numpy(dtype=int), rows.x.to_numpy(dtype=int)
        if (np.any(y < 0) or np.any(x < 0) or np.any(y >= shape[0]) or np.any(x >= shape[1])
                or rows.duplicated(['y', 'x']).any()):
            raise ValueError(f'{key[1]}: invalid p_remove candidate coordinates')
        print_scores = frame.loc[selected, 'p_print'].to_numpy(dtype=np.float64)
        print_available = np.isfinite(print_scores)
        if (not np.array_equal(print_available, channels['p_print_available'][y, x].astype(bool))
                or not np.allclose(print_scores[print_available],
                                   channels['p_print_value'][y[print_available], x[print_available]],
                                   rtol=1e-6, atol=1e-6)):
            raise ValueError(f'{key[1]}: p_print inputs differ between p_remove and N88')
        probability = np.zeros(shape, np.float32)
        available = np.zeros(shape, np.uint8)
        probability[y, x] = rows.calibrated_score.to_numpy(dtype=np.float32)
        available[y, x] = 1
        if cache_dir is None:
            maps[key] = {'p_remove_value': probability, 'p_remove_available': available}
        else:
            probability_path = Path(cache_dir) / f'{number}-probability.npy'
            available_path = Path(cache_dir) / f'{number}-available.npy'
            np.save(probability_path, probability)
            np.save(available_path, available)
            maps[key] = {'p_remove_value': probability_path, 'p_remove_available': available_path}
    return maps, result
