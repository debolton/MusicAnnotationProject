"""Development-only assessment of a frozen final p_print model."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import pprint_cohorts as cohorts
from . import pprint_final_training as final
from .pprint_v82f_assessment import paired


def _read_artifact(s3, bucket, run_id, commit, name):
    digest = commit.get('files', {}).get(name)
    if not isinstance(digest, str) or not cohorts.HEX.fullmatch(digest):
        raise ValueError(f'Final run missing committed artifact: {name}')
    return cohorts.get(s3, bucket, final.FINAL_RUNS + run_id + '/' + name, digest)


def inspect_inputs(s3, bucket, run_id, evaluation_cohort_id):
    if any(not isinstance(value, str) or not cohorts.HEX.fullmatch(value)
           for value in (run_id, evaluation_cohort_id)):
        raise ValueError('Invalid final run or evaluation cohort ID')
    prefix = final.FINAL_RUNS + run_id + '/'
    commit_bytes = cohorts.get(s3, bucket, prefix + 'COMMIT.json')
    commit = json.loads(commit_bytes)
    if commit.get('schema') != 'pprint-final-run-v1' or commit.get('run_id') != run_id:
        raise ValueError('Invalid final run commit')
    summary = json.loads(_read_artifact(s3, bucket, run_id, commit, 'summary.json'))
    if summary.get('schema') != 'pprint-final-development-v1' or summary.get('run_id') != run_id:
        raise ValueError('Invalid final run summary')
    if summary.get('status') not in ('FINAL_DEVELOPMENT_SCORED', 'FINAL_NO_FEASIBLE_THRESHOLD'):
        raise ValueError('Final run is not complete')
    dev_id, aux_id = summary.get('development_cohort_id'), summary.get('auxiliary_cohort_id')
    if any(not isinstance(cid, str) or not cohorts.HEX.fullmatch(cid) for cid in (dev_id, aux_id)):
        raise ValueError('Invalid final run cohort identity')
    if len({dev_id, aux_id, evaluation_cohort_id}) != 3:
        raise ValueError('Evaluation cohort must differ from training and auxiliary cohorts')

    dev, dev_releases, _, dev_rows = cohorts.load(s3, bucket, dev_id)
    aux, aux_releases, _, aux_rows = cohorts.load(s3, bucket, aux_id)
    evaluation, releases, _, rows = cohorts.load(s3, bucket, evaluation_cohort_id)
    if any(c.get('role') != 'DEVELOPMENT_ONLY' for c in (dev, aux, evaluation)):
        raise ValueError('Only development-role cohorts may be used')
    groups = [set(frame.source_group.astype(str)) for frame in (dev_rows, aux_rows, rows)]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Evaluation, training and auxiliary source groups must not overlap')
    release_ids = [{r['dataset_id'] for r in group} for group in (dev_releases, aux_releases, releases)]
    if any(release_ids[i] & release_ids[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Evaluation, training and auxiliary dataset releases must not overlap')
    roles = {group: role for role, values in zip(('training', 'auxiliary', 'evaluation'), groups)
             for group in values}
    final._check_observation_separation(s3, bucket, dev_releases + aux_releases + releases, roles)
    if rows.empty:
        raise ValueError('Evaluation cohort has no eligible pixels')
    if set(summary.get('training_groups', [])) != groups[0]:
        raise ValueError('Final training group roster differs from its cohort')
    calibration = final._group_set(summary.get('calibration_groups'), 'calibration_groups')
    selection = final._group_set(summary.get('threshold_groups'), 'threshold_groups')
    if calibration & selection or calibration | selection != groups[1]:
        raise ValueError('Final auxiliary group roster differs from its cohort')
    return summary, commit, hashlib.sha256(commit_bytes).hexdigest(), aux_releases, aux_rows, releases, rows


def assess_final(s3, bucket, run_id, evaluation_cohort_id, incumbent_adapter, truth_adapter, progress=None):
    from .pprint_streaming_provider import StreamingPageProvider
    from .pprint_threshold import apply_page_policy
    from .pprint_trainer import CHANNELS, TopologyCNN, padded, patches, predict
    import joblib
    import sklearn
    from sklearn.isotonic import IsotonicRegression
    import torch

    def report(stage, completed=0, total=None, page=None):
        if progress:
            progress(stage, completed, total, page)

    report('VERIFYING_INPUTS')
    summary, commit, commit_hash, aux_releases, aux_rows, releases, rows = inspect_inputs(
        s3, bucket, run_id, evaluation_cohort_id)
    source_hashes = summary.get('software', {}).get('source_sha256', {})
    for name in ('pprint_trainer.py', 'pprint_streaming_provider.py', 'pprint_threshold.py'):
        current = hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        if source_hashes.get(name) != current:
            raise ValueError(f'Final model source identity differs: {name}')
    if summary.get('channels') != list(CHANNELS) or summary.get('patch') != 33:
        raise ValueError('Final model input schema differs')
    if summary.get('software', {}).get('scikit_learn') != sklearn.__version__:
        raise ValueError('Final calibrator scikit-learn version differs from training')
    checkpoint = _read_artifact(s3, bucket, run_id, commit, 'model.pt')
    calibration_bytes = _read_artifact(s3, bucket, run_id, commit, 'calibrator.joblib')
    policy = json.loads(_read_artifact(s3, bucket, run_id, commit, 'threshold.json'))
    if (policy.get('schema') != 'pprint-final-threshold-v1' or policy.get('run_id') != run_id
            or policy != summary.get('threshold_selection')):
        raise ValueError('Final policy identity mismatch')
    threshold = policy.get('threshold')
    if (policy.get('minimum_component_pixels') != 2 or policy.get('connectivity') != 8
            or (threshold is not None and (not isinstance(threshold, (int, float))
                or not np.isfinite(threshold) or not 0 <= threshold <= 1))):
        raise ValueError('Unsupported final policy')
    if (threshold is None) != (summary['status'] == 'FINAL_NO_FEASIBLE_THRESHOLD'):
        raise ValueError('Final policy and run status disagree')

    model = TopologyCNN()
    model.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location='cpu', weights_only=True), strict=True)
    calibrator = joblib.load(io.BytesIO(calibration_bytes))
    if not isinstance(calibrator, IsotonicRegression):
        raise ValueError('Invalid final calibrator')
    saved_replay = pd.read_parquet(io.BytesIO(_read_artifact(s3, bucket, run_id, commit, 'replay.parquet')))
    calibration_rows = aux_rows[
        aux_rows.source_group.isin(summary['calibration_groups']) & aux_rows.label.isin([0, 1])
    ].sort_values(['source_group', 'dataset_id', 'page', 'y', 'x']).reset_index(drop=True).head(64)
    replay_keys = ['dataset_id', 'page', 'y', 'x']
    if (len(calibration_rows) == 0 or len(saved_replay) != len(calibration_rows)
            or not set(replay_keys + ['raw_print']).issubset(saved_replay.columns)
            or not saved_replay[replay_keys].reset_index(drop=True).equals(
                calibration_rows[replay_keys].reset_index(drop=True))):
        raise ValueError('Final checkpoint replay roster differs')
    replay_provider = StreamingPageProvider(s3, bucket, cohorts.DATASETS,
                                            {r['dataset_id']: r for r in aux_releases}, CHANNELS, padded, patches)
    try:
        report('REPLAYING_CHECKPOINT')
        replay = predict(model, calibration_rows, replay_provider, 'cpu', 32)
    finally:
        replay_provider.close()
    expected_replay = saved_replay.raw_print.to_numpy(dtype=float)
    if not np.isfinite(expected_replay).all() or not np.allclose(replay, expected_replay, rtol=1e-5, atol=1e-6):
        raise ValueError('Final checkpoint CPU replay does not match training evidence')
    rows = rows.sort_values(['source_group', 'dataset_id', 'page', 'y', 'x']).reset_index(drop=True)
    provider = StreamingPageProvider(s3, bucket, cohorts.DATASETS,
                                     {r['dataset_id']: r for r in releases}, CHANNELS, padded, patches)
    try:
        report('SCORING_FINAL_MODEL', 0, len(rows))
        raw = predict(model, rows, provider, 'cpu', 32,
                      on_batch=lambda done, total: report('SCORING_FINAL_MODEL', done, total))
    finally:
        provider.close()
    calibrated = np.asarray(calibrator.predict(raw), dtype=float)
    if len(calibrated) != len(rows) or not np.isfinite(calibrated).all() or ((calibrated < 0) | (calibrated > 1)).any():
        raise ValueError('Invalid calibrated final predictions')
    rows['p_print'] = calibrated
    rows['decision'] = np.where(apply_page_policy(rows, threshold), 'PRINT_CANDIDATE', 'UNCERTAIN')
    report('SCORING_INCUMBENT')
    incumbent = incumbent_adapter(rows)
    report('VERIFYING_TRUTH')
    truth = truth_adapter(rows)
    result = paired(rows, incumbent, truth, progress)
    result.update(
        schema='pprint-final-paired-development-v1', run_id=run_id,
        final_commit_sha256=commit_hash, evaluation_cohort_id=evaluation_cohort_id,
        development_cohort_id=summary['development_cohort_id'],
        auxiliary_cohort_id=summary['auxiliary_cohort_id'], threshold=threshold,
        threshold_selection_target_precision=policy.get('target_precision'),
        checkpoint_cpu_replay='MATCHED_WITH_TOLERANCE', replay_relative_tolerance=1e-5,
        replay_absolute_tolerance=1e-6,
        independent_validation='NOT_TESTED', promotion_authorised=False,
        limitations=[
            'Development-only assessment, not an independent promotion test.',
            'Source-group names, release identities and exact observed-image hashes cannot detect all related or altered scans.',
            'Paired p_print decisions are not a full challenger operator replay or whole-page safety assessment.',
            'CPU checkpoint replay matches only a small saved calibration sample within tolerance; CPU and GPU decisions may differ near the threshold.',
        ])
    return result
