"""Train one development challenger with disjoint calibration and selection data."""
from __future__ import annotations

import hashlib
import io
import json
import platform
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from . import pprint_cohorts as cohort

FINAL_RUNS = 'music_annotation_evidence/v89_p_print/final_runs/'
GOLD_STANDARD_PREFIX = 'music_annotation_evidence/v89_p_print/gold_standard_testing/'


def _group_set(values, name):
    if not isinstance(values, list) or not values:
        raise ValueError(f'{name} must be a nonempty list')
    if any(not isinstance(value, str) or not value.strip() or value != value.strip() for value in values):
        raise ValueError(f'{name} contains an invalid source group')
    if len(set(values)) != len(values):
        raise ValueError(f'{name} contains duplicate source groups')
    return set(values)


def _check_observation_separation(s3, bucket, releases, roles):
    """Reject byte-identical observed pages across training, calibration and selection."""
    seen = {}
    for release in releases:
        ds = release['dataset_id']
        name = 'observable_lock.json'
        lock = json.loads(cohort.get(s3, bucket, cohort.DATASETS + ds + '/' + name, release['files'][name]))
        for _, group, digest in cohort.observed_page_hashes(ds, release['eligible'], lock):
            role = roles[group]
            if digest in seen and seen[digest] != role:
                raise ValueError('Identical observed page appears in multiple data roles')
            seen[digest] = role


def inspect_inputs(s3, bucket, development_cohort_id, auxiliary_cohort_id,
                   calibration_groups, threshold_groups, development_run_id=None):
    """Verify immutable inputs and predeclared, disjoint source-group roles."""
    for value in (development_cohort_id, auxiliary_cohort_id):
        if not isinstance(value, str) or not cohort.HEX.fullmatch(value):
            raise ValueError('Cohort IDs must be 64 lowercase hex characters')
    if development_run_id is not None and (
            not isinstance(development_run_id,str) or not cohort.HEX.fullmatch(development_run_id)):
        raise ValueError('Run ID must be 64 lowercase hex characters')
    if development_cohort_id == auxiliary_cohort_id:
        raise ValueError('Development and auxiliary cohorts must differ')
    calibration_set = _group_set(calibration_groups, 'calibration_groups')
    threshold_set = _group_set(threshold_groups, 'threshold_groups')
    if calibration_set & threshold_set:
        raise ValueError('Calibration and threshold-selection groups overlap')

    dev, dev_releases, stable, dev_eligible = cohort.load(s3, bucket, development_cohort_id)
    aux, aux_releases, _, aux_eligible = cohort.load(s3, bucket, auxiliary_cohort_id)
    if dev.get('role') != 'DEVELOPMENT_ONLY' or aux.get('role') != 'DEVELOPMENT_ONLY':
        raise ValueError('Only development-role cohorts may be used for final training')
    dev_groups = set(dev_eligible.source_group.astype(str))
    aux_groups = set(aux_eligible.source_group.astype(str))
    dev_uses = dev.get('source_group_intended_uses', {})
    aux_uses = aux.get('source_group_intended_uses', {})
    if any(not isinstance(dev_uses.get(group), str)
           or dev_uses.get(group) not in cohort.TRAINING_USES for group in dev_groups):
        raise ValueError('Final CNN cohort includes sources not designated for model training')
    if dev_groups & aux_groups:
        raise ValueError('Development and auxiliary source groups overlap')
    if calibration_set | threshold_set != aux_groups:
        raise ValueError('Assign every auxiliary source group to exactly one role')
    if any(aux_uses.get(group) != 'pprint_calibration' for group in calibration_set):
        raise ValueError('Calibration groups must be designated for P-print calibration')
    if any(aux_uses.get(group) != 'pprint_threshold' for group in threshold_set):
        raise ValueError('Threshold groups must be designated for P-print threshold selection')
    if set(stable.source_group.astype(str)) != dev_groups:
        raise ValueError('Every development source group must have stable training samples')
    if set(stable.label.unique()) != {0, 1}:
        raise ValueError('Final training requires both binary classes')
    dev_ids = {r['dataset_id'] for r in dev_releases}
    if dev_ids & {r['dataset_id'] for r in aux_releases}:
        raise ValueError('Development and auxiliary releases overlap')
    roles = {g: 'training' for g in dev_groups}
    roles.update({g: 'calibration' for g in calibration_set})
    roles.update({g: 'threshold' for g in threshold_set})
    _check_observation_separation(s3, bucket, dev_releases + aux_releases, roles)

    calibration = aux_eligible[aux_eligible.source_group.isin(calibration_set) & aux_eligible.label.isin([0, 1])].copy()
    selection = aux_eligible[aux_eligible.source_group.isin(threshold_set)].copy()
    if set(calibration.label.unique()) != {0, 1}:
        raise ValueError('Calibration groups must contain both binary classes')
    if set(selection.label.unique()) & {0, 1} != {0, 1}:
        raise ValueError('Threshold-selection groups must contain both binary classes')

    report = {
        'development_cohort_id': development_cohort_id, 'auxiliary_cohort_id': auxiliary_cohort_id,
        'development_run_id': development_run_id,'development_run_commit_sha256':None,
        'training_groups': sorted(dev_groups), 'calibration_groups': sorted(calibration_set),
        'threshold_groups': sorted(threshold_set), 'training_rows': len(stable),
        'calibration_binary_rows': len(calibration), 'threshold_eligible_rows': len(selection),
        'gold_standard_used': False, 'independent_validation': 'NOT_TESTED',
        'promotion_authorised': False,
    }
    if development_run_id is None:
        return report,dev_releases+aux_releases,stable,calibration,selection

    base = cohort.RUNS + development_run_id + '/'
    commit_bytes = cohort.get(s3, bucket, base + 'COMMIT.json')
    commit = json.loads(commit_bytes)
    if commit.get('schema') != 'pprint-development-run-v1':
        raise ValueError('Development evidence is not a committed OOF run')
    files = commit.get('files', {})
    for name in ('development_summary.json', 'tables/oof_predictions.parquet'):
        if name not in files:
            raise ValueError(f'Development evidence missing {name}')
    summary = json.loads(cohort.get(s3, bucket, base + 'development_summary.json', files['development_summary.json']))
    if summary.get('run_id') != development_run_id or summary.get('cohort_id') != development_cohort_id \
            or summary.get('status') != 'DEVELOPMENT_OOF_SCORED':
        raise ValueError('OOF run does not match the development cohort')
    from .pprint_v82f_assessment import verify_oof_frame
    oof = pd.read_parquet(io.BytesIO(cohort.get(s3, bucket, base + 'tables/oof_predictions.parquet',
                                                files['tables/oof_predictions.parquet'])))
    verify_oof_frame(s3, bucket, development_run_id, commit, oof)

    report['development_run_commit_sha256']=hashlib.sha256(commit_bytes).hexdigest()
    return report, dev_releases + aux_releases, stable, calibration, selection


def train_final(s3, bucket, cohort_id, *, auxiliary_cohort_id, calibration_groups,
                threshold_groups, development_run_id, epochs=12, batch=32, progress=None,
                should_cancel=None, job_id=None, max_folds=None, resume_run_id=None,
                fold_mode='c1_grouped10'):
    from . import pprint_prepare
    from .pprint_gpu_lane import gpu_lane
    from .pprint_jobs import TrainingCancelled
    from .pprint_streaming_provider import StreamingPageProvider
    from .pprint_threshold import apply_page_policy, select_page_policy
    from .pprint_trainer import CHANNELS, padded, patches, predict, replay_model, save_model, train_fold
    from sklearn.isotonic import IsotonicRegression
    import cv2
    import joblib
    import sklearn
    import torch

    def check_cancel():
        if should_cancel and should_cancel():
            raise TrainingCancelled('Final training cancelled')

    def report(**fields):
        if progress:
            progress(**fields)

    if max_folds is not None or resume_run_id is not None:
        raise ValueError('Final training does not support fold testing or resume')
    if not 1 <= epochs <= 12 or not 16 <= batch <= 512:
        raise ValueError('Unapproved training settings')
    check_cancel()
    for cid in (cohort_id, auxiliary_cohort_id):
        if pprint_prepare.ready(s3, bucket, cid).get('ready') is not True:
            raise ValueError('Both cohorts require verified CPU preparation')
    if not torch.cuda.is_available():
        raise RuntimeError('Final training requires a CUDA GPU')
    evidence, releases, stable, calibration, selection = inspect_inputs(
        s3, bucket, cohort_id, auxiliary_cohort_id, calibration_groups, threshold_groups, development_run_id)
    stable = stable.sort_values(['source_group', 'dataset_id', 'page', 'y', 'x']).reset_index(drop=True)
    calibration = calibration.sort_values(['source_group', 'dataset_id', 'page', 'y', 'x']).reset_index(drop=True)
    selection = selection.sort_values(['source_group', 'dataset_id', 'page', 'y', 'x']).reset_index(drop=True)
    run_id = hashlib.sha256((cohort_id + uuid.uuid4().hex).encode()).hexdigest()
    prefix = FINAL_RUNS + run_id + '/'
    inventory = {}

    def put(name, value):
        check_cancel()
        data = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, allow_nan=False).encode()
        digest = hashlib.sha256(data).hexdigest()
        s3.put_object(Bucket=bucket, Key=prefix + name, Body=data, IfNoneMatch='*')
        cohort.get(s3, bucket, prefix + name, digest)
        inventory[name] = digest

    provider = StreamingPageProvider(s3, bucket, cohort.DATASETS,
                                     {r['dataset_id']: r for r in releases},
                                     CHANNELS, padded, patches, job_id=job_id,
                                     should_cancel=should_cancel, progress=report)
    try:
        report(stage='training_final', phase='training_final', fold=1, progress_percent=0,
               latest_loss=None, loss_is_live=False, run_id=run_id)

        def on_epoch(epoch, loss):
            check_cancel()
            report(stage='epoch_complete', phase='epoch_complete', epoch=epoch, epoch_completed=epoch,
                   latest_loss=float(loss), loss_is_live=False, progress_percent=int(65 * epoch / epochs))

        def on_batch(epoch, done, total, phase):
            check_cancel()
            report(stage=phase, phase=phase, epoch=epoch, epoch_completed=epoch-1,
                   batch_completed=done, batches_total=total,
                   **({'loss_is_live': False} if done == 0 else {}),
                   progress_percent=int(65 * (epoch-1 + done/max(total, 1)) / epochs))

        guard = lambda: gpu_lane(cancelled=should_cancel)
        def on_diagnostics(diagnostic):
            if diagnostic.get('phase') != 'epoch_profile':
                return
            from app import training_timing
            event = {'training_phase': 'whole_model', 'run_id': run_id, **diagnostic}
            if job_id:
                event = training_timing.write(
                    s3, bucket, 'music_annotation_evidence/v89_p_print/jobs/' + job_id + '/timings/', event)
            report(training_timing_last_epoch=event)

        model, history = train_fold(stable, provider, 'cuda', epochs, batch,
                                    on_epoch=on_epoch, on_batch=on_batch, gpu_guard=guard,
                                    on_diagnostics=on_diagnostics)
        check_cancel()
        with guard():
            checkpoint = save_model(model)
        replay_rows = calibration.iloc[:min(64, len(calibration))]
        replay_scores = replay_model(model, checkpoint, replay_rows, provider, 'cuda', batch, gpu_guard=guard)
        replay = replay_rows[['dataset_id', 'page', 'y', 'x']].copy()
        replay['raw_print'] = replay_scores
        replay_buffer = io.BytesIO()
        replay.to_parquet(replay_buffer, index=False)
        report(stage='calibrating_final', phase='calibrating_final', progress_percent=70,
               scored_rows=0, scoring_rows_total=len(calibration))
        def score_progress(stage, start, done, total):
            check_cancel()
            report(stage=stage, phase=stage, scored_rows=done,
                   scoring_rows_total=total, progress_percent=start + int(10 * done / max(total, 1)))
        raw_calibration = predict(
            model, calibration, provider, 'cuda', batch, gpu_guard=guard,
            on_batch=lambda done, total: score_progress('calibrating_final', 70, done, total))
        check_cancel()
        calibrator = IsotonicRegression(out_of_bounds='clip').fit(raw_calibration, calibration.label)
        report(stage='selecting_final_threshold', phase='selecting_final_threshold', progress_percent=80,
               scored_rows=0, scoring_rows_total=len(selection))
        raw_selection = predict(
            model, selection, provider, 'cuda', batch, gpu_guard=guard,
            on_batch=lambda done, total: score_progress('selecting_final_threshold', 80, done, total))
        check_cancel()
        selection['raw_print'] = raw_selection
        selection['p_print'] = calibrator.predict(raw_selection)
        policy = select_page_policy(selection)
        policy.update(schema='pprint-final-threshold-v1', selection_population='separate threshold-selection source groups',
                      run_id=run_id, development_cohort_id=cohort_id, auxiliary_cohort_id=auxiliary_cohort_id)
        selected = apply_page_policy(selection, policy['threshold'])
        labels = selection.label.to_numpy()
        if policy['threshold'] is not None and (
                int((selected & (labels == 1)).sum()), int((selected & (labels == 0)).sum())) != (policy['tp'], policy['fp']):
            raise RuntimeError('Final policy replay does not match threshold selection')
        selection['decision'] = np.where(selected, 'PRINT_CANDIDATE', 'UNCERTAIN')
        scores_buffer = io.BytesIO()
        selection.to_parquet(scores_buffer, index=False)
        calibration_buffer = io.BytesIO()
        joblib.dump(calibrator, calibration_buffer)
        calibration_report = {
            'groups': evidence['calibration_groups'], 'binary_rows': len(calibration),
            'truth_counts': {str(i): int((calibration.label == i).sum()) for i in (0, 1)},
            'raw_min': float(raw_calibration.min()), 'raw_max': float(raw_calibration.max()),
            'calibrated_min': float(calibrator.y_thresholds_.min()),
            'calibrated_max': float(calibrator.y_thresholds_.max()), 'out_of_bounds': 'clip',
        }
        source_files = ('pprint_trainer.py', 'pprint_threshold.py', 'pprint_final_training.py',
                        'pprint_streaming_provider.py')
        sources = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                   for name in source_files}
        summary = {
            'schema': 'pprint-final-development-v1', 'run_id': run_id, **evidence,
            'status': 'FINAL_DEVELOPMENT_SCORED' if policy['threshold'] is not None else 'FINAL_NO_FEASIBLE_THRESHOLD',
            'epochs': epochs, 'batch': batch, 'channels': list(CHANNELS), 'patch': 33,
            'training_seed': 42, 'training_population': 'all development stable binary samples',
            'checkpoint_replay_exact': True, 'calibration': calibration_report,
            'threshold_selection': policy, 'software': {'python': platform.python_version(),
                'numpy': np.__version__, 'pandas': pd.__version__, 'torch': torch.__version__,
                'scikit_learn': sklearn.__version__, 'opencv': cv2.__version__,
                'joblib': joblib.__version__, 'source_sha256': sources},
            'gold_standard_prefix': GOLD_STANDARD_PREFIX,
            'limitations': ['Threshold precision is selection-biased.',
                            'Source-group names and exact observed-image hashes cannot detect all related or altered scans.',
                            'Gold-standard isolation and independent evaluation have not been verified.',
                            'Full challenger operator replay and promotion gates remain outstanding.'],
        }
        report(stage='publishing_final', phase='publishing_final', progress_percent=95)
        put('model.pt', checkpoint)
        put('calibrator.joblib', calibration_buffer.getvalue())
        put('threshold.json', policy)
        put('history.csv', pd.DataFrame(history).to_csv(index=False).encode())
        put('replay.parquet', replay_buffer.getvalue())
        put('threshold_predictions.parquet', scores_buffer.getvalue())
        put('summary.json', summary)
        check_cancel()
        commit = json.dumps({'schema': 'pprint-final-run-v1', 'run_id': run_id,
                             'files': inventory, 'promotion_authorised': False},
                            sort_keys=True).encode()
        s3.put_object(Bucket=bucket, Key=prefix + 'COMMIT.json', Body=commit, IfNoneMatch='*')
        if cohort.get(s3, bucket, prefix + 'COMMIT.json') != commit:
            raise RuntimeError('Final run commit verification failed')
        return summary
    finally:
        provider.close()


def inspect_run(s3, bucket, run_id):
    if not isinstance(run_id, str) or not cohort.HEX.fullmatch(run_id):
        raise ValueError('Invalid final run ID')
    prefix = FINAL_RUNS + run_id + '/'
    commit = json.loads(cohort.get(s3, bucket, prefix + 'COMMIT.json'))
    if commit.get('schema') != 'pprint-final-run-v1' or commit.get('run_id') != run_id:
        raise ValueError('Invalid final run commit')
    name = 'summary.json'
    if name not in commit.get('files', {}):
        raise ValueError('Final run summary missing')
    summary = json.loads(cohort.get(s3, bucket, prefix + name, commit['files'][name]))
    if summary.get('run_id') != run_id:
        raise ValueError('Final run summary identity mismatch')
    return summary
