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


def _final_gate_audit(result, rows, summary, whole_page, components):
    from .pprint_promotion_gates import evaluate, wilson_upper

    totals = result['challenger_only_truth']
    true_print = totals['true_print']
    false_annotation = totals['false_annotation']
    uncertain = totals['truth_uncertain']
    selected = result['challenger_only']
    eligible = result['eligible_pixels']
    page_results = result['page_results']

    component_rows = components['components']
    catastrophe = lambda row: row['false_annotation'] >= 50 or (
        row['false_annotation'] >= 20 and row['false_annotation'] > row['true_print'])
    catastrophic_components = sum(catastrophe(row) for row in component_rows)
    if components.get('components_complete') is not True:
        catastrophic_components = None

    by_page_components = {}
    for component in component_rows:
        key = (str(component['dataset_id']), str(component['page']))
        by_page_components[key] = by_page_components.get(key, 0) + int(catastrophe(component))
    audit_by_page = {(str(row['dataset_id']), str(row['page'])): row for row in whole_page}
    pages = []
    for page in page_results:
        key = (str(page['dataset_id']), str(page['page']))
        pages.append({
            **page,
            'challenger_only': int(page['challenger_only']),
            'catastrophic_components': (
                by_page_components.get(key, 0) if catastrophic_components is not None else None),
            **{name: audit_by_page.get(key, {}).get(name) for name in (
                'outside_mask_drift', 'nonprint_drift', 'changed_not_observed',
                'frozen_operator_replay_exact')},
        })

    groups = {}
    for page in pages:
        group = groups.setdefault(page['source_group'], {
            'pages': 0, 'true_print': 0, 'false_annotation': 0,
            'catastrophic_components': 0, 'utility': 0,
        })
        group['pages'] += 1
        group['true_print'] += page['challenger_only_true']
        group['false_annotation'] += page['challenger_only_false']
        if page['catastrophic_components'] is None:
            group['catastrophic_components'] = None
        elif group['catastrophic_components'] is not None:
            group['catastrophic_components'] += page['catastrophic_components']
    group_rows = [{'source_group': name, **values} for name, values in sorted(groups.items())]

    page_true = np.asarray([page['challenger_only_true'] for page in pages], dtype=np.int64)
    page_false = np.asarray([page['challenger_only_false'] for page in pages], dtype=np.int64)
    page_selected = np.asarray([page['challenger_only'] for page in pages], dtype=np.int64)
    page_catastrophe = np.asarray([
        page['catastrophic_components'] if page['catastrophic_components'] is not None else 0
        for page in pages
    ], dtype=np.int64)
    if len(pages) != len(page_results) or int(page_true.sum()) != true_print or int(page_false.sum()) != false_annotation:
        raise ValueError('Final gate page evidence does not reconcile')
    rng = np.random.default_rng(42)
    ratios, utilities, preservation_rates = [], [], []
    unbounded_ratio = False
    for _ in range(10_000):
        indexes = rng.integers(0, len(pages), size=len(pages))
        sample_true = int(page_true[indexes].sum())
        sample_false = int(page_false[indexes].sum())
        if sample_true == 0:
            unbounded_ratio = True
        else:
            ratios.append(sample_false / sample_true)
        utilities.append(sample_true - 5 * sample_false - 500 * int(page_catastrophe[indexes].sum()))
        denominator = int(page_selected[indexes].sum())
        if denominator:
            preservation_rates.append(sample_false / denominator)
    ratio_upper = None if unbounded_ratio or not ratios else float(np.quantile(ratios, .975))
    utility_lower = float(np.quantile(utilities, .025)) if catastrophic_components is not None else None
    preservation_upper = (float(np.quantile(preservation_rates, .975))
                          if len(preservation_rates) == 10_000 else None)
    ratio = false_annotation / true_print if true_print else ('Infinity' if false_annotation else None)
    rate = false_annotation / selected if selected else None
    wilson = wilson_upper(false_annotation, selected)

    audited = bool(whole_page) and len(whole_page) == len(pages)
    outside_mask_drift = sum(int(row['outside_mask_drift']) for row in whole_page) if audited else None
    nonprint_drift = sum(int(row['nonprint_drift']) + int(row['changed_not_observed'])
                         for row in whole_page) if audited else None
    d2 = {
        'outside_mask_drift_zero': outside_mask_drift == 0 if audited else None,
        'nonprint_drift_zero': nonprint_drift == 0 if audited else None,
    }
    decisions = rows.decision.value_counts()
    uncertain_rate = int(decisions.get('UNCERTAIN', 0)) / eligible
    evidence = {
        'run_id': result['run_id'],
        'schema_valid': True,
        'no_leakage': True,
        'finite_inputs': bool(np.isfinite(rows.p_print.to_numpy(dtype=float)).all()),
        'replay_exact': summary.get('checkpoint_replay_exact') is True,
        'outside_mask_drift': outside_mask_drift,
        'nonprint_drift': nonprint_drift,
        'true_print': true_print,
        'false_annotation': false_annotation,
        'challenger_only': selected,
        'catastrophic_components': catastrophic_components,
        'confidence': {
            'method': 'page_cluster_bootstrap', 'replicates': 10_000,
            'confidence_level': .95, 'false_true_ratio_upper': ratio_upper,
            'utility_lower': utility_lower,
        },
        'benefiting_pages': sum(page['challenger_only_true'] >= 10 for page in pages),
        'benefiting_groups': len({page['source_group'] for page in pages if page['challenger_only_true'] >= 10}),
        'groups': [{
            **group,
            'utility': (
                group['true_print'] - 5 * group['false_annotation'] - 500 * group['catastrophic_components']
                if group['catastrophic_components'] is not None else None),
        } for group in group_rows],
        'hard_negative_catastrophes': None,
        'hard_negative_false_rate': None,
        'uncertain_rate': uncertain_rate,
        'print_coverage': int(decisions.get('PRINT_CANDIDATE', 0)) / eligible,
        'beats_nolearned_baseline_utility': None,
        'no_baseline_safety_regression': None,
        'catastrophic_candidates_reviewed': None,
        'top_50_false_reviewed': None,
        'top_50_beneficial_reviewed': None,
        'top_50_uncertain_reviewed': None,
        'no_systematic_failure': None,
    }
    truth_counts = result['release2_diagnostics'].get('truth_counts', {})
    binary_annotation_total = int(truth_counts.get('0', 0))
    independent_evidence = {
        'run_id': result['run_id'],
        'independent_lock_valid': None,
        'replay_exact': None,
        'immutable_release': None,
        'integrity_violations': 0,
        'true_print': true_print,
        'false_annotation': false_annotation,
        'challenger_only': selected,
        'catastrophic_components': catastrophic_components,
        'confidence': evidence['confidence'],
        'benefiting_pages': evidence['benefiting_pages'],
        'benefiting_groups': evidence['benefiting_groups'],
        'groups': evidence['groups'],
        'hard_negative_catastrophes': None,
        'hard_negative_false_rate': None,
        'uncertain_rate': uncertain_rate,
        'print_coverage': evidence['print_coverage'],
        'false_annotation_rejection': (
            1 - false_annotation / binary_annotation_total if binary_annotation_total else None),
        'within_development_safety_ceilings': None,
        'no_new_failure_mode': None,
        'no_group_negative_utility': (
            all(group['utility'] >= 0 for group in evidence['groups'])
            if catastrophic_components is not None and evidence['groups'] else None),
        'no_hidden_concentration': None,
        'independent_visual_audit_complete': None,
        'written_supervised_only_signoff': None,
    }
    gateway = {
        'specification': 'observed-print-v1.1',
        'cohort_role': 'SEPARATE_DEVELOPMENT_EVALUATION',
        'development': evaluate(evidence, 'development'),
        'independent': evaluate({}, 'independent'),
        'independent_diagnostic': evaluate(independent_evidence, 'independent'),
        'independent_evidence_status': 'NOT_TESTED',
        'independent_diagnostic_status': 'PROVISIONAL_NOT_AUTHENTICATED',
        'promotion_authorised': False,
        'limitations': [
            'Development-cohort scores cannot satisfy independent I-series gates.',
            'Provisional I-series diagnostics are conditional on an unverified independence claim and do not satisfy independent gates.',
            'Final model evaluation is not source-group-held-out OOF evidence; D1 no-leakage here means strict evaluation-role separation.',
            'CPU replay is checked against the saved exact training replay within tolerance; it is not an exact CPU/GPU bitwise replay.',
            'Hard-negative review, registered nonlearned baseline, and human visual review are not supplied by this assessment.',
        ],
    }
    gateway['independent']['run_id'] = result['run_id']
    gateway['independent_diagnostic']['run_id'] = result['run_id']
    gateway['independent_diagnostic']['cohort_role'] = 'CLAIMED_BUT_UNVERIFIED'
    gateway['independent_diagnostic']['status'] = 'PROVISIONAL_NOT_AUTHENTICATED'
    gates = gateway['development']['gates']
    from .pprint_gate_evidence_v2 import _set
    _set(gates, 'D2', d2)
    _set(gates, 'D3', {'catastrophic_components_zero':
                       None if catastrophic_components is None else catastrophic_components == 0})
    _set(gates, 'D4', {'bootstrap_upper_le_0_20':
                       None if ratio_upper is None else ratio_upper <= .20})
    _set(gates, 'D5', {'rate_le_0_005': None if rate is None else rate <= .005,
                       'wilson_upper_le_0_01': None if wilson is None else wilson <= .01})
    _set(gates, 'D6', {'bootstrap_lower_positive':
                       None if utility_lower is None else utility_lower > 0})
    _set(gates, 'D8', {'groups_with_ge_3_pages_ratio_le_0_25_and_no_catastrophe':
                       (all((group['false_annotation'] / max(group['true_print'], 1) <= .25
                             and group['catastrophic_components'] == 0)
                            for group in group_rows if group['pages'] >= 3)
                        if catastrophic_components is not None and group_rows else None)})
    _set(gates, 'D10', {
        'uncertain_rate_reported': True,
        'print_coverage_reported': True,
        'uncertain_rate_le_0_95_or_review_approved': uncertain_rate <= .95,
    })
    gateway['development']['metrics'].update({
        'false_true_ratio': ratio,
        'false_preservation_rate': rate,
        'wilson_95_upper': wilson,
        'bootstrap_false_true_95_upper': ratio_upper,
        'bootstrap_utility_95_lower': utility_lower,
        'bootstrap_false_preservation_95_upper': preservation_upper,
        'bootstrap_resamples': 10_000,
        'bootstrap_seed': 42,
        'catastrophic_components': catastrophic_components,
        'benefiting_pages': evidence['benefiting_pages'],
        'benefiting_groups': evidence['benefiting_groups'],
    })
    gateway['independent_diagnostic']['metrics'].update({
        'false_true_ratio': ratio,
        'false_preservation_rate': rate,
        'wilson_95_upper': wilson,
        'bootstrap_false_true_95_upper': ratio_upper,
        'bootstrap_utility_95_lower': utility_lower,
        'bootstrap_resamples': 10_000,
        'bootstrap_seed': 42,
        'catastrophic_components': catastrophic_components,
        'benefiting_pages': evidence['benefiting_pages'],
        'benefiting_groups': evidence['benefiting_groups'],
        'false_annotation_rejection': independent_evidence['false_annotation_rejection'],
        'uncertain_rate': uncertain_rate,
        'print_coverage': evidence['print_coverage'],
    })
    for record in (gateway['development'], gateway['independent'], gateway['independent_diagnostic']):
        record['failed_gates'] = [gate['id'] for gate in record['gates'] if gate['status'] == 'FAIL']
        record['pending_gates'] = [gate['id'] for gate in record['gates'] if gate['status'] == 'PENDING']
        if record is not gateway['independent_diagnostic']:
            record['status'] = ('FAIL_SAFETY' if any(gate['category'] == 'safety' and gate['status'] == 'FAIL'
                                                    for gate in record['gates']) else
                                'FAIL_BENEFIT' if record['failed_gates'] else
                                'INSUFFICIENT_EVIDENCE' if record['pending_gates'] else
                                'PASS_ELIGIBLE_FOR_INDEPENDENT_VALIDATION' if record['stage'] == 'development' else
                                'PASS_ELIGIBLE_FOR_SUPERVISED_TEST')
        record.pop('sha256', None)
        record['sha256'] = hashlib.sha256(json.dumps(
            record, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
    result['promotion_gateway'] = gateway
    result['development_audit'] = {
        'D2_whole_page': whole_page,
        'D3_components': components,
        'D4_D5_D6_bootstrap': {
            'method': 'page_cluster_bootstrap', 'replicates': 10_000,
            'confidence_level': .95, 'seed': 42,
            'false_true_ratio_upper': ratio_upper, 'utility_lower': utility_lower,
            'false_preservation_rate_upper': preservation_upper,
            'false_preservation_denominator': 'all challenger-added preserved pixels including truth-uncertain',
        },
        'D8_source_groups': group_rows,
        'D10_uncertain_rate': uncertain_rate,
        'D10_print_coverage': evidence['print_coverage'],
    }
    missing = []
    if catastrophic_components is None:
        missing.append('Spatial catastrophic-component audit')
    if not audited or any(gate['id'] == 'D2' and gate['status'] != 'PASS'
                          for gate in gateway['development']['gates']):
        missing.append('Whole-page outside-mask/non-PRINT equivalence')
    missing.extend([
        'Hard-negative safety evidence (D9)',
        'Registered nonlearned baseline comparison (D11)',
        'Visual audit and supervised signoff (D12/I12)',
        'Locked independent-cohort validation (I1-I12)',
    ])
    result['missing_evidence'] = missing
    result['page_results'] = pages
    result['promotion_authorised'] = False
    return result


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
    dev_uses = dev.get('source_group_intended_uses', {})
    aux_uses = aux.get('source_group_intended_uses', {})
    evaluation_uses = evaluation.get('source_group_intended_uses', {})
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Evaluation, training and auxiliary source groups must not overlap')
    if any(dev_uses.get(group) not in cohorts.TRAINING_USES for group in groups[0]):
        raise ValueError('Training cohort contains a source not designated for model training')
    if any(evaluation_uses.get(group) != 'pprint_comparison' for group in groups[2]):
        raise ValueError('Evaluation sources must be designated for P-print incumbent comparison')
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
    if (any(aux_uses.get(group) != 'pprint_calibration' for group in calibration)
            or any(aux_uses.get(group) != 'pprint_threshold' for group in selection)):
        raise ValueError('Auxiliary sources do not match their calibration/threshold designations')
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
    report('AUDITING_WHOLE_PAGES')
    from .pprint_page_evidence import audit_pages, audit_components
    whole_page = audit_pages(rows, lambda stage, done, total, page:
                             report(stage, done, total, page))
    components = audit_components(rows, incumbent, truth)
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
    result = _final_gate_audit(result, rows, summary, whole_page, components)
    return result
