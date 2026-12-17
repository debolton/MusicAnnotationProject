"""Attach a read-only, fail-closed commissioning decision to the existing paired assessment."""
from .pprint_promotion_gates import evaluate

def attach_gateway(result, challenger):
    # Existing assessment contains aggregate truth but not component IDs, whole-page
    # equivalence, complete uncertainty decisions, or independent lock evidence.
    # Never infer those missing measurements or mark them PASS.
    c=result.get('challenger_only_truth') or {}
    t=c.get('true_print'); f=c.get('false_annotation'); u=c.get('truth_uncertain')
    selected=result.get('challenger_only')
    e={'true_print':t,'false_annotation':f,'selected_pixels':selected,'challenger_only':selected,
       'truth_uncertain_print':u,'eligible_pixels':result.get('eligible_pixels')}
    pages=result.get('page_results') or []
    if pages:
        e['benefiting_pages']=sum(p.get('challenger_only_true',0)>=10 for p in pages)
        e['benefiting_groups']=len({p['source_group'] for p in pages if p.get('challenger_only_true',0)>=10})
    # This is a paired-comparison cohort, NOT authenticated development OOF or
    # untouched independent evidence. Numerical failures are diagnostic only.
    audit=result.get('whole_page_audit')
    if isinstance(audit,list) and audit:
        e['outside_mask_drift']=sum(p['outside_mask_drift']+p['baseline_outside_mask_drift'] for p in audit)
        e['nonprint_drift']=sum(p['nonprint_drift']+p['changed_not_observed'] for p in audit)
        # Frozen-incumbent replay is NOT challenger replay; D1 stays pending.
      # e['replay_exact'] deliberately not populated.
        e['finite_inputs']=bool(challenger.p_print.notna().all())
        e['schema_valid']=bool(challenger.decision.isin(['PRINT_CANDIDATE','ANNOTATION','UNCERTAIN']).all())
        # no_leakage requires authenticated fold-to-training-roster comparison.
      # D1 challenger replay requires a separately verified challenger rerun.
    dev=evaluate(e,'development')
    indep=evaluate({},'independent')
    result['promotion_gateway']={'specification':'observed-print-v1.1',
      'cohort_role':'UNVERIFIED_PAIRED_ASSESSMENT',
      'development':dev,'independent':indep,
      'promotion_authorised':False,
      'limitations':['No authenticated development-OOF cohort designation',
       'No independent locked-cohort evidence',
       'No spatial catastrophic component audit',
       'No whole-page equivalence audit',
       'No page-clustered confidence bounds',
       'No visual audit and baseline dominance record']}
    result['promotion_authorised']=False
    # Enrich only after the original evaluator has built the complete gateway.
    # Count FINAL challenger decisions, including ANNOTATION and UNCERTAIN.
    from .pprint_gate_evidence_v2 import enrich_assessment
    from .pprint_gate_evidence_v2 import _decision_counts
    required = {'dataset_id', 'page', 'decision'}
    if required - set(challenger.columns):
        raise ValueError('Challenger missing final-decision columns')
    class_map = {'PRINT_CANDIDATE': 'PRINT', 'ANNOTATION': 'ANNOTATION', 'UNCERTAIN': 'UNCERTAIN'}
    if not challenger.decision.isin(class_map).all():
        raise ValueError('Unrecognised final challenger decision')
    counts = []
    for (dataset_id, page), frame in challenger.groupby(['dataset_id', 'page'], sort=True):
        values = frame.decision.map(class_map).value_counts()
        counts.append({'dataset_id': str(dataset_id), 'page': str(page),
                       'eligible': int(len(frame)),
                       **{name: int(values.get(name, 0)) for name in ('PRINT', 'ANNOTATION', 'UNCERTAIN')}})
    # Training roster and challenger replay are NOT available here: D1 remains PENDING.
    return enrich_assessment(result, decision_counts=counts, provenance=None)
