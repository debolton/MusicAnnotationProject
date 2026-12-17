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
    return result
