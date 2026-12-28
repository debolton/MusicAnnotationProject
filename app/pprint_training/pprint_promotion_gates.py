"""BandSync observed-PRINT preregistered commissioning gates v1.1.
Pure evaluation: no model mutations, no promotion side effects.
Input: dict of evidence; output: JSON-serializable decision record.
"""
from __future__ import annotations
import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any

SPEC = 'Observed_Print_Classifier_PreRegistered_Commissioning_Specification_v1.1'
GATES = {
'D1':'Development integrity and replay', 'D2':'Outside-mask and non-PRINT equivalence',
'D3':'Zero catastrophic components', 'D4':'False/true ratio and page-cluster bootstrap',
'D5':'False-preservation rate and Wilson bound', 'D6':'Positive net utility and page-bootstrap lower bound',
'D7':'Minimum meaningful benefit', 'D8':'Source-group stability',
'D9':'Sparse and hard-negative safety', 'D10':'Uncertain and coverage reporting',
'D11':'Beat registered nonlearned baseline without safety regression', 'D12':'Visual review',
'I1':'Independent lock and exact replay', 'I2':'Independent integrity and immutability',
'I3':'Zero catastrophic components', 'I4':'Independent false/true ratio and bootstrap',
'I5':'Independent false-preservation rate and Wilson bound',
'I6':'Independent positive utility and bootstrap', 'I7':'Independent meaningful benefit',
'I8':'Independent source-group stability', 'I9':'Independent sparse and hard-negative safety',
'I10':'Independent uncertainty and annotation rejection',
'I11':'Independent development-ceiling consistency', 'I12':'Independent visual review and supervised signoff'}


def wilson_upper(k: int, n: int, z: float = 1.959963984540054) -> float | None:
    if n <= 0: return None
    p = k/n
    return (p+z*z/(2*n)+z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)


def evaluate(evidence: dict[str, Any], stage: str = 'development') -> dict[str, Any]:
    if stage not in ('development','independent'): raise ValueError('stage must be development or independent')
    prefix = 'D' if stage == 'development' else 'I'
    gates = []
    def gate(num, checks, *, category='safety'):
        missing = [name for name, val in checks.items() if val is None]
        failures = [name for name, val in checks.items() if val is False]
        state = 'FAIL' if failures else ('PENDING' if missing else 'PASS')
        gates.append({'id':f'{prefix}{num}', 'name':GATES[f'{prefix}{num}'],
                      'status':state, 'category':category,
                      'failed_checks':failures, 'missing_checks':missing,
                      'checks':checks})
    def flag(name):
        val=evidence.get(name)
        return val if isinstance(val,bool) else None
    def eq0(name):
        v=evidence.get(name); return (v == 0) if isinstance(v,(int,float)) and not isinstance(v,bool) else None
    def limit(name, op, value):
        v=evidence.get(name)
        if not isinstance(v,(int,float)) or isinstance(v,bool) or not math.isfinite(v): return None
        return {'<=':lambda:v<=value, '>=':lambda:v>=value, '>':lambda:v>value}[op]()
    def all_pages():
        pages=evidence.get('pages')
        return pages if isinstance(pages,list) and pages and all(isinstance(p,dict) for p in pages) else None
    t=evidence.get('true_print'); f=evidence.get('false_annotation'); c=evidence.get('catastrophic_components')
    added=evidence.get('challenger_only')
    valid_counts=all(isinstance(v,int) and not isinstance(v,bool) and v>=0 for v in (t,f))
    ratio=f/t if valid_counts and t>0 else (math.inf if valid_counts and f>0 else None)
    rate=f/added if valid_counts and isinstance(added,int) and added>0 and f<=added else None
    precomponent_utility=t-5*f if valid_counts else None
    utility=t-5*f-500*c if valid_counts and isinstance(c,int) and c>=0 else None
    utility_positive=(utility>0 if utility is not None else (False if precomponent_utility is not None and precomponent_utility<=0 else None))
    # CI evidence must be computed on page-clustered samples with 10,000 resamples.
    ci=evidence.get('confidence',{}) if isinstance(evidence.get('confidence'),dict) else {}
    bootstrap_ok=ci.get('method')=='page_cluster_bootstrap' and ci.get('replicates')==10000 and ci.get('confidence_level')==0.95
    ratio_upper=ci.get('false_true_ratio_upper') if bootstrap_ok else None
    utility_lower=ci.get('utility_lower') if bootstrap_ok else None
    wilson=wilson_upper(f,added) if valid_counts and isinstance(added,int) and added>0 and f<=added else None
    groups=evidence.get('groups')
    group_records=groups if isinstance(groups,list) and groups else None
    group_ok=None
    if group_records is not None:
        group_counts_valid=all(isinstance(g.get('pages'),int) and isinstance(g.get('true_print'),int)
                               and isinstance(g.get('false_annotation'),int)
                               and isinstance(g.get('catastrophic_components'),int)
                               for g in group_records)
        if group_counts_valid:
            group_ok=all(g['pages']<3 or (
                g['catastrophic_components']==0 and
                (g['false_annotation']/g['true_print'] if g['true_print']>0 else
                 (math.inf if g['false_annotation'] else 0))<=.25)
                for g in group_records)
    if stage=='development':
        gate(1,{'schema_valid':flag('schema_valid'),'no_leakage':flag('no_leakage'),'finite_inputs':flag('finite_inputs'),'replay_exact':flag('replay_exact')})
        gate(2,{'outside_mask_drift_zero':eq0('outside_mask_drift'),'nonprint_drift_zero':eq0('nonprint_drift')})
        gate(3,{'catastrophic_components_zero':eq0('catastrophic_components')})
        gate(4,{'ratio_le_0_10':ratio<=.10 if ratio is not None else None,'bootstrap_upper_le_0_20':ratio_upper<=.20 if isinstance(ratio_upper,(int,float)) else None})
        gate(5,{'rate_le_0_005':rate<=.005 if rate is not None else None,'wilson_upper_le_0_01':wilson<=.01 if wilson is not None else None})
        gate(6,{'utility_positive':utility_positive,'bootstrap_lower_positive':utility_lower>0 if isinstance(utility_lower,(int,float)) else None})
        gate(7,{'true_print_ge_500':limit('true_print','>=',500),'benefiting_pages_ge_10':limit('benefiting_pages','>=',10),'benefiting_groups_ge_3':limit('benefiting_groups','>=',3)},category='benefit')
        gate(8,{'groups_with_ge_3_pages_ratio_le_0_25_and_no_catastrophe':group_ok})
        gate(9,{'hard_negative_catastrophes_zero':eq0('hard_negative_catastrophes'),'hard_negative_false_rate_le_0_0025':limit('hard_negative_false_rate','<=',.0025)})
        gate(10,{'uncertain_rate_reported':limit('uncertain_rate','>=',0),'print_coverage_reported':limit('print_coverage','>=',0),'uncertain_rate_le_0_95_or_review_approved':(limit('uncertain_rate','<=',.95) or flag('uncertainty_spec_review_approved')) if limit('uncertain_rate','<=',.95) is not None else None})
        gate(11,{'beats_registered_baseline_utility':flag('beats_nolearned_baseline_utility'),'no_baseline_safety_regression':flag('no_baseline_safety_regression')},category='benefit')
        gate(12,{'catastrophic_candidates_reviewed':flag('catastrophic_candidates_reviewed'),'top_50_false_reviewed':flag('top_50_false_reviewed'),'top_50_beneficial_reviewed':flag('top_50_beneficial_reviewed'),'top_50_uncertain_reviewed':flag('top_50_uncertain_reviewed'),'no_systematic_failure':flag('no_systematic_failure')})
    else:
        gate(1,{'independent_lock_valid':flag('independent_lock_valid'),'exact_replay':flag('replay_exact')})
        gate(2,{'immutable_release':flag('immutable_release'),'zero_integrity_violations':eq0('integrity_violations')})
        gate(3,{'catastrophic_components_zero':eq0('catastrophic_components')})
        gate(4,{'ratio_le_0_10':ratio<=.10 if ratio is not None else None,'bootstrap_upper_le_0_20':ratio_upper<=.20 if isinstance(ratio_upper,(int,float)) else None})
        gate(5,{'rate_le_0_005':rate<=.005 if rate is not None else None,'wilson_upper_le_0_01':wilson<=.01 if wilson is not None else None})
        gate(6,{'utility_positive':utility_positive,'bootstrap_lower_positive':utility_lower>0 if isinstance(utility_lower,(int,float)) else None})
        gate(7,{'true_print_ge_1000':limit('true_print','>=',1000),'benefiting_pages_ge_15':limit('benefiting_pages','>=',15),'benefiting_groups_ge_4':limit('benefiting_groups','>=',4)},category='benefit')
        gate(8,{'group_ratio_and_catastrophe_safety':group_ok,'no_group_negative_utility':flag('no_group_negative_utility'),'no_hidden_concentration':flag('no_hidden_concentration')})
        gate(9,{'hard_negative_catastrophes_zero':eq0('hard_negative_catastrophes'),'hard_negative_false_rate_le_0_0025':limit('hard_negative_false_rate','<=',.0025)})
        gate(10,{'uncertain_rate_reported':limit('uncertain_rate','>=',0),'print_coverage_reported':limit('print_coverage','>=',0),'false_annotation_rejection_ge_0_90':limit('false_annotation_rejection','>=',.90)})
        gate(11,{'within_development_safety_ceilings':flag('within_development_safety_ceilings'),'no_new_failure_mode':flag('no_new_failure_mode')})
        gate(12,{'independent_visual_audit_complete':flag('independent_visual_audit_complete'),'written_supervised_only_signoff':flag('written_supervised_only_signoff')})
    failed=[g for g in gates if g['status']=='FAIL']
    pending=[g for g in gates if g['status']=='PENDING']
    if flag('schema_valid') is False or flag('no_leakage') is False or flag('immutable_release') is False:
        status='INVALID'
    elif any(g['category']=='safety' for g in failed): status='FAIL_SAFETY'
    elif failed: status='FAIL_BENEFIT'
    elif pending: status='INSUFFICIENT_EVIDENCE'
    else: status='PASS_ELIGIBLE_FOR_SUPERVISED_TEST' if stage=='independent' else 'PASS_ELIGIBLE_FOR_INDEPENDENT_VALIDATION'
    record={'schema_version':'bandsync.pprint.gate-decision.v1','specification':SPEC,
            'stage':stage,'run_id':evidence.get('run_id'),'status':status,
            'promotion_authorised':False,'automatic_promotion_supported':False,
            'metrics':{'true_print':t,'false_annotation':f,'challenger_only':added,'false_true_ratio':ratio if ratio!=math.inf else 'Infinity','false_preservation_rate':rate,'wilson_95_upper':wilson,'catastrophic_components':c,'utility':utility,'utility_before_component_penalty':precomponent_utility},
            'gates':gates,'failed_gates':[g['id'] for g in failed],
            'pending_gates':[g['id'] for g in pending],
            'notes':['False-preservation denominator = all challenger-added preserved pixels, including truth-uncertain; not T+F.',
                     'Catastrophe component audit must use >=50 extra false pixels, or >=20 with false/true >1.',
                     'Confidence intervals must be page-clustered (10,000 replicates) with declared 95% method.',
                     'Prerequisite: formal approval of preregistration proposal before treating gates as binding.']}
    payload=json.dumps(record,sort_keys=True,allow_nan=False,separators=(',',':'))
    record['sha256']=hashlib.sha256(payload.encode()).hexdigest()
    return record


def dump_record(record:dict[str,Any])->str:
    return json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)
