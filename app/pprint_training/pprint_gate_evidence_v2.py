"""Read-only BandSync assessment evidence enrichment. No model or threshold changes.

Call enrich_assessment(result, decision_counts=..., provenance=...) after paired scoring
and BEFORE serialising/storing the final assessment response.
The returned dict is a copy. Missing evidence is never interpreted as PASS.
"""
import copy
import hashlib
import json
from collections import defaultdict

CLASSES = ('PRINT', 'ANNOTATION', 'UNCERTAIN')

def _status(gate):
    checks = gate['checks']
    gate['failed_checks'] = [k for k,v in checks.items() if v is False]
    gate['missing_checks'] = [k for k,v in checks.items() if v is None]
    gate['status'] = 'FAIL' if gate['failed_checks'] else ('PENDING' if gate['missing_checks'] else 'PASS')

def _set(gates, gid, values):
    gate = next((g for g in gates if g['id'] == gid), None)
    if gate is None:
        raise ValueError('Gate missing from existing evaluator: ' + gid)
    for k,v in values.items():
        if k not in gate['checks']:
            raise ValueError('Unknown check ' + gid + '.' + k)
        if v is not None and type(v) is not bool:
            raise TypeError('Check must be true, false or null')
        gate['checks'][k] = v
    _status(gate)

def _digest(record):
    value = {k:v for k,v in record.items() if k != 'sha256'}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def _decision_counts(raw, eligible):
    """Accept only complete per-page counts, keyed by (dataset_id, page).
    Each record: dataset_id, page, PRINT, ANNOTATION, UNCERTAIN, eligible.
    These must come from FINAL model decisions, not truth labels.
    """
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw:
        raise ValueError('decision_counts must be nonempty per-page records')
    totals = dict.fromkeys(CLASSES, 0)
    keys = set()
    for row in raw:
        key = (row['dataset_id'], row['page'])
        if key in keys:
            raise ValueError('Duplicate decision-count page')
        keys.add(key)
        vals = [row[c] for c in CLASSES]
        n = row['eligible']
        if any(type(x) is not int or x < 0 for x in vals + [n]) or sum(vals) != n:
            raise ValueError('Incomplete or invalid final decision counts')
        for c in CLASSES:
            totals[c] += row[c]
    if sum(totals.values()) != eligible:
        raise ValueError('Decision counts do not cover all eligible pixels')
    return totals, keys

def _provenance(provenance, pages):
    """D1: require authenticated OOF train/test split evidence, not self-asserted flags.
    Input: verified_fold_records list of dicts with scored dataset_id/page/source_group,
    training_pages list of (dataset_id,page), training_groups list, and verified=True;
    challenger_replay_exact bool from actual challenger rerun, schema_valid and
    finite_inputs bool from full scoring. Records must cover every scored page.
    """
    if not provenance:
        return {'schema_valid': None, 'no_leakage': None, 'finite_inputs': None, 'replay_exact': None}, {'status':'PENDING','reason':'Verified challenger fold roster and replay not supplied'}
    records = provenance.get('verified_fold_records')
    leak = None
    if isinstance(records, list) and records:
        seen = set(); valid = True; overlap = False
        for r in records:
            key = (r.get('dataset_id'), r.get('page'))
            if key in seen or key not in pages or r.get('verified') is not True:
                valid = False
            seen.add(key)
            if key in {tuple(p) for p in r.get('training_pages', [])} or r.get('source_group') in set(r.get('training_groups', [])):
                overlap = True
        if overlap:
            leak = False
        elif valid and seen == pages:
            leak = True
    def flag(k):
        v = provenance.get(k)
        return v if type(v) is bool else None
    return ({'schema_valid':flag('schema_valid'), 'no_leakage':leak,
            'finite_inputs':flag('finite_inputs'), 'replay_exact':flag('challenger_replay_exact')},
           {'status':'PASS' if leak is True else ('FAIL' if leak is False else 'PENDING'), 'verified_pages':len(records or [])})

def enrich_assessment(result, *, decision_counts=None, provenance=None):
    out = copy.deepcopy(result)
    gateway = out['promotion_gateway']
    development = gateway['development']
    gates = development['gates']
    pages = out['page_results']
    keys = {(r['dataset_id'],r['page']) for r in pages}
    if len(keys) != len(pages) or not pages:
        raise ValueError('Page roster absent or duplicated')
    eligible = out['eligible_pixels']
    if type(eligible) is not int or eligible <= 0:
        raise ValueError('Invalid eligible population')
    for r in pages:
        if not r.get('source_group'):
            raise ValueError('Missing source group')
        for k in ('challenger_only_true','challenger_only_false'):
            if type(r[k]) is not int or r[k] < 0:
                raise ValueError('Invalid page truth counts')
    true_total = sum(r['challenger_only_true'] for r in pages)
    false_total = sum(r['challenger_only_false'] for r in pages)
    if true_total != out['challenger_only_truth']['true_print'] or false_total != out['challenger_only_truth']['false_annotation']:
        raise ValueError('Page and pooled truth totals disagree')
    if out['challenger_only'] != true_total + false_total + out['challenger_only_truth']['truth_uncertain']:
        raise ValueError('Selected population and truth partition disagree')

    # D3: 12 total false pixels implies no component can contain >=20 false pixels.
    # For larger populations, require actual authoritative component-level evidence.
    components = out.get('development_audit', {}).get('components')
    if false_total < 20:
        cat = 0
        cat_method = 'global_false_upper_bound_lt_20'
    elif isinstance(components, list) and out.get('development_audit', {}).get('components_complete') is True:
        if sum(c['false_annotation'] for c in components) != false_total:
            raise ValueError('Component false counts do not reconcile')
        cat = sum(c['false_annotation'] >= 50 or (c['false_annotation'] >= 20 and c['false_annotation'] > c['true_print']) for c in components)
        cat_method = 'authoritative_component_audit'
    else:
        cat = None
        cat_method = 'pending_authoritative_component_audit'
    _set(gates, 'D3', {'catastrophic_components_zero': None if cat is None else cat == 0})
    development['metrics']['catastrophic_components'] = cat
    development['metrics']['utility'] = None if cat is None else true_total - 5*false_total - 500*cat

    # D8: every source group with >=3 eligible pages; zero true and zero false -> ratio 0.
    groups = defaultdict(lambda: {'pages':0,'true_print':0,'false_annotation':0})
    for r in pages:
        g = groups[r['source_group']]; g['pages'] += 1
        g['true_print'] += r['challenger_only_true']; g['false_annotation'] += r['challenger_only_false']
    group_rows = []
    for name,g in sorted(groups.items()):
        ratio = g['false_annotation'] / max(g['true_print'],1)
        group_rows.append({'source_group':name,**g,'false_true_ratio':ratio,
                           'qualifies':g['pages']>=3,'ratio_pass':ratio<=.25})
    qualifying = [g for g in group_rows if g['qualifies']]
    bad_ratio = any(not g['ratio_pass'] for g in qualifying)
    _set(gates, 'D8', {'groups_with_ge_3_pages_ratio_le_0_25_and_no_catastrophe':
                       False if bad_ratio else (None if cat is None else cat == 0)})

    # D10: no substitution of truth-uncertain selected pixels for predicted UNCERTAIN.
    counted = _decision_counts(decision_counts, eligible)
    if counted is None:
        counts = None
        _set(gates,'D10',{'uncertain_rate_reported':None,'print_coverage_reported':None,
                          'uncertain_rate_le_0_95_or_review_approved':None})
    else:
        counts, counted_keys = counted
        if counted_keys != keys or counts['PRINT'] != out['challenger_print']:
            raise ValueError('Final decision counts do not match scored page roster/PRINT total')
        uncertainty = counts['UNCERTAIN']/eligible
        _set(gates,'D10',{'uncertain_rate_reported':True,'print_coverage_reported':True,
                          'uncertain_rate_le_0_95_or_review_approved':uncertainty <= .95 or
                          provenance is not None and provenance.get('uncertainty_review_approved') is True})

    d1, provenance_report = _provenance(provenance, keys)
    # Retain independently verified schema/finite checks from the bridge.
    if not provenance:
        prior=next(g for g in gates if g['id']=='D1')['checks']
        for k in ('schema_valid','finite_inputs'):
            if type(prior.get(k)) is bool:d1[k]=prior[k]
    _set(gates,'D1',d1)
    audit = out.setdefault('development_audit',{})
    audit.update({'D1_provenance':provenance_report,
                  'D3_catastrophic_method':cat_method,
                  'D3_catastrophic_components':cat,
                  'D8_source_groups':group_rows,
                  'D10_decision_counts':counts,
                  'D10_uncertain_rate':None if counts is None else counts['UNCERTAIN']/eligible,
                  'D10_print_coverage':None if counts is None else counts['PRINT']/eligible})
    development['run_id'] = out['run_id']
    gateway['independent']['run_id'] = out['run_id']
    development['failed_gates'] = [g['id'] for g in gates if g['status']=='FAIL']
    development['pending_gates'] = [g['id'] for g in gates if g['status']=='PENDING']
    if development['failed_gates']:
        development['status'] = 'FAIL_SAFETY' if any(g['category']=='safety' and g['status']=='FAIL' for g in gates) else 'FAIL_BENEFIT'
    elif development['pending_gates']:
        development['status'] = 'INSUFFICIENT_EVIDENCE'
    else:
        development['status'] = 'PASS_ELIGIBLE_FOR_INDEPENDENT_REVIEW'
    for stage in ('development','independent'):
        rec = gateway[stage]
        if 'sha256' in rec:
            rec['previous_sha256'] = rec.pop('sha256')
        rec['sha256'] = _digest(rec)
    gateway['promotion_authorised'] = False
    out['promotion_authorised'] = False
    # Remove stale claims only for checks positively evidenced in this result.
    missing = out.get('missing_evidence', [])
    if cat is not None:
        missing = [m for m in missing if 'Spatial catastrophic-component audit' not in m]
    if next(g for g in gates if g['id']=='D2')['status']=='PASS':
        missing = [m for m in missing if 'Whole-page outside-mask/non-PRINT equivalence' not in m]
    out['missing_evidence'] = missing
    limitations = gateway.get('limitations', [])
    if cat is not None:
        limitations = [x for x in limitations if x != 'No spatial catastrophic component audit']
    if next(g for g in gates if g['id']=='D2')['status']=='PASS':
        limitations = [x for x in limitations if x != 'No whole-page equivalence audit']
    gateway['limitations'] = limitations
    out['status'] = 'PAIRED_TRUTH_SCORED_GATE_AUDIT_UPDATED'
    return out


def paired_confidence_bounds(result, *, seed=42, resamples=10000):
    """Supplementary paired deltas, clustered separately by page and source group."""
    import numpy as np
    out=copy.deepcopy(result)
    rows=out['page_results']
    if not rows or len({(r['dataset_id'],r['page']) for r in rows})!=len(rows):
        raise ValueError('Missing or duplicate paired pages')
    names=('challenger_only_true','incumbent_only_true','challenger_only_false','incumbent_only_false')
    if any(type(r.get(name)) is not int or r[name]<0 for r in rows for name in names):
        raise ValueError('Invalid paired page counts')
    delta=np.array([[r[names[0]]-r[names[1]],r[names[2]]-r[names[3]]] for r in rows],dtype=np.int64)
    groups=defaultdict(lambda:np.zeros(2,dtype=np.int64))
    for row,values in zip(rows,delta):
        if not row.get('source_group'):raise ValueError('Missing source group')
        groups[row['source_group']]+=values
    def bounds(values):
        if len(values)<2:return None
        rng=np.random.default_rng(seed)
        samples=np.empty((resamples,2),dtype=np.int64)
        for i in range(resamples):
            samples[i]=values[rng.integers(0,len(values),size=len(values))].sum(axis=0)
        lo=np.quantile(samples,.025,axis=0);hi=np.quantile(samples,.975,axis=0)
        return {'incremental_true_print':[float(lo[0]),float(hi[0])],
                'incremental_false_annotation':[float(lo[1]),float(hi[1])]}
    out['release2_diagnostics']['paired_confidence']={
        'method':'percentile_cluster_bootstrap','confidence_level':.95,
        'replicates':resamples,'seed':seed,
        'page_clusters':len(rows),'page':bounds(delta),
        'source_group_clusters':len(groups),'source_group':bounds(np.stack(list(groups.values()))),
        'interpretation':'Development-only; does not remove threshold selection bias'}
    return out


def enrich_confidence_bounds(result, *, seed=42, resamples=10000):
    """Read-only registered whole-page bootstrap; no model inference.

    The supplementary D5 bootstrap uses all challenger-added preserved pixels,
    including truth-uncertain pixels. The registered Wilson gate is unchanged.
    """
    import numpy as np
    out=copy.deepcopy(result)
    rows=out['page_results']
    if not rows or len({(str(r['dataset_id']),str(r['page'])) for r in rows})!=len(rows):
        raise ValueError('Missing or duplicate page results')
    if resamples!=10000:raise ValueError('Registered resample count is 10000')
    t=np.array([r['challenger_only_true'] for r in rows],dtype=np.int64)
    f=np.array([r['challenger_only_false'] for r in rows],dtype=np.int64)
    if (t<0).any() or (f<0).any():raise ValueError('Negative page count')
    if int(t.sum())!=out['challenger_only_truth']['true_print'] or int(f.sum())!=out['challenger_only_truth']['false_annotation']:
        raise ValueError('Pooled/page count mismatch')
    if any(type(r.get('challenger_only')) is not int or r['challenger_only']<0 for r in rows):
        raise ValueError('Missing per-page challenger-only counts')
    selected=np.array([r['challenger_only'] for r in rows],dtype=np.int64)
    if int(selected.sum())!=out['challenger_only'] or np.any(selected<t+f):
        raise ValueError('Selected page counts do not reconcile with scored totals')
    metrics=out['promotion_gateway']['development']['metrics']
    cat=metrics.get('catastrophic_components')
    if cat is None:
        # Component-dependent utility stays pending until component evidence exists.
        return out
    component_counts={(str(r['dataset_id']),str(r['page'])):0 for r in rows}
    components=out.get('development_audit',{}).get('components')
    if components is not None:
        for component in components:
            key=(str(component['dataset_id']),str(component['page']))
            if key not in component_counts:raise ValueError('Component outside scored roster')
            f_count=component['false_annotation'];t_count=component['true_print']
            if f_count>=50 or (f_count>=20 and f_count>t_count):
                component_counts[key]+=1
    if sum(component_counts.values())!=cat:
        raise ValueError('Page catastrophe counts do not reconcile')
    cats=np.array([component_counts[(str(r['dataset_id']),str(r['page']))] for r in rows],dtype=np.int64)
    rng=np.random.default_rng(seed); ratios=[]; utilities=[]; rates=[]; n=len(rows)
    unbounded_ratio=False
    for _ in range(resamples):
        idx=rng.choice(n,size=n,replace=True)
        bt=int(t[idx].sum());bf=int(f[idx].sum())
        if bt==0:
            unbounded_ratio=True
        else:
            ratios.append(bf/bt)
        utilities.append(bt-5*bf-500*int(cats[idx].sum()))
        denominator=int(selected[idx].sum())
        if denominator:rates.append(bf/denominator)
    upper=None if unbounded_ratio else float(np.quantile(ratios,.975))
    lower=float(np.quantile(utilities,.025))
    rate_upper=float(np.quantile(rates,.975)) if len(rates)==resamples else None
    metrics.update({'bootstrap_false_true_95_upper':upper,'bootstrap_utility_95_lower':lower,
                    'bootstrap_false_preservation_95_upper':rate_upper,'bootstrap_resamples':resamples,'bootstrap_seed':seed})
    gates=out['promotion_gateway']['development']['gates']
    _set(gates,'D4',{'bootstrap_upper_le_0_20':None if upper is None else upper<=.20})
    _set(gates,'D6',{'bootstrap_lower_positive':lower>0})
    dev=out['promotion_gateway']['development']
    dev['failed_gates']=[g['id'] for g in gates if g['status']=='FAIL']
    dev['pending_gates']=[g['id'] for g in gates if g['status']=='PENDING']
    if dev['failed_gates']:
        dev['status']='FAIL_SAFETY' if any(g['category']=='safety' and g['status']=='FAIL' for g in gates) else 'FAIL_BENEFIT'
    elif dev['pending_gates']:dev['status']='INSUFFICIENT_EVIDENCE'
    else:dev['status']='PASS_ELIGIBLE_FOR_INDEPENDENT_REVIEW'
    out.setdefault('development_audit',{})['D4_D5_D6_bootstrap']={'method':'page_cluster_bootstrap','replicates':resamples,'confidence_level':.95,
        'seed':seed,'pages':n,'false_true_ratio_upper':upper,'utility_lower':lower,'false_preservation_rate_upper':rate_upper,
        'false_preservation_denominator':'all challenger-added preserved pixels including truth-uncertain'}
    dev['confidence']={'method':'page_cluster_bootstrap','replicates':resamples,'confidence_level':.95,'seed':seed,
        'false_true_ratio_upper':upper,'utility_lower':lower,'false_preservation_rate_upper':rate_upper}
    gateway=out['promotion_gateway']
    if upper is not None and rate_upper is not None:
        gateway['limitations']=[x for x in gateway.get('limitations',[]) if x != 'No page-clustered confidence bounds']
    for stage in ('development','independent'):
        record=out['promotion_gateway'][stage]
        record.pop('sha256',None);record.pop('previous_sha256',None)
        record['sha256']=_digest(record)
    out['promotion_gateway']['promotion_authorised']=False
    out['promotion_authorised']=False
    return out
