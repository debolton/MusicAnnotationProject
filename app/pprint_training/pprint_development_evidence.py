"""Read-only D1/D2/D3/D8/D10 diagnostic evidence. No promotion authority."""
import numpy as np
import pandas as pd

KEYS=['dataset_id','page','y','x']

def gate(status, achieved=None, permitted=None, reason=None):
    return {'status':status,'achieved':achieved,'permitted':permitted,'reason':reason}

def compute(challenger, incumbent, truth, components=None, whole_page_audit=None, replay=None, provenance=None):
    """components: verified KEYS + component_id from authoritative prepared mask.
    whole_page_audit: independently computed per-page outside_mask_drift,
      non_print_regression and changed_not_observed, covering the whole roster.
    No missing evidence can become PASS.
    """
    result={}
    integrity={}
    for name,frame in [('challenger',challenger),('incumbent',incumbent),('truth',truth)]:
        integrity[name+'_unique']=bool(frame is not None and not frame.duplicated(KEYS).any())
    integrity['finite_probability']=bool(np.isfinite(pd.to_numeric(challenger.p_print,errors='coerce')).all())
    integrity['valid_decisions']=bool(challenger.decision.isin(['PRINT_CANDIDATE','ANNOTATION','UNCERTAIN']).all())
    for k in ['schema_valid','no_leakage','hashes_verified']:
        integrity[k]=provenance.get(k) if isinstance(provenance,dict) else None
    integrity['exact_replay']=replay.get('exact_match') if isinstance(replay,dict) else None
    if any(v is False for v in integrity.values()): result['D1']=gate('FAIL',integrity,'all true','Verified integrity check failed')
    elif all(v is True for v in integrity.values()):result['D1']=gate('PASS',integrity,'all true')
    else:result['D1']=gate('PENDING',integrity,'all true','Missing provenance, leakage or replay proof')
    roster=challenger[KEYS].drop_duplicates()
    if whole_page_audit is None:
        result['D2']=gate('PENDING',None,'0 drift','Whole-page corrected outputs and authoritative mask audit not supplied')
    else:
        w=pd.DataFrame(whole_page_audit)
        fields=['outside_mask_drift','non_print_regression','changed_not_observed']
        expected=roster[['dataset_id','page']].drop_duplicates()
        valid=set(KEYS[:2]+fields).issubset(w.columns) and not w.duplicated(KEYS[:2]).any()
        if valid:
            w=expected.merge(w,on=KEYS[:2],how='left',validate='one_to_one')
            valid=not w[fields].isna().any().any()
        if not valid:result['D2']=gate('PENDING',None,'0 drift','Whole-page audit incomplete or invalid')
        else:
            totals={k:int(w[k].sum()) for k in fields}
            result['D2']=gate('FAIL' if any(totals.values()) else 'PASS',totals,'all 0')
    a=challenger[KEYS+['source_group','decision']].merge(incumbent[KEYS+['incumbent_print']],on=KEYS,validate='one_to_one').merge(truth[KEYS+['truth']],on=KEYS,validate='one_to_one')
    a['extra']=a.decision.eq('PRINT_CANDIDATE') & ~a.incumbent_print.astype(bool)
    selected=a[a.extra].copy()
    component_ready=False
    if components is not None:
        c=pd.DataFrame(components)
        if set(KEYS+['component_id']).issubset(c.columns) and not c.duplicated(KEYS).any():
            selected=selected.merge(c[KEYS+['component_id']],on=KEYS,how='left',validate='one_to_one')
            component_ready=not selected.component_id.isna().any() and not (selected.component_id.astype(str)=='0').any()
    catastrophes=[]
    if component_ready:
        for key,g in selected.groupby(KEYS[:2]+['component_id']):
            t=int((g.truth==1).sum());f=int((g.truth==0).sum())
            if f>=50 or (f>=20 and f>t):
                catastrophes.append({'dataset_id':str(key[0]),'page':str(key[1]),'component_id':int(key[2]),'true':t,'false':f,'source_group':str(g.source_group.iloc[0])})
    result['D3']=gate('FAIL' if catastrophes else 'PASS' if component_ready else 'PENDING',{'catastrophes':catastrophes} if component_ready else None,'0 catastrophes',None if component_ready else 'Verified authoritative mask components missing')
    groups=[]
    for name,g in a.groupby('source_group'):
        added=g[g.extra];t=int((added.truth==1).sum());f=int((added.truth==0).sum());n=int(g[KEYS[:2]].drop_duplicates().shape[0]);ratio=f/max(t,1)
        groups.append({'source_group':str(name),'eligible_pages':n,'true':t,'false':f,'ratio':ratio})
    bad=[g for g in groups if g['eligible_pages']>=3 and g['ratio']>.25]
    if catastrophes: bad.extend({'source_group':x['source_group'],'reason':'catastrophic component'} for x in catastrophes)
    result['D8']=gate('FAIL' if bad else 'PENDING' if not component_ready else 'PASS',groups,'ratio <= 0.25, zero catastrophes', 'Qualifying source group ratio exceeds limit' if bad else 'D3 component audit outstanding' if not component_ready else None)
    total=len(a);u=int(a.decision.eq('UNCERTAIN').sum());p=int(a.decision.eq('PRINT_CANDIDATE').sum())
    coverage={'eligible':total,'uncertain':u,'print':p,'uncertain_rate':u/total if total else None,'print_coverage':p/total if total else None}
    result['D10']=gate('PENDING' if not total else 'REVIEW_REQUIRED' if u/total>.95 else 'PASS',coverage,'report coverage; >95% UNCERTAIN requires specification review',None if total else 'No eligible rows')
    return result
