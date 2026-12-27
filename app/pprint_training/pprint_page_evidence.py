"""Read-only whole-page D2 and frozen V8.2f replay evidence."""
import numpy as np
import cv2
from . import pprint_assessment_adaptors as adapters
KEYS=['dataset_id','page','y','x']

def audit_pages(challenger, progress=None):
    if adapters._page_loader is None or adapters._operator is None:
        raise RuntimeError('Frozen assessment adapters must be configured')
    records=[]
    groups=list(challenger.groupby(['dataset_id','page'],sort=True))
    for n,((ds,page),g) in enumerate(groups,1):
        observed,seed=adapters._page_loader(str(ds),str(page))
        observed=np.asarray(observed);seed=np.asarray(seed)
        if observed.dtype!=np.uint8 or observed.ndim!=2 or seed.shape!=observed.shape:
            raise ValueError(f'{ds}/{page}: invalid verified page arrays')
        y=g.y.to_numpy(dtype=int);x=g.x.to_numpy(dtype=int)
        if (y<0).any() or (x<0).any() or (y>=observed.shape[0]).any() or (x>=observed.shape[1]).any():
            raise ValueError(f'{ds}/{page}: invalid challenger coordinates')
        prepared=adapters._operator.run_page(observed,seed,str(page))
        mask=np.asarray(prepared.authoritative_mask,bool)
        if not mask[y,x].all():raise ValueError(f'{ds}/{page}: coordinate outside mask')
        baseline=np.asarray(prepared.corrected)
        if baseline.shape!=observed.shape or baseline.dtype!=observed.dtype:
            raise ValueError(f'{ds}/{page}: invalid incumbent corrected page')
        # Counterfactual challenger wrapper: only PRINT assertions can replace V8.2f bytes.
        out=baseline.copy();print_mask=np.zeros(observed.shape,bool)
        selected=g.decision.eq('PRINT_CANDIDATE').to_numpy()
        print_mask[y[selected],x[selected]]=True
        out[print_mask]=observed[print_mask]
        drift=int(np.count_nonzero(out[~mask]!=observed[~mask]))
        regression=int(np.count_nonzero(out[~print_mask]!=baseline[~print_mask]))
        wrong=int(np.count_nonzero((out!=baseline)&(out!=observed)))
        # Independent second invocation: compare actual frozen corrected arrays, not audit flags.
        replay=adapters._operator.run_page(observed,seed,str(page))
        exact=bool(np.array_equal(replay.corrected,prepared.corrected) and
                   np.array_equal(replay.authoritative_mask,prepared.authoritative_mask))
        records.append({'dataset_id':str(ds),'page':str(page),'outside_mask_drift':drift,
                        'nonprint_drift':regression,'changed_not_observed':wrong,
                        'frozen_operator_replay_exact':exact,'eligible_rows':len(g),
                        'challenger_print':int(selected.sum()),
                        'baseline_outside_mask_drift':int(np.count_nonzero(baseline[~mask]!=observed[~mask]))})
        if progress:progress('AUDITING_WHOLE_PAGES',n,len(groups),str(page))
    return records


def audit_components(challenger, incumbent, truth):
    """Partition added PRINT by connected component of the authoritative mask."""
    if adapters._page_loader is None:
        raise RuntimeError('Frozen assessment adapters must be configured')
    from frozen.v8_9.v8_9_2_operator import prepare_mask
    frame=challenger[KEYS+['decision']].merge(incumbent[KEYS+['incumbent_print']],on=KEYS,validate='one_to_one')
    frame=frame.merge(truth[KEYS+['truth']],on=KEYS,validate='one_to_one')
    if len(frame)!=len(challenger):
        raise ValueError('Incomplete component audit roster')
    records=[]
    for (ds,page),group in frame.groupby(['dataset_id','page'],sort=True):
        observed,seed=adapters._page_loader(str(ds),str(page))
        mask=np.asarray(prepare_mask(seed))
        if mask.shape!=observed.shape:
            raise ValueError(f'{ds}/{page}: mask shape mismatch')
        _,components,_,_=cv2.connectedComponentsWithStats((mask>0).astype(np.uint8),connectivity=8)
        added=group[group.decision.eq('PRINT_CANDIDATE') & ~group.incumbent_print.astype(bool)]
        if added.empty:continue
        y=added.y.to_numpy(dtype=np.int64);x=added.x.to_numpy(dtype=np.int64)
        if (y<0).any() or (x<0).any() or (y>=mask.shape[0]).any() or (x>=mask.shape[1]).any():
            raise ValueError(f'{ds}/{page}: invalid component coordinate')
        ids=components[y,x]
        if (ids==0).any():raise ValueError(f'{ds}/{page}: selected coordinate outside mask')
        for component_id in np.unique(ids):
            labels=added.truth.to_numpy()[ids==component_id]
            records.append({'dataset_id':str(ds),'page':str(page),'component_id':int(component_id),
                            'true_print':int((labels==1).sum()),'false_annotation':int((labels==0).sum()),
                            'truth_uncertain':int((labels==2).sum())})
    return {'components':records,'components_complete':True}
