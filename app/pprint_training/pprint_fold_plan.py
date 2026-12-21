"""Deterministic, group-isolated development folds."""
import hashlib,json

def build(stable,mode='logo'):
    counts={str(k):int(v) for k,v in stable.groupby('source_group').size().items()}
    groups=sorted(counts)
    if len(groups)<3:raise ValueError('At least 3 source groups required')
    if mode=='logo':mapping={g:i+1 for i,g in enumerate(groups)}
    elif mode=='grouped10':
        if len(groups)<10:raise ValueError('Ten groups required')
        sizes=[0]*10;mapping={}
        for g in sorted(groups,key=lambda g:(-counts[g],g)):
            i=min(range(10),key=lambda i:(sizes[i],i));mapping[g]=i+1;sizes[i]+=counts[g]
    else:raise ValueError('Unknown fold mode')
    result={'schema':'pprint-fold-plan-v1','mode':mode,'groups':mapping,'folds':len(set(mapping.values()))}
    result['sha256']=hashlib.sha256(json.dumps(result,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return mapping,result
