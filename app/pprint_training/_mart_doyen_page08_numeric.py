"""Read-only numeric audit for the nine committed Page 08 forensic coordinates."""
import io,json,csv,zipfile
import numpy as np
import cv2
from .mart_doyen_page08_forensics import DATASET,PAGE,ORDER
from .mart_doyen_11channel import read_oof,get_cache,RUN_ID
from .mart_doyen_release3 import source_evidence
COORDINATES=((2651,1064),(2460,2839),(892,4171),(819,4173),(2728,1122),(2768,1069),(2614,1120),(1659,3926),(2703,2841))

def _patch(a,x,y):return np.asarray(a)[y-16:y+17,x-16:x+17]
def _csv(rows):
    if not rows:return ''
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return buf.getvalue()
def run(s3,bucket):
    frame,run_prov=read_oof(s3,bucket,RUN_ID)
    frame=frame[(frame.dataset_id.astype(str)==DATASET)&(frame.page.astype(str)==PAGE)]
    clean,approved,observed,source_prov=source_evidence(s3,bucket,DATASET,PAGE)
    channels,channel_prov=get_cache(s3,bucket,DATASET,PAGE)
    if set(ORDER)!=set(channels):raise ValueError('Unexpected 11-channel contract')
    if any(np.asarray(a).shape!=clean.shape for a in [approved,observed,*channels.values()]):raise ValueError('Image/channel shape mismatch')
    values=[];comparisons=[]
    for idx,(x,y) in enumerate(COORDINATES,1):
        if x<16 or y<16 or x+16>=clean.shape[1] or y+16>=clean.shape[0]:raise ValueError('Patch outside image')
        rows=frame[(frame.x==x)&(frame.y==y)&(frame.label==1)]
        if len(rows)!=1:raise ValueError('OOF coordinate missing/duplicate: '+str((x,y)))
        prediction=float(rows.iloc[0].raw_print)
        am=_patch(approved,x,y)>0; cm=_patch(channels['mask'],x,y)>0
        a=_patch(clean,x,y).astype(np.int16);b=_patch(observed,x,y).astype(np.int16);d=np.abs(a-b)
        comparisons.append(dict(index=idx,x=x,y=y,label=1,raw_print=prediction,approved_mask_center=int(am[16,16]),cnn_mask_center=int(cm[16,16]),approved_nonzero=int(am.sum()),cnn_mask_nonzero=int(cm.sum()),both_nonzero=int((am&cm).sum()),approved_only=int((am&~cm).sum()),cnn_only=int((cm&~am).sum()),xor_pixels=int((am^cm).sum()),mask_agreement_pixels=int((am==cm).sum()),clean_center=int(a[16,16]),observed_center=int(b[16,16]),absolute_difference_center=int(d[16,16]),absolute_difference_mean=float(d.mean()),difference_ge_40_count=int((d>=40).sum()),difference_ge_40_inside_approved=int(((d>=40)&am).sum()),difference_ge_40_outside_approved=int(((d>=40)&~am).sum())))
        for name in ORDER:
            v=_patch(channels[name],x,y)
            if not np.isfinite(v).all():raise ValueError('Nonfinite '+name)
            values.append(dict(index=idx,x=x,y=y,channel=name,dtype=str(v.dtype),center=float(v[16,16]),minimum=float(v.min()),maximum=float(v.max()),mean=float(v.mean()),nonzero=int(np.count_nonzero(v)),total=1089,nonzero_fraction=float(np.count_nonzero(v)/1089),sum=float(np.sum(v,dtype=np.float64))))
    diagnostic={'schema':'mart-doyen-page08-numeric-v1','coordinates':len(COORDINATES),'all_channels_present':True,'all_channel_values_finite':True,'note':'Mask comparison is structural, not proof of identical semantics. Difference threshold 40 is diagnostic; registration differences remain possible. No inference/retraining.'}
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('channel_statistics.csv',_csv(values));z.writestr('mask_and_difference_comparison.csv',_csv(comparisons));z.writestr('summary.json',json.dumps(diagnostic,indent=2));z.writestr('provenance.json',json.dumps({'run':run_prov,'source':source_prov,'channels':channel_prov,'page':PAGE,'dataset_id':DATASET,'coordinates':COORDINATES},indent=2))
    return out.getvalue()
