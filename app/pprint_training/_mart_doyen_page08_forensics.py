"""CPU-only Page 08 forensic contact sheets. Read-only, source-verified."""
import io,json,csv,zipfile,hashlib
import numpy as np
import cv2
from .mart_doyen_11channel import read_oof,get_cache,RUN_ID
from .mart_doyen_release3 import source_evidence
DATASET='40ba7e10aa5665b0e9cdcdd959ce6c5cf93ec81712454c0967007fce8c711019'
PAGE='Doyen parts A4_Page_08'
ORDER=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')

def patch(a,y,x,size=33):
    r=size//2
    return cv2.copyMakeBorder(a,r,r,r,r,cv2.BORDER_CONSTANT,value=0)[y:y+size,x:x+size]

def png(a):
    ok,buf=cv2.imencode('.png',a)
    if not ok:raise ValueError('PNG encoding failed')
    return buf.tobytes()

def forensic_zip(s3,bucket,max_examples=20):
    if not 1<=max_examples<=60:raise ValueError('max_examples outside 1..60')
    oof,op=read_oof(s3,bucket,RUN_ID)
    rows=oof[(oof.dataset_id.astype(str)==DATASET)&(oof.page.astype(str)==PAGE)&(oof.label==1)].copy()
    if rows.empty:raise ValueError('No committed definite-PRINT OOF rows for Doyen Page 08')
    clean,mask,observed,sp=source_evidence(s3,bucket,DATASET,PAGE)
    channels,cp=get_cache(s3,bucket,DATASET,PAGE)
    if any(np.asarray(a).shape!=clean.shape for a in [mask,observed,*channels.values()]):raise ValueError('Source/channel shape mismatch')
    rows=rows[(rows.y>=16)&(rows.y<clean.shape[0]-16)&(rows.x>=16)&(rows.x<clean.shape[1]-16)]
    rows=rows[rows.raw_print.astype(float)<0.5].sort_values(['raw_print','y','x'])
    selected=[]
    for row in rows.itertuples():
        y,x=int(row.y),int(row.x)
        if all((x-a)**2+(y-b)**2>=66**2 for a,b in selected):selected.append((x,y))
        if len(selected)==max_examples:break
    if not selected:raise ValueError('No spatially separated eligible failures')
    report=[];output=io.BytesIO()
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for i,(x,y) in enumerate(selected,1):
            rec=rows[(rows.x==x)&(rows.y==y)].iloc[0]
            delta=cv2.absdiff(observed,clean)
            arrays={'clean':clean,'observed':observed,'approved_mask':mask,'absolute_difference':delta,**channels}
            # No image interpolation: 33x33 native input pixels, magnified with nearest-neighbour.
            tiles=[]
            for name in ('clean','observed','approved_mask','absolute_difference',*ORDER):
                a=patch(np.asarray(arrays[name]),y,x)
                if a.dtype!=np.uint8:
                    finite=np.asarray(a,dtype=np.float32)
                    if not np.isfinite(finite).all():raise ValueError('Nonfinite channel '+name)
                    lo,hi=float(finite.min()),float(finite.max())
                    a=np.uint8(np.round(np.clip((finite-lo)*255/(hi-lo),0,255))) if hi>lo else np.zeros(a.shape,np.uint8)
                a=cv2.resize(a,(198,198),interpolation=cv2.INTER_NEAREST)
                a=cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)
                cv2.putText(a,name,(3,14),cv2.FONT_HERSHEY_SIMPLEX,.34,(0,0,255),1,cv2.LINE_AA)
                tiles.append(a)
            while len(tiles)%4:tiles.append(np.full_like(tiles[0],255))
            sheet=np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,len(tiles),4)])
            z.writestr('examples/example_%02d.png'%i,png(sheet))
            report.append({'index':i,'x':x,'y':y,'label':1,'raw_print':float(rec.raw_print),'mask_255':bool(mask[y,x]==255),'difference':int(delta[y,x]),'ambiguous_active':bool(channels['ambiguous'][y,x]>0)})
        z.writestr('samples.csv',_csv(report))
        z.writestr('provenance.json',json.dumps({'run':op,'dataset_id':DATASET,'page':PAGE,'source':sp,'channels':cp,'patch_size':33,'selection':'lowest raw PRINT probabilities, >=66px apart','count':len(report),'notes':'channel visualisations rescaled individually for display only; original numeric values retained in committed NPZ; no semantic annotation claim'},indent=2))
    return output.getvalue()

def _csv(rows):
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return b.getvalue()
