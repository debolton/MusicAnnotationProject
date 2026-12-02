from __future__ import annotations
import cv2, hashlib, io, json
import numpy as np
from PIL import Image
from huggingface_hub import CommitOperationAdd,HfApi,hf_hub_download
from .config import settings
from .storage import get_bytes,list_keys

def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(v): return json.dumps(v,sort_keys=True,separators=(',',':')).encode()
def image(data,gray=True):
    a=np.asarray(bytearray(data),dtype=np.uint8); mode=cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR; out=cv2.imdecode(a,mode)
    if out is None: raise RuntimeError('Unreadable PNG evidence.')
    return out

def positions(n):
    t=settings.tile_size;s=settings.tile_stride
    if n<=t:return [0]
    p=list(range(0,n-t+1,s))
    if p[-1]!=n-t:p.append(n-t)
    return p

def clean_expand(mask):
    binary=(mask>0).astype(np.uint8)
    n,lab,stats,_=cv2.connectedComponentsWithStats(binary,8); kept=np.zeros_like(binary)
    for i in range(1,n):
        if stats[i,cv2.CC_STAT_AREA]>=settings.min_component_area:kept[lab==i]=255
    d=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(settings.hitl_dilation_size,settings.hitl_dilation_size)); c=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(settings.hitl_closing_size,settings.hitl_closing_size))
    kept=cv2.dilate(kept,d,iterations=settings.hitl_dilation_iterations)
    return cv2.morphologyEx(kept,cv2.MORPH_CLOSE,c)

def label_bytes(mask):
    h,w=mask.shape; contours,_=cv2.findContours((mask>0).astype(np.uint8)*255,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); lines=[]
    for contour in contours:
        if cv2.contourArea(contour)<settings.minimum_contour_area:continue
        epsilon=settings.polygon_epsilon_fraction*cv2.arcLength(contour,True); poly=cv2.approxPolyDP(contour,epsilon,True).reshape(-1,2)
        if len(poly)<3:continue
        coords=[]
        for x,y in poly:coords.extend((max(0,min(1,float(x)/w)),max(0,min(1,float(y)/h))))
        lines.append('0 '+' '.join(f'{v:.6f}' for v in coords))
    return (('\n'.join(lines)+'\n') if lines else '').encode()

def encode_jpg(a):
    ok,b=cv2.imencode('.jpg',a,[cv2.IMWRITE_JPEG_QUALITY,settings.jpeg_quality])
    if not ok:raise RuntimeError('JPEG encoding failed.')
    return b.tobytes()
def encode_png(a):
    ok,b=cv2.imencode('.png',a)
    if not ok:raise RuntimeError('PNG encoding failed.')
    return b.tobytes()

class Ingester:
    prefix='detector_training/objects'
    def __init__(self):
        if not settings.hf_token:raise RuntimeError('HF_TOKEN is not configured.')
        self.api=HfApi(token=settings.hf_token)
    def ledger(self):
        try:return json.loads(open(hf_hub_download(settings.dataset_repo,settings.ledger_path,repo_type='dataset',revision=settings.dataset_revision,token=settings.hf_token)).read())
        except Exception:return {'schema_version':1,'objects':{}}
    def scan(self):
        keys=list_keys(self.prefix); object_ids=sorted({k.split('/')[2] for k in keys if len(k.split('/'))>=4 and k.startswith(self.prefix+'/')}); ledger=self.ledger()['objects']; rows=[]
        for oid in object_ids:
            root=f'{self.prefix}/{oid}'; names={k.rsplit('/',1)[-1] for k in keys if k.startswith(root+'/')}; committed='COMMIT.json' in names; complete={'annotated.png','authoritative_mask.png','metadata.json','COMMIT.json'}<=names
            state='already_ingested' if oid in ledger else ('new' if committed and complete else 'incomplete')
            rows.append({'sample_id':oid,'state':state,'committed':committed,'complete':complete})
        return {'bucket':settings.bucket,'prefix':f'{settings.prefix}/{self.prefix}','counts':{x:sum(r['state']==x for r in rows) for x in ('new','already_ingested','incomplete')},'objects':rows}
    def verify(self,oid):
        root=f'{self.prefix}/{oid}'; raw={n:get_bytes(f'{root}/{n}') for n in ('annotated.png','authoritative_mask.png','metadata.json','COMMIT.json')}; meta=json.loads(raw['metadata.json']); commit=json.loads(raw['COMMIT.json'])
        expected={'annotated.png':raw['annotated.png'],'authoritative_mask.png':raw['authoritative_mask.png'],'metadata.json':raw['metadata.json']}; commit_files={x['name']:x for x in commit.get('files',[])}
        failures=[]
        for name,data in expected.items():
            rec=commit_files.get(name)
            if not rec or rec.get('sha256')!=sha(data) or int(rec.get('bytes',-1))!=len(data):failures.append(f'COMMIT mismatch: {name}')
        if meta.get('schema_version')!=3:failures.append('schema_version is not 3')
        if meta.get('evidence_role')!='DETECTOR_TRAINING_CANDIDATE':failures.append('wrong evidence_role')
        if meta.get('mask_status')!='approved':failures.append('mask is not approved')
        eligibility=meta.get('training_eligibility',{})
        if eligibility.get('detector_training') is not True or eligibility.get('independent_holdout') is not False:failures.append('training eligibility failed')
        if meta.get('authoritative_mask',{}).get('dilation')!=0:failures.append('source mask is not undilated')
        if meta.get('raw_yolo_prediction_is_truth') is not False or meta.get('prepared_dilation2_mask_is_training_label') is not False:failures.append('truth semantics failed')
        ann=meta.get('annotated_image',{}); msk=meta.get('authoritative_mask',{})
        if ann.get('sha256')!=sha(raw['annotated.png']) or int(ann.get('bytes',-1))!=len(raw['annotated.png']):failures.append('annotated metadata mismatch')
        if msk.get('sha256')!=sha(raw['authoritative_mask.png']) or int(msk.get('bytes',-1))!=len(raw['authoritative_mask.png']):failures.append('mask metadata mismatch')
        calc=hashlib.sha256(raw['annotated.png']+raw['authoritative_mask.png']).hexdigest()
        if calc!=oid or meta.get('sample_id')!=oid:failures.append('sample_id mismatch')
        page=image(raw['annotated.png']); mask=image(raw['authoritative_mask.png'])
        if page.shape!=mask.shape:failures.append(f'shape mismatch {page.shape} vs {mask.shape}')
        if failures:raise RuntimeError('; '.join(failures))
        return raw,meta,page,mask
    def preflight(self,ids):
        rows=[]
        for oid in ids:
            try:
                _,_,page,mask=self.verify(oid); train=clean_expand(mask); total=positive=0
                for y in positions(page.shape[0]):
                    for x in positions(page.shape[1]):total+=1;positive+=bool(np.any(train[y:y+settings.tile_size,x:x+settings.tile_size]))
                rows.append({'sample_id':oid,'ok':True,'shape':list(page.shape),'tiles':total,'positive':positive,'negative':total-positive})
            except Exception as e:rows.append({'sample_id':oid,'ok':False,'error':str(e)})
        return {'contract':{'tile_size':settings.tile_size,'tile_stride':settings.tile_stride,'component_min_area':settings.min_component_area,'hitl_expansion':[settings.hitl_dilation_size,settings.hitl_dilation_iterations,settings.hitl_closing_size],'minimum_contour_area':settings.minimum_contour_area,'polygon_epsilon_fraction':settings.polygon_epsilon_fraction,'all_negative_tiles_retained':True},'objects':rows,'ready':bool(rows) and all(x['ok'] for x in rows)}
    def ingest(self,ids):
        ledger=self.ledger();ops=[];results=[]
        for oid in ids:
            if oid in ledger['objects']:continue
            raw,meta,page,source_mask=self.verify(oid);train_mask=clean_expand(source_mask);items=[];root=f'{settings.output_prefix}/{oid}'
            for y in positions(page.shape[0]):
                for x in positions(page.shape[1]):
                    name=f'{oid}_y{y:04d}_x{x:04d}';im=page[y:y+settings.tile_size,x:x+settings.tile_size];mk=train_mask[y:y+settings.tile_size,x:x+settings.tile_size]
                    ib=encode_jpg(im);mb=encode_png(mk);lb=label_bytes(mk);positive=bool(np.any(mk));base=f'{root}/dataset'
                    paths={'image':f'{base}/images/candidates/{name}.jpg','mask':f'{base}/masks/candidates/{name}.png','label':f'{base}/labels/candidates/{name}.txt'}
                    ops.extend([CommitOperationAdd(path_in_repo=paths['image'],path_or_fileobj=ib),CommitOperationAdd(path_in_repo=paths['mask'],path_or_fileobj=mb),CommitOperationAdd(path_in_repo=paths['label'],path_or_fileobj=lb)])
                    items.append({'item_id':name,'x':x,'y':y,'width':im.shape[1],'height':im.shape[0],'positive':positive,'source_group':meta.get('source_group') or oid,'paths':paths,'sha256':{'image':sha(ib),'mask':sha(mb),'label':sha(lb)}})
            manifest={'schema_version':1,'sample_id':oid,'source':{'bucket':settings.bucket,'prefix':f'{settings.prefix}/{self.prefix}/{oid}','annotated_sha256':sha(raw['annotated.png']),'authoritative_mask_sha256':sha(raw['authoritative_mask.png']),'metadata_sha256':sha(raw['metadata.json']),'commit_sha256':sha(raw['COMMIT.json'])},'contract':self.preflight([oid])['contract'],'status':'candidate_tiles_require_tile_level_qa','items':items}
            ops.append(CommitOperationAdd(path_in_repo=f'{root}/ingestion_manifest.json',path_or_fileobj=json.dumps(manifest,indent=2,sort_keys=True).encode()))
            ledger['objects'][oid]={'manifest_path':f'{root}/ingestion_manifest.json','tiles':len(items),'positive':sum(x['positive'] for x in items),'source_group':meta.get('source_group') or oid}
            results.append(ledger['objects'][oid]|{'sample_id':oid})
        if not results:return {'ok':True,'message':'No new objects selected.','objects':[]}
        ops.append(CommitOperationAdd(path_in_repo=settings.ledger_path,path_or_fileobj=json.dumps(ledger,indent=2,sort_keys=True).encode()))
        commit=self.api.create_commit(repo_id=settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision,operations=ops,commit_message=f'ingest {len(results)} detector-training object(s)')
        return {'ok':True,'commit_oid':commit.oid,'objects':results,'operations':len(ops)}
