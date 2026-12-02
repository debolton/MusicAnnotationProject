from __future__ import annotations
import hashlib, io, json, random, tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
import cv2
import numpy as np
from PIL import Image
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from .config import settings

IMAGE_EXTS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp','.webp'}

def utc(): return datetime.now(timezone.utc).isoformat()
def sha(data:bytes): return hashlib.sha256(data).hexdigest()
def iid(path:str): return hashlib.sha256(path.encode()).hexdigest()[:24]

class ReleaseBuilder:
    def __init__(self):
        if not settings.hf_token: raise RuntimeError('HF_TOKEN is not configured.')
        self.api=HfApi(token=settings.hf_token)

    def _download(self,path,revision=None):
        local=hf_hub_download(settings.dataset_repo,path,repo_type='dataset',revision=revision or settings.dataset_revision,token=settings.hf_token)
        return Path(local).read_bytes()

    def _records(self):
        try:return json.loads(self._download(f'{settings.records_prefix}/records.json'))
        except Exception:return {'items':{}}

    def _tree(self):
        revision=self.api.repo_info(settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision).sha
        paths=[getattr(x,'path','') for x in self.api.list_repo_tree(settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision,recursive=True,expand=False)]
        return revision,[p for p in paths if p]

    @staticmethod
    def _label_candidate(image_path):
        p=PurePosixPath(image_path);parts=list(p.parts)
        if 'images' not in parts:return None
        parts[parts.index('images')]='labels'
        return str(PurePosixPath(*parts).with_suffix('.txt'))

    @staticmethod
    def _valid_image(path):
        low=path.lower()
        return Path(path).suffix.lower() in IMAGE_EXTS and '/images/' in f'/{low}' and 'mask' not in low and 'corrected' not in low

    @staticmethod
    def _mask_to_yolo(mask_bytes):
        with Image.open(io.BytesIO(mask_bytes)) as im:
            mask=np.asarray(im.convert('L'))
        h,w=mask.shape; binary=(mask>0).astype(np.uint8)*255
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        lines=[]
        for contour in contours:
            if cv2.contourArea(contour)<1:continue
            epsilon=max(0.5,0.001*cv2.arcLength(contour,True))
            poly=cv2.approxPolyDP(contour,epsilon,True).reshape(-1,2)
            if len(poly)<3:continue
            coords=[]
            for x,y in poly:
                coords += [max(0,min(1,float(x)/w)),max(0,min(1,float(y)/h))]
            lines.append('0 '+' '.join(f'{v:.6f}' for v in coords))
        return ('\n'.join(lines)+'\n' if lines else '').encode()

    def preflight(self,validation_percent=20):
        revision,paths=self._tree();pathset=set(paths);records=self._records().get('items',{})
        rows=[];excluded={'not_approved':0,'protected':0,'missing_image':0,'missing_annotation':0}
        for image in sorted(p for p in paths if self._valid_image(p)):
            record=records.get(iid(image),{});role=record.get('role','train');status=record.get('status','needs_review')
            if role in {'regression','independent'}:excluded['protected']+=1;continue
            if status!='approved':excluded['not_approved']+=1;continue
            mask=record.get('mask_path');label=record.get('label_path') or self._label_candidate(image)
            if mask not in pathset:mask=None
            if label not in pathset:label=None
            if not mask and not label:excluded['missing_annotation']+=1;continue
            rows.append({'id':iid(image),'image_path':image,'mask_path':mask,'label_path':label,'source_group':record.get('source_group','unclassified')})
        return {'dataset_revision':revision,'eligible':len(rows),'validation_percent':validation_percent,'estimated_train':len(rows)-round(len(rows)*validation_percent/100),'estimated_val':round(len(rows)*validation_percent/100),'excluded':excluded,'ready':len(rows)>=2,'rows':rows}

    def list_releases(self):
        _,paths=self._tree();prefix=settings.releases_prefix.rstrip('/')+'/'
        ids=sorted({p[len(prefix):].split('/')[0] for p in paths if p.startswith(prefix) and '/' in p[len(prefix):]},reverse=True)
        return [{'release_id':x} for x in ids]

    def build(self,release_id,validation_percent,seed,note=''):
        prefix=f'{settings.releases_prefix}/{release_id}'
        existing=self.api.list_repo_files(settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision)
        if any(p==prefix or p.startswith(prefix+'/') for p in existing):raise RuntimeError('Release already exists and is immutable.')
        pf=self.preflight(validation_percent);rows=pf.pop('rows')
        if len(rows)<2:raise RuntimeError('At least two approved annotated items are required.')
        rng=random.Random(seed);rng.shuffle(rows);val_count=max(1,round(len(rows)*validation_percent/100));val_ids={x['id'] for x in rows[:val_count]}
        operations=[];manifest_rows=[]
        for row in rows:
            split='val' if row['id'] in val_ids else 'train';image_bytes=self._download(row['image_path']);ext=Path(row['image_path']).suffix.lower();base=row['id']
            image_dest=f'{prefix}/images/{split}/{base}{ext}'
            if row['mask_path']:label_bytes=self._mask_to_yolo(self._download(row['mask_path']));annotation_source='reviewed_raster_mask'
            else:label_bytes=self._download(row['label_path']);annotation_source='yolo_segmentation_label'
            label_dest=f'{prefix}/labels/{split}/{base}.txt'
            operations += [CommitOperationAdd(path_in_repo=image_dest,path_or_fileobj=image_bytes),CommitOperationAdd(path_in_repo=label_dest,path_or_fileobj=label_bytes)]
            manifest_rows.append({'item_id':row['id'],'split':split,'source_image':row['image_path'],'source_mask':row['mask_path'],'source_label':row['label_path'],'annotation_source':annotation_source,'image_sha256':sha(image_bytes),'label_sha256':sha(label_bytes),'source_group':row['source_group']})
        yaml=(f'path: .\ntrain: images/train\nval: images/val\nnames:\n  0: annotation\n').encode()
        manifest={'release_id':release_id,'created_utc':utc(),'dataset_repo':settings.dataset_repo,'source_revision':pf['dataset_revision'],'validation_percent':validation_percent,'seed':seed,'note':note,'counts':{'total':len(rows),'train':len(rows)-val_count,'val':val_count},'excluded':pf['excluded'],'items':manifest_rows}
        operations += [CommitOperationAdd(path_in_repo=f'{prefix}/dataset.yaml',path_or_fileobj=yaml),CommitOperationAdd(path_in_repo=f'{prefix}/dataset_manifest.json',path_or_fileobj=json.dumps(manifest,indent=2,sort_keys=True).encode())]
        commit=self.api.create_commit(repo_id=settings.dataset_repo,repo_type='dataset',revision=settings.dataset_revision,operations=operations,commit_message=f'dataset release: {release_id}')
        return {'ok':True,'release_id':release_id,'commit_oid':commit.oid,'counts':manifest['counts'],'operation_count':len(operations)}
