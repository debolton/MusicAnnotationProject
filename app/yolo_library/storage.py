from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
from typing import Any
import base64, hashlib, io, json, os, tempfile
from PIL import Image
from huggingface_hub import HfApi, hf_hub_download
from .config import settings

IMAGE_EXTS={'.png','.jpg','.jpeg','.tif','.tiff','.bmp','.webp'}
MASK_HINTS=('mask','masks','label','labels','corrected')

def utcnow(): return datetime.now(timezone.utc).isoformat()
def sha256_bytes(value: bytes): return hashlib.sha256(value).hexdigest()
def item_id(path: str): return hashlib.sha256(path.encode()).hexdigest()[:24]

class HFTrainingStore:
    def __init__(self):
        if not settings.repo_id: raise RuntimeError('YOLO_DATASET_REPO is not configured.')
        if not settings.hf_token: raise RuntimeError('HF_TOKEN is not configured.')
        self.api=HfApi(token=settings.hf_token)

    def files(self, revision=None):
        return self.api.list_repo_files(settings.repo_id, repo_type=settings.repo_type, revision=revision or settings.working_revision)

    def revision(self):
        info=self.api.repo_info(settings.repo_id, repo_type=settings.repo_type, revision=settings.working_revision)
        return getattr(info,'sha',None)

    def _download_bytes(self,path,revision=None):
        local=hf_hub_download(settings.repo_id,path,repo_type=settings.repo_type,revision=revision or settings.working_revision,token=settings.hf_token)
        return Path(local).read_bytes()

    def records(self):
        path=f'{settings.records_prefix}/records.json'
        try: return json.loads(self._download_bytes(path).decode())
        except Exception: return {'version':1,'updated_utc':None,'items':{}}

    def _commit_record(self,records,message):
        records['updated_utc']=utcnow()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'records.json'; p.write_text(json.dumps(records,indent=2,sort_keys=True))
            return self.api.upload_file(path_or_fileobj=str(p),path_in_repo=f'{settings.records_prefix}/records.json',repo_id=settings.repo_id,repo_type=settings.repo_type,revision=settings.working_revision,commit_message=message).oid

    def index(self):
        files=self.files(); rec=self.records(); records=rec.get('items',{})
        images=[x for x in files if Path(x).suffix.lower() in IMAGE_EXTS and not any(h in x.lower() for h in MASK_HINTS)]
        masks=[x for x in files if Path(x).suffix.lower() in IMAGE_EXTS and any(h in x.lower() for h in MASK_HINTS)]
        mask_by_stem={Path(x).stem.replace('_mask','').replace('-mask',''):x for x in masks}
        out=[]
        for image in images:
            key=Path(image).stem; iid=item_id(image); r=records.get(iid,{})
            role=r.get('role','train'); status=r.get('status','needs_review')
            out.append({'id':iid,'image_path':image,'mask_path':r.get('mask_path') or mask_by_stem.get(key),'status':status,'role':role,'source_group':r.get('source_group','unclassified'),'issue':r.get('reason','Unreviewed'), 'updated_utc':r.get('updated_utc'), 'protected': role in {'regression','independent'}})
        return {'revision':self.revision(),'items':out}

    def file_bytes(self,path): return self._download_bytes(path)

    def review(self,iid,status,reason,note,expected_revision=None):
        current=self.revision()
        if expected_revision and current!=expected_revision: raise RuntimeError('Repository changed since the page was loaded. Refresh before saving.')
        rec=self.records(); item=rec.setdefault('items',{}).setdefault(iid,{})
        if item.get('role') in {'regression','independent'} and status=='approved': raise RuntimeError('Protected regression/independent evidence cannot be approved into training.')
        item.update(status=status,reason=reason,note=note,updated_utc=utcnow())
        oid=self._commit_record(rec,f'training-library: {status} {iid}')
        return {'ok':True,'commit':oid,'revision':self.revision()}

    def correct_mask(self,iid,payload,reason,note,expected_revision=None):
        current=self.revision()
        if expected_revision and current!=expected_revision: raise RuntimeError('Repository changed since the page was loaded. Refresh before saving.')
        raw=base64.b64decode(payload.split(',')[-1],validate=True)
        Image.open(io.BytesIO(raw)).verify()
        rec=self.records(); item=rec.setdefault('items',{}).setdefault(iid,{})
        path=item.get('mask_path') or f'{settings.records_prefix}/corrected_masks/{iid}.png'
        self.api.upload_file(path_or_fileobj=io.BytesIO(raw),path_in_repo=path,repo_id=settings.repo_id,repo_type=settings.repo_type,revision=settings.working_revision,commit_message=f'training-library: corrected mask {iid}')
        item.update(mask_path=path,status='approved',reason=reason,note=note,mask_sha256=sha256_bytes(raw),updated_utc=utcnow())
        oid=self._commit_record(rec,f'training-library: approve corrected mask {iid}')
        return {'ok':True,'commit':oid,'mask_path':path,'revision':self.revision()}

    def duplicate_scan(self):
        idx=self.index()['items']; groups={}
        for item in idx:
            try: digest=sha256_bytes(self._download_bytes(item['image_path']))
            except Exception: continue
            groups.setdefault(digest,[]).append(item)
        exact=[{'sha256':k,'items':v} for k,v in groups.items() if len(v)>1]
        return {'exact_groups':exact,'near_groups':[], 'note':'Exact SHA-256 scan implemented. Add pHash/dHash only after the image normalisation rule is frozen.'}
