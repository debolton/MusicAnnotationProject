"""Lossless content-addressed page-channel cache; no persisted patches."""
import hashlib,io,json,os,tempfile,time
from pathlib import Path
import numpy as np
REPO=os.getenv('PPRINT_CACHE_REPO','debolton/MusicAnnotationProject-p_print')
ROOT=Path(os.getenv('PPRINT_CACHE_DIR','/tmp/pprint_channel_cache_v3'))
CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
VERSION='page_channels/v3'
def digest(data):return hashlib.sha256(data).hexdigest()
def identity(arrays):
 h=hashlib.sha256(VERSION.encode())
 for k in CHANNELS:
  a=np.ascontiguousarray(arrays[k]);h.update(k.encode());h.update(a.dtype.str.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
 return h.hexdigest()
def load_page(arrays,upload=False,token=None,s3=None,bucket=None):
 key=identity(arrays);folder=ROOT/key[:2];folder.mkdir(parents=True,exist_ok=True)
 path=folder/(key+'.npz');manifest=folder/(key+'.json');remote=f'{VERSION}/{key[:2]}/{key}'
 token=token or os.getenv('HF_TOKEN')
 def validate():
  m=json.loads(manifest.read_text())
  if m['identity']!=key or m['sha256']!=digest(path.read_bytes()):raise RuntimeError('V3 checksum mismatch')
  with np.load(path,allow_pickle=False) as z:
   if tuple(z.files)!=CHANNELS:raise RuntimeError('V3 channel order mismatch')
   loaded={k:z[k] for k in CHANNELS}
  for k in CHANNELS:
   if not np.array_equal(loaded[k],arrays[k]) or loaded[k].dtype!=arrays[k].dtype:raise RuntimeError('V3 exact array equivalence failed: '+k)
  return loaded
 status='local_hit'
 if not (path.exists() and manifest.exists()):
  status='built'
  if token and not (s3 is not None and bucket):
   from huggingface_hub import hf_hub_download
   from huggingface_hub.utils import EntryNotFoundError
   try:
    for ext,dest in (('.npz',path),('.json',manifest)):
     src=hf_hub_download(repo_id=REPO,repo_type='dataset',filename=remote+ext,token=token)
     dest.write_bytes(Path(src).read_bytes())
    status='remote_hit'
   except EntryNotFoundError:
    path.unlink(missing_ok=True);manifest.unlink(missing_ok=True)
  if status=='built':
   with tempfile.NamedTemporaryFile(dir=folder,suffix='.npz',delete=False) as f:
    tmp=Path(f.name);np.savez_compressed(f,**{k:arrays[k] for k in CHANNELS})
   tmp.replace(path)
   manifest.write_text(json.dumps({'identity':key,'sha256':digest(path.read_bytes()),'version':VERSION,'channels':CHANNELS},sort_keys=True))
 loaded=validate()
 if upload:
  if s3 is None or not bucket:
   raise RuntimeError('S3 client and bucket required for verified V3 publication')
  remote_key='music_annotation_evidence/v89_p_print/page_channels/v3/'+key[:2]+'/'+key+'.npz'
  meta_key=remote_key+'.json'
  content=path.read_bytes();checksum=digest(content)
  metadata={'identity':key,'sha256':checksum,'version':VERSION,'channels':list(CHANNELS),'bytes':len(content)}
  try:
   existing=s3.get_object(Bucket=bucket,Key=meta_key)['Body'].read()
   old=json.loads(existing)
   if old!=metadata:raise RuntimeError('Existing V3 object metadata conflicts with local evidence')
   saved=s3.get_object(Bucket=bucket,Key=remote_key)['Body'].read()
   if digest(saved)!=checksum:raise RuntimeError('Existing V3 archive hash mismatch')
  except Exception as e:
   code=getattr(e,'response',{}).get('Error',{}).get('Code')
   if code not in ('NoSuchKey','404','NotFound'):raise
   # Content-addressed object; metadata is written only after archive verification.
   for attempt in range(4):
    try:
     s3.put_object(Bucket=bucket,Key=remote_key,Body=content,ContentType='application/octet-stream')
     saved=s3.get_object(Bucket=bucket,Key=remote_key)['Body'].read()
     if digest(saved)!=checksum:raise RuntimeError('V3 remote SHA-256 mismatch')
     s3.put_object(Bucket=bucket,Key=meta_key,Body=json.dumps(metadata,sort_keys=True).encode(),ContentType='application/json')
     break
    except Exception:
     if attempt==3:raise
     time.sleep(min(8,2**attempt))
 return loaded,status,path.stat().st_size
class ChannelProvider:
 def __init__(self,original,stable,eligible,progress=None,cancel=None,upload=False):
  self.pages={};self.progress=progress
  keys=set()
  for frame in (stable,eligible):keys.update((str(ds),str(pg)) for ds,pg in zip(frame.dataset_id,frame.page))
  for ds,page in sorted(keys):
   if cancel and cancel():raise RuntimeError('V3 staging cancelled')
   arrays,status,size=load_page(original(ds,page),upload=upload)
   self.pages[(ds,page)]=arrays
   if progress:progress(status,1,size)
 def __call__(self,ds,page):return self.pages[(str(ds),str(page))]
