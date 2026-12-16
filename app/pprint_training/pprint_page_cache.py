"""CPU-only deterministic page/coordinate shard cache for P_PRINT.

Build once before GPU training, reuse in every fold and epoch. Immutable source
arrays and exact sorted centre coordinates define a shard. Never stores labels.
"""
import hashlib, json, os, tempfile, threading
from pathlib import Path
import numpy as np

REPO=os.getenv('PPRINT_CACHE_REPO','debolton/MusicAnnotationProject-p_print')
ROOT=Path(os.getenv('PPRINT_CACHE_DIR','/tmp/pprint_page_shards'))
VERSION='pprint-page-shard-v2'
CHANNELS=('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')
SHARD=1024

def sha(data):return hashlib.sha256(data).hexdigest()
def source_hash(arrays):
 h=hashlib.sha256(VERSION.encode())
 for k in CHANNELS:
  a=np.ascontiguousarray(arrays[k]);h.update(k.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(memoryview(a).cast('B'))
 return h.hexdigest()

def _remote(key):return f'patch_cache/{VERSION}/{key[:2]}/{key}'

def _fetch(key,path,meta,token):
 from huggingface_hub import hf_hub_download
 from huggingface_hub.utils import EntryNotFoundError
 for ext,target in (('.npy',path),('.json',meta)):
  try:remote=hf_hub_download(repo_id=REPO,repo_type='dataset',filename=_remote(key)+ext,token=token)
  except EntryNotFoundError:
   path.unlink(missing_ok=True);meta.unlink(missing_ok=True);return False
  target.write_bytes(Path(remote).read_bytes())
 return True

def _validate(key,path,meta,n):
 m=json.loads(meta.read_text());data=path.read_bytes()
 if m.get('key')!=key or m.get('sha256')!=sha(data):raise RuntimeError('P_PRINT cache checksum mismatch')
 a=np.load(path,mmap_mode='r',allow_pickle=False)
 if a.shape!=(n,11,33,33) or a.dtype!=np.float32:raise RuntimeError('P_PRINT cache schema mismatch')
 return a

def _store(key,path,meta,arrays,ys,xs,extract):
 data=extract(arrays,ys,xs)
 if hasattr(data,'detach'):data=data.detach().cpu().numpy()
 data=np.asarray(data,dtype=np.float32)
 if data.shape!=(len(ys),11,33,33) or not np.isfinite(data).all():raise RuntimeError('Invalid generated P_PRINT patches')
 with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.npy',delete=False) as f:
  tmp=Path(f.name);np.save(f,data,allow_pickle=False)
 digest=sha(tmp.read_bytes());tmp.replace(path)
 meta.write_text(json.dumps({'key':key,'sha256':digest,'shape':list(data.shape),'channels':CHANNELS,'version':VERSION},sort_keys=True))
 # Mandatory exact canonical equivalence before publication.
 if not np.array_equal(np.asarray(_validate(key,path,meta,len(ys))),data):raise RuntimeError('P_PRINT tensor equivalence failed')

def _upload(key,path,meta,token):
 from huggingface_hub import HfApi
 api=HfApi(token=token)
 # One atomic commit, not two independently visible files.
 from huggingface_hub import CommitOperationAdd
 api.create_commit(repo_id=REPO,repo_type='dataset',commit_message=f'Add P_PRINT verified shard {key[:12]}',operations=[CommitOperationAdd(path_in_repo=_remote(key)+'.npy',path_or_fileobj=str(path)),CommitOperationAdd(path_in_repo=_remote(key)+'.json',path_or_fileobj=str(meta))])

class PageShardCache:
 def __init__(self,provider,stable,eligible,extract,progress=None,cancel=None,upload=False):
  self.pages={};self.progress=progress;self.cancel=cancel;self.lock=threading.Lock()
  token=os.getenv('HF_TOKEN')
  if upload and not token:raise RuntimeError('HF_TOKEN missing: cannot upload P_PRINT cache')
  ROOT.mkdir(parents=True,exist_ok=True)
  roster={}
  for frame in (stable,eligible):
   for (ds,page),g in frame.groupby(['dataset_id','page'],sort=False):
    roster.setdefault((ds,page),set()).update(zip(g.y.astype(int),g.x.astype(int)))
  for ds,page in sorted(roster):
   if cancel and cancel():raise RuntimeError('Cache preparation cancelled')
   coords=sorted(roster[(ds,page)]);arrays=provider(ds,page);fingerprint=source_hash(arrays)
   refs={};shards=[]
   for start in range(0,len(coords),SHARD):
    if cancel and cancel():raise RuntimeError('Cache preparation cancelled')
    subset=coords[start:start+SHARD];ys=np.array([v[0] for v in subset],dtype='<i4');xs=np.array([v[1] for v in subset],dtype='<i4')
    key=sha((VERSION+fingerprint).encode()+ys.tobytes()+xs.tobytes())
    folder=ROOT/key[:2];folder.mkdir(parents=True,exist_ok=True);path=folder/(key+'.npy');meta=folder/(key+'.json')
    status=None
    if path.exists() and meta.exists():
     arr=_validate(key,path,meta,len(subset));status='local_hit'
    else:
     if token and _fetch(key,path,meta,token):arr=_validate(key,path,meta,len(subset));status='remote_hit'
     else:
      _store(key,path,meta,arrays,ys,xs,extract);arr=_validate(key,path,meta,len(subset));status='built'
    if upload and status=='built':_upload(key,path,meta,token)
    # If cache was previously created locally while upload disabled, publish it now.
    if upload and status=='local_hit':
     from huggingface_hub import HfApi
     api=HfApi(token=token)
     if not api.file_exists(repo_id=REPO,repo_type='dataset',filename=_remote(key)+'.json'):_upload(key,path,meta,token)
    slot=len(shards);shards.append(arr)
    for i,coord in enumerate(subset):refs[coord]=(slot,i)
    if progress:progress(status,len(subset))
   self.pages[(ds,page)]=(refs,shards)
 def get_patches(self,ds,page,ys,xs):
  refs,shards=self.pages[(ds,page)]
  out=np.empty((len(ys),11,33,33),dtype=np.float32)
  for j,(y,x) in enumerate(zip(ys,xs)):
   slot,i=refs[(int(y),int(x))];out[j]=shards[slot][i]
  import torch
  return torch.from_numpy(out)
