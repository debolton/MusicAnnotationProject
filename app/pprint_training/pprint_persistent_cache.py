"""P_PRINT immutable HF Dataset-backed patch shard cache (optional integration module).

Repository: debolton/MusicAnnotationProject-p_print, repo_type=dataset.
Each shard is keyed by authoritative channel-array digest AND ordered centre coordinates.
Never caches clean truth or labels. Verify content before use.
"""
import hashlib, io, json, os, tempfile
from pathlib import Path
import numpy as np

REPO = os.getenv('PPRINT_CACHE_REPO', 'debolton/MusicAnnotationProject-p_print')
ROOT = Path(os.getenv('PPRINT_CACHE_DIR', '/tmp/pprint_patch_cache'))
VERSION = 'pprint-patches-v1'
CHANNELS = ('obs','norm','mask','depth','horizontal','vertical','compact','preserve','remove','ambiguous','edge')

def digest_bytes(data): return hashlib.sha256(data).hexdigest()
def identity(arrays, ys, xs):
    h=hashlib.sha256(VERSION.encode())
    for name in CHANNELS:
        a=np.ascontiguousarray(arrays[name]); h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    for coords in (ys,xs):
        a=np.ascontiguousarray(coords,dtype='<i4');h.update(a.tobytes())
    return h.hexdigest()

def load_or_build(arrays,ys,xs,extract, *, upload=False,token=None):
    """Return exact float32 [N,11,33,33] patches; extract(arrays,ys,xs) is canonical.

    Offline mode: local cache only. Online: HF download on hit, upload on miss.
    On checksum/shape mismatch fail closed; never silently use corrupt cache.
    """
    ys=np.asarray(ys,dtype=np.int32);xs=np.asarray(xs,dtype=np.int32)
    if ys.shape!=xs.shape or ys.ndim!=1:raise ValueError('Invalid patch coordinates')
    key=identity(arrays,ys,xs); ROOT.mkdir(parents=True,exist_ok=True)
    folder=ROOT/key[:2];folder.mkdir(exist_ok=True)
    path=folder/(key+'.npy');manifest=folder/(key+'.json')
    remote=f'patch_cache/{VERSION}/{key[:2]}/{key}'
    def validate():
        meta=json.loads(manifest.read_text()); raw=path.read_bytes()
        if meta['key']!=key or meta['sha256']!=digest_bytes(raw):raise ValueError('Cache checksum mismatch')
        a=np.load(path,mmap_mode='r',allow_pickle=False)
        if a.shape!=(len(ys),len(CHANNELS),33,33) or a.dtype!=np.float32:raise ValueError('Cache tensor schema mismatch')
        return a
    if path.exists() and manifest.exists():return validate(), 'local_hit'
    if token or os.getenv('HF_TOKEN'):
        from huggingface_hub import hf_hub_download
        try:
            for suffix,dest in (('.npy',path),('.json',manifest)):
                src=hf_hub_download(repo_id=REPO,repo_type='dataset',filename=remote+suffix,token=token or os.getenv('HF_TOKEN'))
                dest.write_bytes(Path(src).read_bytes())
            return validate(), 'remote_hit'
        except Exception as exc:
            from huggingface_hub.utils import EntryNotFoundError
            if not isinstance(exc, EntryNotFoundError):
                raise RuntimeError('HF cache retrieval failed; refusing silent rebuild') from exc
            path.unlink(missing_ok=True);manifest.unlink(missing_ok=True)
    data=extract(arrays,ys,xs)
    if hasattr(data,'detach'):data=data.detach().cpu().numpy()
    data=np.asarray(data,dtype=np.float32)
    if data.shape!=(len(ys),11,33,33) or not np.isfinite(data).all():raise ValueError('Invalid generated patches')
    with tempfile.NamedTemporaryFile(dir=folder,suffix='.npy',delete=False) as f:
        temp=Path(f.name);np.save(f,data,allow_pickle=False)
    raw=temp.read_bytes();meta={'key':key,'sha256':digest_bytes(raw),'version':VERSION,'shape':list(data.shape),'dtype':'float32','channels':list(CHANNELS)}
    temp.replace(path);manifest.write_text(json.dumps(meta,sort_keys=True))
    if upload:
        from huggingface_hub import HfApi
        api=HfApi(token=token or os.getenv('HF_TOKEN'))
        api.upload_file(path_or_fileobj=str(path),path_in_repo=remote+'.npy',repo_id=REPO,repo_type='dataset')
        api.upload_file(path_or_fileobj=str(manifest),path_in_repo=remote+'.json',repo_id=REPO,repo_type='dataset')
    return validate(), 'built'
