"""Run-scoped, local-only, float32 memory-mapped P_PRINT patch tensors.

Wraps an existing callable page-channel provider. Builds all unique eligible and
stable coordinates once before any fold starts. No truth is stored in the cache.
"""
import os, shutil, tempfile, time
from pathlib import Path
import numpy as np

CHANNELS=11
PATCH=33
BYTES_PER_PATCH=CHANNELS*PATCH*PATCH*4

class InsufficientDisk(RuntimeError):
    pass

class RunTensorCache:
    def __init__(self, provider, stable, eligible, extractor, *, root=None,
                 chunk=256, reserve_bytes=1<<30, cancel=None, progress=None,
                 equivalence_samples=8):
        self.provider=provider
        self.extractor=extractor
        self.cancel=cancel
        self.progress=progress
        self.chunk=int(chunk)
        if self.chunk<1 or self.chunk>4096:raise ValueError('chunk must be 1..4096')
        self.root=Path(root or os.getenv('PPRINT_TENSOR_TMPDIR','/tmp'))
        self.root.mkdir(parents=True,exist_ok=True)
        self.directory=None
        self.pages={}
        roster={}
        for frame in (stable,eligible):
            for (ds,page),g in frame.groupby(['dataset_id','page'],sort=False):
                k=(str(ds),str(page))
                roster.setdefault(k,set()).update((int(y),int(x)) for y,x in zip(g.y,g.x))
        self.total_patches=sum(len(v) for v in roster.values())
        self.required_bytes=self.total_patches*BYTES_PER_PATCH
        free=shutil.disk_usage(self.root).free
        if free<self.required_bytes+int(reserve_bytes):
            raise InsufficientDisk(f'Tensor cache requires {self.required_bytes} bytes plus '
                                   f'{reserve_bytes} bytes reserve; free={free}. '
                                   'Use PPRINT_TENSOR_CACHE=0 for safe fallback.')
        self.directory=Path(tempfile.mkdtemp(prefix='pprint_run_tensors_',dir=self.root))
        built=0
        t0=time.monotonic()
        try:
            for key,points in sorted(roster.items()):
                if self.cancel and self.cancel():raise RuntimeError('Tensor preparation cancelled')
                coords=sorted(points)
                mapping={point:i for i,point in enumerate(coords)}
                path=self.directory/('page_%06d.npy'%len(self.pages))
                out=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,
                                               shape=(len(coords),CHANNELS,PATCH,PATCH))
                arrays=self.provider(*key)
                for start in range(0,len(coords),self.chunk):
                    if self.cancel and self.cancel():raise RuntimeError('Tensor preparation cancelled')
                    sub=coords[start:start+self.chunk]
                    ys=np.asarray([c[0] for c in sub],dtype=np.int32)
                    xs=np.asarray([c[1] for c in sub],dtype=np.int32)
                    block=self.extractor(arrays,ys,xs)
                    if hasattr(block,'detach'):block=block.detach().cpu().numpy()
                    block=np.asarray(block)
                    if block.shape!=(len(sub),CHANNELS,PATCH,PATCH) or block.dtype!=np.float32:
                        raise RuntimeError(f'Unexpected tensor schema for {key}: {block.shape} {block.dtype}')
                    if not np.isfinite(block).all():raise RuntimeError('Nonfinite patch tensor')
                    out[start:start+len(sub)]=block
                    built+=len(sub)
                    if self.progress:self.progress(built,self.total_patches,self.required_bytes)
                out.flush()
                del out
                mmap=np.load(path,mmap_mode='r',allow_pickle=False)
                if equivalence_samples:
                    rng=np.random.default_rng(42)
                    sample=rng.choice(len(coords),size=min(equivalence_samples,len(coords)),replace=False)
                    ys=np.array([coords[i][0] for i in sample],np.int32)
                    xs=np.array([coords[i][1] for i in sample],np.int32)
                    expected=self.extractor(arrays,ys,xs)
                    if hasattr(expected,'detach'):expected=expected.detach().cpu().numpy()
                    if not np.array_equal(np.asarray(expected),np.asarray(mmap[sample])):
                        raise RuntimeError('Tensor equivalence failed for '+str(key))
                self.pages[key]=(mapping,mmap)
            self.build_seconds=time.monotonic()-t0
        except BaseException:
            self.close()
            raise
    def __call__(self,ds,page):
        return self.provider(ds,page)
    def get_patches(self,ds,page,ys,xs):
        key=(str(ds),str(page))
        mapping,mmap=self.pages[key]
        indexes=np.fromiter((mapping[(int(y),int(x))] for y,x in zip(ys,xs)),dtype=np.intp,count=len(ys))
        # Advanced indexing copies only the requested batch, never the full tensor store.
        import torch
        return torch.from_numpy(np.ascontiguousarray(mmap[indexes]))
    def close(self):
        self.pages.clear()
        if self.directory is not None:
            shutil.rmtree(self.directory,ignore_errors=True)
            self.directory=None
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
