"""Memory-bounded on-demand patch provider using immutable dataset S3 evidence."""
import hashlib, os, tempfile, shutil, time
from pathlib import Path
from collections import OrderedDict
import numpy as np

class StreamingPageProvider:
    def __init__(self,s3,bucket,prefix,lookup,channels,padded,patches,job_id=None,should_cancel=None,progress=None):
        self.s3=s3;self.bucket=bucket;self.prefix=prefix;self.lookup=lookup
        self.channels=tuple(channels);self.padded=padded;self.patches=patches
        self.cancel=should_cancel;self.progress=progress
        self.memory_limit=int(os.getenv('PPRINT_PAGE_MEMORY_LIMIT_MB','2048'))*1024*1024
        self.max_pages=max(1,int(os.getenv('PPRINT_MAX_RESIDENT_PAGES','64')))
        self.pages=OrderedDict();self.patch_cache={};self._tensor=False;self.cache_bytes=0;self.downloads=0;self._verified_paths=set()
        self._stats={'page_cache_hits':0,'page_cache_misses':0,'page_cache_evictions':0,
                     'patch_cache_hits':0,'patch_cache_misses':0,
                     'page_load_seconds':0.,'patch_extract_seconds':0.}
        self.folder=Path(tempfile.mkdtemp(prefix='pprint-pages-'))
    def cache_stats(self):
        return dict(self._stats)
    def _check(self):
        if self.cancel and self.cancel():
            from .pprint_jobs import TrainingCancelled
            raise TrainingCancelled('Training cancelled during archive staging')
    def _source(self,ds,page):
        ds=str(ds);page=str(page)
        name=f'observable_channel_cache/{page}/observable_channels.npz'
        record=self.lookup[ds];expected=record['files'][name]
        return self.prefix+ds+'/'+name,expected
    def _disk(self,ds,page):
        key,expected=self._source(ds,page)
        path=self.folder/(hashlib.sha256(key.encode()).hexdigest()+'.npz')
        if path.exists():
            if (str(path),expected) in self._verified_paths:return path
            if hashlib.sha256(path.read_bytes()).hexdigest()==expected:
                self._verified_paths.add((str(path),expected));return path
            path.unlink()
        self._check()
        started=time.monotonic()
        if self.progress:self.progress(staging_dataset_id=str(ds),staging_page=str(page),
                                       staging_source='S3 committed dataset archive')
        # Stream to disk: do not retain the compressed archive in process RAM.
        tmp=path.with_suffix('.partial')
        h=hashlib.sha256()
        try:
            obj=self.s3.get_object(Bucket=self.bucket,Key=key)
            body=obj['Body']
            try:
                with tmp.open('wb') as f:
                    while True:
                        self._check()
                        block=body.read(1024*1024)
                        if not block:break
                        h.update(block);f.write(block)
            finally:
                body.close()
            if h.hexdigest()!=expected:raise RuntimeError('Committed archive SHA-256 mismatch: '+key)
            tmp.replace(path);self._verified_paths.add((str(path),expected));self.downloads+=1
            if self.progress:self.progress(archive_downloads=self.downloads,last_archive_seconds=round(time.monotonic()-started,2))
        finally:tmp.unlink(missing_ok=True)
        return path
    def _padded_page(self,ds,page):
        path=self._disk(ds,page)
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(self.channels):raise RuntimeError('Channel schema mismatch')
            arrays={k:z[k] for k in self.channels}
        result=self.padded(arrays)
        del arrays
        size=sum(a.nbytes for a in result.values())
        if size>self.memory_limit:
            raise MemoryError(f'Page needs {size} bytes, exceeding {self.memory_limit} byte memory cap')
        return result
    def _page(self,ds,page):
        ident=(str(ds),str(page))
        if ident in self.pages:
            self._stats['page_cache_hits']+=1
            self.pages.move_to_end(ident);return self.pages[ident][0]
        self._stats['page_cache_misses']+=1
        started=time.perf_counter()
        self._check()
        result=self._padded_page(*ident)
        size=sum(a.nbytes for a in result.values())
        while self.pages and (len(self.pages)>=self.max_pages or self.cache_bytes+size>self.memory_limit):
            old_ident,(_,old)=self.pages.popitem(last=False);self.cache_bytes-=old
            self._drop_patches(old_ident)
            self._stats['page_cache_evictions']+=1
        self.pages[ident]=(result,size);self.cache_bytes+=size
        self._stats['page_load_seconds']+=time.perf_counter()-started
        return result
    def _drop_patches(self,ident):
        entry=self.patch_cache.pop(ident,None)
        if entry:self.cache_bytes-=entry[1]
    def __call__(self,ds,page):return self._page(ds,page)
    def get_patches(self,ds,page,ys,xs):
        ident=(str(ds),str(page))
        page=self._page(*ident)
        started=time.perf_counter()
        ys=np.asarray(ys,dtype=np.intp);xs=np.asarray(xs,dtype=np.intp)
        store=self.patch_cache.setdefault(ident,[{},0])
        windows=store[0]
        keys=list(zip(ys.tolist(),xs.tolist()))
        missing=[i for i,k in enumerate(keys) if k not in windows]
        self._stats['patch_cache_hits']+=len(keys)-len(missing)
        self._stats['patch_cache_misses']+=len(missing)
        if missing:
            fresh=self.patches(page,ys[missing],xs[missing])
            self._tensor=hasattr(fresh,'numpy');fresh=fresh.numpy() if self._tensor else np.asarray(fresh)
            for j,i in enumerate(missing):
                if keys[i] in windows:continue
                if self.cache_bytes+fresh[j].nbytes>self.memory_limit:break
                windows[keys[i]]=fresh[j].copy();store[1]+=fresh[j].nbytes;self.cache_bytes+=fresh[j].nbytes
            fresh_pos={i:j for j,i in enumerate(missing)}
        else:fresh_pos={}
        out=np.empty((len(keys),)+(next(iter(windows.values())).shape if windows else fresh.shape[1:]),np.float32) if keys else np.empty((0,11,33,33),np.float32)
        for i,k in enumerate(keys):
            out[i]=fresh[fresh_pos[i]] if i in fresh_pos else windows[k]
        self._stats['patch_extract_seconds']+=time.perf_counter()-started
        if self._tensor:
            import torch
            return torch.from_numpy(out)
        return out
    def close(self):
        self.pages.clear();self.patch_cache.clear();self.cache_bytes=0
        shutil.rmtree(self.folder,ignore_errors=True)
