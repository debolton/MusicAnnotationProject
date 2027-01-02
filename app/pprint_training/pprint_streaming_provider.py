"""Memory-bounded on-demand patch provider using immutable dataset S3 evidence."""
import hashlib, os, tempfile, shutil, time, threading
from concurrent.futures import Future
from pathlib import Path
from collections import OrderedDict
import numpy as np

class StreamingPageProvider:
    def __init__(self,s3,bucket,prefix,lookup,channels,padded,patches,job_id=None,should_cancel=None,progress=None,raw_pages=False):
        self.s3=s3;self.bucket=bucket;self.prefix=prefix;self.lookup=lookup
        self.channels=tuple(channels);self.padded=padded;self.patches=patches
        # raw_pages keeps pages unpadded in their stored dtype; padding and scaling happen on the GPU.
        self.raw_pages=raw_pages
        self.cancel=should_cancel;self.progress=progress
        self.memory_limit=int(os.getenv('PPRINT_PAGE_MEMORY_LIMIT_MB','4096'))*1024*1024
        self.max_pages=max(1,int(os.getenv('PPRINT_MAX_RESIDENT_PAGES','128')))
        self.pages=OrderedDict();self.cache_bytes=0;self.downloads=0;self._verified_paths=set()
        self._stats={'page_cache_hits':0,'page_cache_misses':0,'page_cache_evictions':0,
                     'gpu_page_hits':0,'gpu_page_uploads':0,'gpu_page_evictions':0,
                     'page_demand_loads':0,'page_reloads':0,'page_evicted_ahead':0,
                     'page_wait_seconds':0.,'prefetch_budget_blocked_seconds':0.,
                     'page_load_seconds':0.,'patch_extract_seconds':0.}
        self.gpu_limit=int(os.getenv('PPRINT_GPU_PAGE_CACHE_MB','1024'))*1024*1024
        self.gpu_pages=OrderedDict();self.gpu_bytes=0
        self._lock=threading.RLock();self._inflight={}
        self.prefetch_pages=max(0,int(os.getenv('PPRINT_PAGE_PREFETCH','6')))
        self._pf_cond=threading.Condition();self._pf_stop=threading.Event();self._pf_thread=None
        self._pf_pos={};self._pf_consumed=0;self._max_page_bytes=0;self._loaded_once=set()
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
        result=arrays if self.raw_pages else self.padded(arrays)
        del arrays
        size=sum(a.nbytes for a in result.values())
        if size>self.memory_limit:
            raise MemoryError(f'Page needs {size} bytes, exceeding {self.memory_limit} byte memory cap')
        return result
    def _page(self,ds,page,_prefetch=False):
        ident=(str(ds),str(page))
        if not _prefetch and ident in self._pf_pos:
            with self._pf_cond:
                self._pf_consumed=max(self._pf_consumed,self._pf_pos[ident]);self._pf_cond.notify_all()
        waited=time.perf_counter()
        with self._lock:
            if ident in self.pages:
                self._stats['page_cache_hits']+=1
                self.pages.move_to_end(ident);return self.pages[ident][0]
            pending=self._inflight.get(ident)
            if pending is None:
                pending=self._inflight[ident]=Future();owner=True
                self._stats['page_cache_misses']+=1
                if ident in self._loaded_once:self._stats['page_reloads']+=1
                self._loaded_once.add(ident)
                if not _prefetch:self._stats['page_demand_loads']+=1
            else:owner=False
        if not owner:
            try:return pending.result()
            finally:
                if not _prefetch:self._stats['page_wait_seconds']+=time.perf_counter()-waited
        started=time.perf_counter()
        try:
            self._check()
            result=self._padded_page(*ident)
            size=sum(a.nbytes for a in result.values())
            with self._lock:
                while self.pages and (len(self.pages)>=self.max_pages or self.cache_bytes+size>self.memory_limit):
                    victim=self._victim();_,old=self.pages.pop(victim);self.cache_bytes-=old
                    self._stats['page_cache_evictions']+=1
                    if self._pf_pos.get(victim,-1)>self._pf_consumed:self._stats['page_evicted_ahead']+=1
                self.pages[ident]=(result,size);self.cache_bytes+=size
                self._max_page_bytes=max(self._max_page_bytes,size)
                self._stats['page_load_seconds']+=time.perf_counter()-started
        except BaseException as exc:
            with self._lock:self._inflight.pop(ident,None)
            pending.set_exception(exc);raise
        with self._lock:self._inflight.pop(ident,None)
        pending.set_result(result)
        if not _prefetch:self._stats['page_wait_seconds']+=time.perf_counter()-waited
        return result
    def _victim(self):
        """Evict pages not needed this epoch first (LRU), then the one needed furthest in the future."""
        consumed=self._pf_consumed;best=None;best_pos=-1
        for ident in self.pages:
            pos=self._pf_pos.get(ident)
            if pos is None or pos<consumed:return ident
            if pos>best_pos:best,best_pos=ident,pos
        return best
    def _room_ahead(self):
        """True if one more page fits without evicting pages that are in use or still to come."""
        with self._lock:
            consumed=self._pf_consumed
            ahead=[size for ident,(_,size) in self.pages.items() if self._pf_pos.get(ident,-1)>=consumed]
            if not ahead:return True
            return len(ahead)+1<=self.max_pages and sum(ahead)+self._max_page_bytes<=self.memory_limit
    def start_prefetch(self,order):
        """Load pages in the given order on a background thread, staying a few pages ahead of use."""
        self.stop_prefetch()
        self._loaded_once=set()  # reloads are counted per epoch
        order=list(dict.fromkeys((str(d),str(p)) for d,p in order))
        lookahead=min(self.prefetch_pages,self.max_pages-1)
        if lookahead<=0 or not order:return
        with self._pf_cond:
            self._pf_pos={ident:i for i,ident in enumerate(order)};self._pf_consumed=0
        self._pf_stop=stop=threading.Event()
        def run():
            for i,ident in enumerate(order):
                with self._pf_cond:
                    while not stop.is_set() and (i>self._pf_consumed+lookahead or not self._room_ahead()):
                        if i<=self._pf_consumed+lookahead:
                            blocked=time.perf_counter();self._pf_cond.wait(.1)
                            self._stats['prefetch_budget_blocked_seconds']+=time.perf_counter()-blocked
                        else:self._pf_cond.wait(.1)
                if stop.is_set():return
                try:self._page(*ident,_prefetch=True)
                except BaseException:return  # the consumer reloads the page and raises the same error
        self._pf_thread=threading.Thread(target=run,name='pprint-page-prefetch',daemon=True)
        self._pf_thread.start()
    def stop_prefetch(self):
        self._pf_stop.set()
        thread=self._pf_thread
        if thread is not None and thread is not threading.current_thread():thread.join()
        self._pf_thread=None
        with self._pf_cond:self._pf_pos={};self._pf_consumed=0
    def __call__(self,ds,page):return self._page(ds,page)
    def get_patches(self,ds,page,ys,xs):
        page=self._page(ds,page)
        started=time.perf_counter()
        if self.raw_pages:page=self.padded(page)
        result=self.patches(page,ys,xs)
        self._stats['patch_extract_seconds']+=time.perf_counter()-started
        return result
    def add_extract_seconds(self,seconds):
        self._stats['patch_extract_seconds']+=seconds
    def gpu_stack(self,key,arrays,device,channels):
        """Padded page as one (channels,H,W) float32 tensor kept on the GPU (LRU, byte-capped)."""
        import torch
        ident=(key,str(device),tuple(channels))
        if ident in self.gpu_pages:
            self._stats['gpu_page_hits']+=1
            self.gpu_pages.move_to_end(ident);return self.gpu_pages[ident][0]
        from .pprint_trainer import PAD,SCALED
        shape=tuple(arrays[channels[0]].shape)
        if self.raw_pages:shape=(shape[0]+2*PAD,shape[1]+2*PAD)
        size=len(channels)*int(np.prod(shape))*4
        while self.gpu_pages and self.gpu_bytes+size>self.gpu_limit:
            _,(_,old)=self.gpu_pages.popitem(last=False);self.gpu_bytes-=old
            self._stats['gpu_page_evictions']+=1
        stack=torch.empty((len(channels),)+shape,dtype=torch.float32,device=device)
        if self.raw_pages:
            # A 0-dim device tensor forces a true division, matching numpy's float32 a/255 bit for bit.
            divisor=torch.tensor(255.,dtype=torch.float32,device=device)
            for i,k in enumerate(channels):
                a=torch.from_numpy(np.ascontiguousarray(arrays[k])).to(device).to(torch.float32)
                if k in SCALED:a=torch.div(a,divisor)
                if min(a.shape)>PAD:
                    stack[i]=torch.nn.functional.pad(a[None,None],(PAD,PAD,PAD,PAD),mode='reflect')[0,0]
                else:  # too small for torch reflect padding; numpy handles it
                    stack[i].copy_(torch.from_numpy(np.pad(a.cpu().numpy(),PAD,mode='reflect')))
        else:
            for i,k in enumerate(channels):
                stack[i].copy_(torch.from_numpy(np.ascontiguousarray(arrays[k],dtype=np.float32)))
        if not bool(torch.isfinite(stack).all()):raise ValueError('Nonfinite patch')
        self.gpu_pages[ident]=(stack,size);self.gpu_bytes+=size
        self._stats['gpu_page_uploads']+=1
        return stack
    def close(self):
        self.stop_prefetch()
        self.gpu_pages.clear();self.gpu_bytes=0
        self.pages.clear();self.cache_bytes=0
        shutil.rmtree(self.folder,ignore_errors=True)
