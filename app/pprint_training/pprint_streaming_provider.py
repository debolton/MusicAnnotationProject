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
        self.disk_limit=int(os.getenv('PPRINT_PADDED_DISK_LIMIT_MB','4096'))*1024*1024
        if self.disk_limit<=0:raise ValueError('PPRINT_PADDED_DISK_LIMIT_MB must be positive')
        self.disk_pages=OrderedDict();self.disk_bytes=0
        self.pages=OrderedDict();self.cache_bytes=0;self.downloads=0;self._verified_paths=set()
        self._stats={'page_cache_hits':0,'page_cache_misses':0,'page_cache_evictions':0,
                     'padded_disk_hits':0,'padded_disk_builds':0,'padded_disk_evictions':0,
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
    def _mapped_page(self,ds,page):
        ident=(ds,page)
        if ident in self.disk_pages:
            self._stats['padded_disk_hits']+=1
            self.disk_pages.move_to_end(ident)
            paths,_=self.disk_pages[ident]
            return {k:np.load(path,mmap_mode='r',allow_pickle=False) for k,path in paths.items()}
        path=self._disk(ds,page)
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(self.channels):raise RuntimeError('Channel schema mismatch')
            arrays={k:z[k] for k in self.channels}
        result=self.padded(arrays)
        del arrays
        size=sum(a.nbytes for a in result.values())
        if size>self.memory_limit:
            raise MemoryError(f'Page needs {size} bytes, exceeding {self.memory_limit} byte memory cap')
        directory=self.folder/(path.stem+'-padded')
        directory.mkdir()
        paths={}
        try:
            for index,k in enumerate(self.channels):
                self._check()
                target=directory/f'{index}.npy'
                np.save(target,result[k],allow_pickle=False)
                paths[k]=target
            disk_size=sum(p.stat().st_size for p in paths.values())
            if disk_size>self.disk_limit:
                raise MemoryError(f'Padded page needs {disk_size} bytes, exceeding {self.disk_limit} byte disk cap')
            while self.disk_pages and self.disk_bytes+disk_size>self.disk_limit:
                _,(old_paths,old_size)=self.disk_pages.popitem(last=False)
                shutil.rmtree(next(iter(old_paths.values())).parent)
                self.disk_bytes-=old_size
                self._stats['padded_disk_evictions']+=1
            mapped={k:np.load(p,mmap_mode='r',allow_pickle=False) for k,p in paths.items()}
        except BaseException:
            shutil.rmtree(directory)
            raise
        self.disk_pages[ident]=(paths,disk_size);self.disk_bytes+=disk_size
        self._stats['padded_disk_builds']+=1
        return mapped
    def _page(self,ds,page):
        ident=(str(ds),str(page))
        if ident in self.pages:
            self._stats['page_cache_hits']+=1
            self.pages.move_to_end(ident);return self.pages[ident][0]
        self._stats['page_cache_misses']+=1
        started=time.perf_counter()
        self._check()
        result=self._mapped_page(*ident)
        size=sum(a.nbytes for a in result.values())
        while self.pages and (len(self.pages)>=self.max_pages or self.cache_bytes+size>self.memory_limit):
            _,(_,old)=self.pages.popitem(last=False);self.cache_bytes-=old
            self._stats['page_cache_evictions']+=1
        self.pages[ident]=(result,size);self.cache_bytes+=size
        self._stats['page_load_seconds']+=time.perf_counter()-started
        return result
    def __call__(self,ds,page):return self._page(ds,page)
    def get_patches(self,ds,page,ys,xs):
        page=self._page(ds,page)
        started=time.perf_counter()
        result=self.patches(page,ys,xs)
        self._stats['patch_extract_seconds']+=time.perf_counter()-started
        return result
    def close(self):
        self.pages.clear();self.cache_bytes=0
        self.disk_pages.clear();self.disk_bytes=0
        shutil.rmtree(self.folder,ignore_errors=True)
