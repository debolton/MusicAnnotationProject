"""Bounded CPU batch producer for P_PRINT; no GPU compute on the producer thread.

Usage: with prefetch_cpu_batches(loader, max_prefetch=2) as batches:
           for x,y in batches: ...  # GPU work in consumer
Provider/cache safety must be assessed before enabling thread concurrency.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

@contextmanager
def prefetch_cpu_batches(loader, max_prefetch=2):
    if not 1 <= max_prefetch <= 4:
        raise ValueError('max_prefetch must be between 1 and 4')
    pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='pprint-cpu-batches')
    def batches():
        iterator=iter(loader)
        future=pool.submit(next,iterator,None)
        while True:
            item=future.result()
            if item is None: return
            future=pool.submit(next,iterator,None)
            yield item
    try:yield batches()
    finally:pool.shutdown(wait=True,cancel_futures=True)
