import hashlib
import io

import numpy as np
import pytest

from app.pprint_training.pprint_streaming_provider import StreamingPageProvider


class Storage:
    def __init__(self, objects):
        self.objects = objects
        self.reads = []

    def get_object(self, *, Bucket, Key):
        self.reads.append(Key)
        return {'Body': io.BytesIO(self.objects[Key])}


def test_streaming_many_pages_bounds_residency_and_reuses_s3_archives(monkeypatch):
    monkeypatch.setenv('PPRINT_MAX_RESIDENT_PAGES', '2')
    monkeypatch.setenv('PPRINT_PAGE_MEMORY_LIMIT_MB', '1')
    prefix = 'datasets/'
    files, objects = {}, {}
    for i in range(63):
        name = f'observable_channel_cache/page{i}/observable_channels.npz'
        buffer = io.BytesIO()
        np.savez_compressed(buffer, obs=np.full((8, 8), i, dtype=np.uint8))
        data = buffer.getvalue()
        files[name] = hashlib.sha256(data).hexdigest()
        objects[prefix + 'dataset/' + name] = data
    storage = Storage(objects)
    provider = StreamingPageProvider(storage, 'bucket', prefix, {'dataset': {'files': files}},
                                     ('obs',), lambda arrays: arrays, lambda *args: None)
    folder = provider.folder
    try:
        for i in range(63):
            assert provider('dataset', f'page{i}')['obs'][0, 0] == i
            assert len(provider.pages) <= 2
            assert provider.cache_bytes <= provider.memory_limit
        assert provider('dataset', 'page0')['obs'][0, 0] == 0
        assert provider('dataset', 'page0')['obs'][0, 0] == 0
        assert len(storage.reads) == 63
        stats = provider.cache_stats()
        assert stats['page_cache_hits'] == 1
        assert stats['page_cache_misses'] == 64
        assert stats['page_cache_evictions'] == 62
        assert stats['page_load_seconds'] >= 0
    finally:
        provider.close()
    assert not folder.exists()


def test_streaming_rejects_corrupt_s3_archive_and_cleans_partial():
    name = 'observable_channel_cache/page/observable_channels.npz'
    storage = Storage({'datasets/dataset/' + name: b'corrupt'})
    provider = StreamingPageProvider(storage, 'bucket', 'datasets/',
                                     {'dataset': {'files': {name: '0' * 64}}},
                                     ('obs',), lambda arrays: arrays, lambda *args: None)
    try:
        with pytest.raises(RuntimeError, match='SHA-256 mismatch'):
            provider('dataset', 'page')
        assert not list(provider.folder.iterdir())
    finally:
        provider.close()
