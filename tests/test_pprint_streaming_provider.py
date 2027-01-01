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
    padded_calls = []
    def padded(arrays):
        padded_calls.append(1)
        return arrays
    provider = StreamingPageProvider(storage, 'bucket', prefix, {'dataset': {'files': files}},
                                     ('obs',), padded, lambda *args: None)
    folder = provider.folder
    try:
        for i in range(63):
            assert provider('dataset', f'page{i}')['obs'][0, 0] == i
            assert len(provider.pages) <= 2
            assert provider.cache_bytes <= provider.memory_limit
        assert provider('dataset', 'page0')['obs'][0, 0] == 0
        assert provider('dataset', 'page0')['obs'][0, 0] == 0
        assert len(storage.reads) == 63
        assert len(padded_calls) == 64
        stats = provider.cache_stats()
        assert stats['page_cache_hits'] == 1
        assert stats['page_cache_misses'] == 64
        assert stats['page_cache_evictions'] == 62
        assert stats['page_load_seconds'] >= 0
    finally:
        provider.close()
    assert not folder.exists()


def test_padded_pages_stay_in_ram_and_patches_are_cached(monkeypatch):
    monkeypatch.setenv('PPRINT_MAX_RESIDENT_PAGES', '1')
    monkeypatch.setenv('PPRINT_PADDED_DISK_LIMIT_MB', '1')
    files, objects = {}, {}
    source = np.arange(256 * 256, dtype=np.uint8).reshape(256, 256)
    for page in ('a', 'b'):
        name = f'observable_channel_cache/{page}/observable_channels.npz'
        buffer = io.BytesIO()
        np.savez_compressed(buffer, obs=source, edge=source)
        data = buffer.getvalue()
        files[name] = hashlib.sha256(data).hexdigest()
        objects['datasets/d/' + name] = data
    calls = []
    def padded(arrays):
        calls.append(1)
        return {k:np.pad(a.astype(np.float32) / np.float32(255), 16, mode='reflect')
                for k,a in arrays.items()}
    provider = StreamingPageProvider(Storage(objects), 'bucket', 'datasets/',
                                     {'d': {'files': files}}, ('obs', 'edge'), padded,
                                     lambda arrays,ys,xs:arrays['obs'][ys,xs].copy())
    expected = np.pad(source.astype(np.float32) / np.float32(255), 16, mode='reflect')
    try:
        for page in ('a', 'b', 'a'):
            arrays = provider('d', page)
            for a in arrays.values():
                np.testing.assert_array_equal(a, expected)
        assert len(calls) == 3
        assert not list(provider.folder.glob('*-padded'))
        for _ in range(2):
            np.testing.assert_array_equal(provider.get_patches('d', 'a', [0, 16], [0, 16]),
                                          expected[[0, 16], [0, 16]])
        assert provider.cache_stats()['patch_cache_hits'] == 2
    finally:
        provider.close()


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
