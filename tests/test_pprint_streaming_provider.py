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


def test_padded_pages_stay_in_ram(monkeypatch):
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
        np.testing.assert_array_equal(provider.get_patches('d', 'a', [0, 16], [0, 16]),
                                      expected[[0, 16], [0, 16]])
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


def test_gpu_patch_gather_matches_cpu_extraction():
    torch = pytest.importorskip('torch')
    from app.pprint_training import pprint_trainer as t
    rng = np.random.default_rng(0)
    page = t.padded({k: rng.random((60, 70)).astype(np.float32) * 255 for k in t.CHANNELS})
    ys, xs = rng.integers(0, 60, 40), rng.integers(0, 70, 40)
    provider = StreamingPageProvider(None, 'b', 'p', {}, t.CHANNELS, t.padded, t.patches)
    try:
        stack = provider.gpu_stack(('d', 'a'), page, 'cpu', t.CHANNELS)
        assert provider.gpu_stack(('d', 'a'), page, 'cpu', t.CHANNELS) is stack
        assert torch.equal(t.gpu_patches(stack, ys, xs), t.patches(page, ys, xs))
        request = t.PatchRequest(provider, [(np.arange(0, 40, 2), ('d', 'a'), page, ys[::2], xs[::2]),
                                            (np.arange(1, 40, 2), ('d', 'a'), page, ys[1::2], xs[1::2])], 40)
        assert torch.equal(request.to('cpu'), t.patches(page, ys, xs))
        with pytest.raises(ValueError, match='outside padded page'):
            t.gpu_patches(stack, [100], [0])
    finally:
        provider.close()


def test_prefetch_loads_ahead_of_use_and_stays_bounded(monkeypatch):
    import time
    monkeypatch.setenv('PPRINT_PAGE_PREFETCH', '2')
    files, objects = {}, {}
    for i in range(8):
        name = f'observable_channel_cache/p{i}/observable_channels.npz'
        buffer = io.BytesIO()
        np.savez_compressed(buffer, obs=np.full((4, 4), i, dtype=np.uint8))
        files[name] = hashlib.sha256(buffer.getvalue()).hexdigest()
        objects['datasets/d/' + name] = buffer.getvalue()
    storage = Storage(objects)
    provider = StreamingPageProvider(storage, 'bucket', 'datasets/', {'d': {'files': files}},
                                     ('obs',), lambda a: a, lambda *args: None)
    order = [('d', f'p{i}') for i in (3, 1, 2, 0, 5, 4, 7, 6)]
    try:
        provider.start_prefetch(order)
        deadline = time.time() + 5
        while len(provider.pages) < 3 and time.time() < deadline:
            time.sleep(.01)
        time.sleep(.2)
        assert len(storage.reads) == 3  # current page + lookahead of 2, no further
        for ds, page in order:
            assert provider(ds, page)['obs'][0, 0] == int(page[1:])
        provider.stop_prefetch()
        assert len(storage.reads) == 8
        assert provider.cache_stats()['page_cache_misses'] == 8
    finally:
        provider.close()


def test_prefetch_never_evicts_pages_it_loaded_ahead(monkeypatch):
    import time
    monkeypatch.setenv('PPRINT_PAGE_PREFETCH', '6')
    files, objects = {}, {}
    for i in range(8):
        name = f'observable_channel_cache/p{i}/observable_channels.npz'
        buffer = io.BytesIO()
        np.savez_compressed(buffer, obs=np.full((4, 4), i, dtype=np.uint8))
        files[name] = hashlib.sha256(buffer.getvalue()).hexdigest()
        objects['datasets/d/' + name] = buffer.getvalue()
    storage = Storage(objects)
    provider = StreamingPageProvider(storage, 'bucket', 'datasets/', {'d': {'files': files}},
                                     ('obs',), lambda a: a, lambda *args: None)
    provider.memory_limit = 40  # two 16-byte pages fit, three do not
    order = [('d', f'p{i}') for i in range(8)]
    try:
        provider.start_prefetch(order)
        time.sleep(.5)
        assert len(provider.pages) == 2
        for ds, page in order:
            assert provider(ds, page)['obs'][0, 0] == int(page[1:])
            time.sleep(.05)
        provider.stop_prefetch()
        stats = provider.cache_stats()
        assert stats['page_cache_misses'] == 8 and len(storage.reads) == 8
    finally:
        provider.close()


def test_prefetch_diagnostics_count_reloads_and_demand_loads(monkeypatch):
    monkeypatch.setenv('PPRINT_PAGE_PREFETCH', '0')
    name = 'observable_channel_cache/p/observable_channels.npz'
    buffer = io.BytesIO()
    np.savez_compressed(buffer, obs=np.ones((4, 4), dtype=np.uint8))
    files = {name: hashlib.sha256(buffer.getvalue()).hexdigest()}
    provider = StreamingPageProvider(Storage({'datasets/d/' + name: buffer.getvalue()}), 'bucket', 'datasets/',
                                     {'d': {'files': files}}, ('obs',), lambda a: a, lambda *args: None)
    provider.max_pages = 1
    try:
        provider.start_prefetch([('d', 'p')])
        provider('d', 'p')
        provider.pages.clear();provider.cache_bytes = 0
        provider('d', 'p')
        stats = provider.cache_stats()
        assert stats['page_demand_loads'] == 2 and stats['page_reloads'] == 1
        assert stats['page_wait_seconds'] > 0
    finally:
        provider.close()


def test_eviction_keeps_pages_needed_soonest(monkeypatch):
    monkeypatch.setenv('PPRINT_PAGE_PREFETCH', '6')
    files, objects = {}, {}
    for i in range(4):
        name = f'observable_channel_cache/p{i}/observable_channels.npz'
        buffer = io.BytesIO()
        np.savez_compressed(buffer, obs=np.full((4, 4), i, dtype=np.uint8))
        files[name] = hashlib.sha256(buffer.getvalue()).hexdigest()
        objects['datasets/d/' + name] = buffer.getvalue()
    provider = StreamingPageProvider(Storage(objects), 'bucket', 'datasets/', {'d': {'files': files}},
                                     ('obs',), lambda a: a, lambda *args: None)
    provider.memory_limit = 56  # three 16-byte pages fit
    provider._pf_pos = {('d', f'p{i}'): i for i in range(4)}
    try:
        for i in range(3):
            provider._page('d', f'p{i}', _prefetch=True)
        provider('d', 'p0')  # the page in use is now the most recently used
        provider._page('d', 'p3', _prefetch=True)
        assert ('d', 'p1') in provider.pages and ('d', 'p2') not in provider.pages
        assert provider.cache_stats()['page_evicted_ahead'] == 1
    finally:
        provider.close()


def test_raw_pages_pad_and_scale_on_device_identically_to_cpu_path():
    torch = pytest.importorskip('torch')
    from app.pprint_training import pprint_trainer as t
    rng = np.random.default_rng(1)
    raw = {k: (rng.integers(0, 256, (60, 70), dtype=np.uint8) if k in t.SCALED
               else rng.random((60, 70)).astype(np.float32)) for k in t.CHANNELS}
    ys, xs = rng.integers(0, 60, 40), rng.integers(0, 70, 40)
    provider = StreamingPageProvider(None, 'b', 'p', {}, t.CHANNELS, t.padded, t.patches, raw_pages=True)
    try:
        stack = provider.gpu_stack(('d', 'a'), raw, 'cpu', t.CHANNELS)
        assert torch.equal(stack, torch.from_numpy(np.stack([t.padded(raw)[k] for k in t.CHANNELS])))
        assert torch.equal(t.gpu_patches(stack, ys, xs), t.patches(t.padded(raw), ys, xs))
        assert provider.gpu_bytes == stack.numel() * 4
    finally:
        provider.close()
