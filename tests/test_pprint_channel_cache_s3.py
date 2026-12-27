import hashlib
import io
import json

import numpy as np
import pytest

from app.pprint_training import pprint_channel_cache as cache


class Storage:
    def __init__(self, objects):
        self.objects = objects
        self.reads = []

    def get_object(self, *, Bucket, Key):
        self.reads.append(Key)
        return {'Body': io.BytesIO(self.objects[Key])}


def prepared_page():
    arrays = {name: np.full((2, 3), i, dtype=np.float32)
              for i, name in enumerate(cache.CHANNELS)}
    key = cache.identity(arrays)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    content = buffer.getvalue()
    remote = f'music_annotation_evidence/v89_p_print/page_channels/v3/{key[:2]}/{key}.npz'
    metadata = {'identity': key, 'sha256': hashlib.sha256(content).hexdigest(),
                'version': cache.VERSION, 'channels': list(cache.CHANNELS), 'bytes': len(content)}
    return arrays, remote, {remote: content, remote + '.json': json.dumps(metadata).encode()}


def test_prepared_cache_reads_s3_and_reuses_local_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, 'ROOT', tmp_path)
    monkeypatch.setenv('HF_TOKEN', 'unused-test-token')
    arrays, remote, objects = prepared_page()
    storage = Storage(objects)
    loaded, status, _ = cache.load_page(arrays, s3=storage, bucket='bucket')
    assert status == 'remote_hit'
    assert storage.reads == [remote + '.json', remote]
    assert all(np.array_equal(loaded[name], arrays[name]) for name in cache.CHANNELS)
    _, status, _ = cache.load_page(arrays, s3=storage, bucket='bucket')
    assert status == 'local_hit'
    assert len(storage.reads) == 2


@pytest.mark.parametrize('corruption', ['missing', 'checksum'])
def test_prepared_cache_fails_closed(tmp_path, monkeypatch, corruption):
    monkeypatch.setattr(cache, 'ROOT', tmp_path)
    arrays, remote, objects = prepared_page()
    if corruption == 'missing':
        del objects[remote]
    else:
        objects[remote] += b'corrupt'
    with pytest.raises(RuntimeError, match='Prepared S3 channel archive'):
        cache.load_page(arrays, s3=Storage(objects), bucket='bucket')


def test_provider_reports_page_before_fetch_and_uses_s3(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, 'ROOT', tmp_path)
    arrays, remote, objects = prepared_page()
    storage = Storage(objects)
    frame = type('Frame', (), {'dataset_id': ['dataset'], 'page': ['page']})()
    events = []
    provider = cache.ChannelProvider(
        lambda ds, page: arrays, frame, frame, s3=storage, bucket='bucket',
        on_page=lambda *args: events.append(args))
    assert events == [('dataset', 'page', 0, 1)]
    assert storage.reads == [remote + '.json', remote]
    assert np.array_equal(provider('dataset', 'page')['obs'], arrays['obs'])
