import numpy as np
import pandas as pd
import pytest

from app.a5_dataset_release import a5_n88_training_service as training
from app.a5_dataset_release import n88_dataset_builder as builder


@pytest.fixture
def pages(tmp_path):
    rng = np.random.default_rng(42)
    shapes = {'large': (60, 70), 'small': (2, 3), 'single': (1, 1)}
    arrays = {}
    refs = {}
    for page, shape in shapes.items():
        folder = tmp_path / page
        folder.mkdir()
        arrays[page] = {}
        for name in builder.CHANNELS:
            dtype = np.dtype(builder.DTYPES[name])
            if dtype == np.uint8:
                values = rng.integers(0, 256, shape, dtype=np.uint8)
            else:
                values = rng.uniform(-5, 25, shape).astype(np.float32)
            arrays[page][name] = values
            np.save(folder / (name + '.npy'), values)
        refs[('dataset', page)] = {'folder': folder}
    cache = training._PageCache(None, None, refs)
    cache._materialise = lambda ref: ref['folder']
    return cache, arrays


def reference_patch(arrays, y, x):
    h, w = arrays['observed'].shape
    yi = builder.reflected_indices([y], h)
    xi = builder.reflected_indices([x], w)
    result = []
    for name in builder.CHANNELS:
        values = np.asarray(arrays[name][yi[:, :, None], xi[:, None, :]], dtype=np.float32)
        if name in ('observed', 'local_normalised'):
            values /= np.float32(255)
        elif name == 'mask_depth':
            values = np.clip(values / np.float32(16), 0, 1)
        result.append(values[0])
    return np.stack(result)


def test_n88_window_patches_match_reflection_and_preserve_order(pages):
    cache, arrays = pages
    coordinates = [('large', 16, 16), ('small', 0, 0), ('large', 0, 69),
                   ('large', 43, 53), ('single', 0, 0), ('large', 16, 16),
                   ('large', -1, 70), ('large', 44, 54)]
    rows = pd.DataFrame([{'dataset_id': 'dataset', 'page': page, 'y': y, 'x': x}
                         for page, y, x in coordinates])
    expected = np.stack([reference_patch(arrays[page], y, x) for page, y, x in coordinates])
    np.testing.assert_array_equal(cache.patches(rows), expected)
    key = ('dataset', 'large')
    assert all(np.shares_memory(cache.views[key][name], cache.data[key][name])
               and not cache.views[key][name].flags.writeable for name in builder.CHANNELS)
    assert ('dataset', 'small') not in cache.views
    assert ('dataset', 'single') not in cache.views
    np.testing.assert_array_equal(cache.data[key]['observed'], arrays['large']['observed'])
    np.testing.assert_array_equal(cache.data[key]['mask_depth'], arrays['large']['mask_depth'])


def test_n88_window_views_follow_page_cache_eviction(pages, monkeypatch):
    cache, _ = pages
    monkeypatch.setattr(training, 'MEMMAPPED_PAGES', 1)
    def row(page, y, x):
        return pd.DataFrame([{'dataset_id': 'dataset', 'page': page, 'y': y, 'x': x}])
    cache.patches(row('large', 20, 20))
    assert ('dataset', 'large') in cache.views
    cache.patches(row('small', 0, 0))
    assert ('dataset', 'large') not in cache.data
    assert ('dataset', 'large') not in cache.views
    cache.patches(row('large', 20, 20))
    assert ('dataset', 'large') in cache.views


def test_premove_channels_are_included_in_n88_patches(pages):
    cache, _ = pages
    key = ('dataset', 'large')
    shape = (60, 70)
    values = np.zeros(shape, np.float32)
    available = np.zeros(shape, np.uint8)
    values[20, 20], available[20, 20] = 0.8, 1
    cache.extra_channels[key] = {'p_remove_value': values, 'p_remove_available': available}
    cache.channels = (*builder.CHANNELS, 'p_remove_value', 'p_remove_available')
    patches = cache.patches(pd.DataFrame([{'dataset_id': key[0], 'page': key[1], 'y': 20, 'x': 20}]))
    assert patches.shape == (1, 14, 33, 33)
    assert patches[0, 12, 16, 16] == pytest.approx(0.8)
    assert patches[0, 13, 16, 16] == 1


def test_n88_prefetch_pins_inputs_and_labels_on_worker(monkeypatch):
    import sys
    import threading
    from types import SimpleNamespace

    pinned = []
    class Tensor:
        def __init__(self, value):
            self.value = value
        def pin_memory(self):
            pinned.append(threading.get_ident())
            return self
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(from_numpy=Tensor))
    monkeypatch.setattr(training, 'BATCH_SIZE', 2)
    frame = pd.DataFrame({'label': [0, 1, 0]})
    pages = SimpleNamespace(patches=lambda rows: rows.index.to_numpy())
    batches = list(training._prefetched(pages, frame, np.array([2, 1, 0])))
    assert [start for start, _ in batches] == [0, 2]
    np.testing.assert_array_equal(batches[0][1][0].value, [2, 1])
    np.testing.assert_array_equal(batches[0][1][1].value, [0, 1])
    np.testing.assert_array_equal(batches[1][1][1].value, [0])
    assert len(pinned) == 4 and all(thread != threading.get_ident() for thread in pinned)


@pytest.mark.parametrize('y,x', [(20, 20), (0, 0)])
def test_n88_window_patches_reject_nonfinite_values(pages, y, x):
    cache, _ = pages
    arrays = cache.get('dataset', 'large')
    altered = dict(arrays)
    altered['p_annotation'] = np.full((60, 70), np.nan, np.float32)
    cache.data[('dataset', 'large')] = altered
    rows = pd.DataFrame([{'dataset_id': 'dataset', 'page': 'large', 'y': y, 'x': x}])
    with pytest.raises(ValueError, match='Non-finite'):
        cache.patches(rows)


def test_n88_final_loss_only_and_gpu_lock(monkeypatch):
    import contextlib
    import sys
    import types

    calls = {'locked': False, 'syncs': 0, 'steps': 0, 'reads': 0}
    @contextlib.contextmanager
    def lane(cancelled):
        assert not calls['locked']
        calls['locked'] = True
        try:
            yield
        finally:
            calls['locked'] = False

    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)
        def to(self, device, non_blocking=False):
            assert calls['locked']
            assert non_blocking
            return self
        def backward(self):
            assert calls['locked']
        def __float__(self):
            raise AssertionError('Batch loss must not be read back directly')
    class Model:
        def __init__(self, **kwargs):
            assert calls['locked']
        def to(self, device):
            assert calls['locked']
            return self
        def parameters(self):
            return []
        def train(self):
            pass
        def __call__(self, inputs):
            assert calls['locked']
            return inputs
    class Optimizer:
        def __init__(self, *args, **kwargs):
            pass
        def zero_grad(self, **kwargs):
            pass
        def step(self):
            calls['steps'] += 1
    class Event:
        def __init__(self, enable_timing):
            pass
        def record(self):
            assert calls['locked']
        def elapsed_time(self, other):
            assert calls['reads'] >= 1
            return 1.0
    class Losses:
        def __init__(self, torch):
            self.values = []
        def add(self, loss, size):
            self.values.append((float(loss.value), size))
        def mean(self):
            assert calls['locked']
            calls['reads'] += 1
            return sum(value * size for value, size in self.values) / sum(size for _, size in self.values)
    def synchronize():
        assert calls['locked']
        calls['syncs'] += 1

    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=synchronize, Event=Event)
    torch.device = lambda name: types.SimpleNamespace(type=name)
    torch.manual_seed = lambda seed: None
    torch.float32 = np.float32
    torch.as_tensor = lambda values, **kwargs: Tensor(values)
    torch.from_numpy = Tensor
    torch.optim = types.SimpleNamespace(AdamW=Optimizer)
    torch.nn = types.SimpleNamespace(CrossEntropyLoss=lambda **kwargs: (
        lambda inputs, labels: Tensor(calls['steps'] + 1)))
    operator = types.ModuleType('app.a5_n88_operator')
    operator.Notebook88CNN = Model
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'app.a5_n88_operator', operator)
    monkeypatch.setattr(training, 'gpu_lane', lane)
    monkeypatch.setattr(training, 'CudaLossAccumulator', Losses)
    monkeypatch.setattr(training, 'BATCH_SIZE', 2)
    monkeypatch.setattr(training, 'LIVE_INTERVAL', 0)
    monkeypatch.setattr(training, '_prefetched', lambda pages, frame, order: (
        (start, (Tensor(np.zeros(min(2, len(order) - start))),
                 Tensor(frame.label.to_numpy()[order[start:start + 2]])))
        for start in range(0, len(order), 2)))
    frame = pd.DataFrame({'label': [0, 1, 0, 1, 0]})
    pages = types.SimpleNamespace(fetches=0, fetch_seconds=0, channels=builder.CHANNELS)
    updates, timings = [], []
    training._train_model(frame, pages, np.arange(5), 1, lambda: False,
                          lambda **fields: updates.append(fields), 'fold_1', timings.append)
    assert calls == {'locked': False, 'syncs': 1, 'steps': 3, 'reads': 1}
    assert updates[-1]['loss'] == pytest.approx((2 * 1 + 2 * 2 + 3) / 5)
    assert timings[0]['cuda_profile_batches'] == 1


def test_n88_releases_gpu_lock_only_after_sync_on_failure(monkeypatch):
    import contextlib
    import sys
    import types

    events = []
    @contextlib.contextmanager
    def lane(cancelled):
        events.append('acquire')
        try:
            yield
        finally:
            events.append('release')
    def fail(*args):
        raise ValueError('failed')
    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: events.append('sync'))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(training, 'gpu_lane', lane)
    monkeypatch.setattr(training, '_train_model_locked', fail)
    with pytest.raises(ValueError, match='failed'):
        training._train_model(None, None, None, 1, lambda: False, None, 'fold_1')
    assert events == ['acquire', 'sync', 'release']


def test_n88_status_upload_does_not_block_training_and_final_write_is_last(monkeypatch):
    import json
    import sys
    import threading
    import time
    import types

    entered, release, trained, final_written = (threading.Event() for _ in range(4))
    writes = []
    class Storage:
        def put_object(self, *, Bucket, Key, Body):
            state = json.loads(Body)
            if not writes:
                entered.set()
                assert release.wait(5)
            writes.append(state)
            if state['state'] == 'completed':
                final_written.set()
    def train(s3, bucket, cohort, rid, cancelled, report):
        report(stage='training', batch=1, event='first')
        assert entered.wait(5)
        report(stage='training', batch=2, event='second')
        trained.set()
        return {'result': 'ok'}
    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(training, '_jobs', {})
    monkeypatch.setattr(training, '_stops', {})
    monkeypatch.setattr(training, '_completed', lambda *args: None)
    monkeypatch.setattr(training, 'train', train)
    s3 = Storage()
    try:
        job = training.start(s3, 'bucket', 'cohort')
        assert trained.wait(5)
        with training._guard:
            assert training._jobs[job['run_id']]['state'] == 'running'
            assert training._jobs[job['run_id']]['batch'] == 2
        with pytest.raises(RuntimeError, match='already running'):
            training.start(s3, 'bucket', 'cohort')
    finally:
        release.set()
    assert final_written.wait(5)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with training._guard:
            if training._jobs[job['run_id']]['state'] == 'completed':
                break
        threading.Event().wait(.01)
    assert training._jobs[job['run_id']]['state'] == 'completed'
    assert writes[0]['log'][-1]['message'] == 'first'
    assert writes[-1]['state'] == 'completed'
    assert writes[-1]['batch'] == 2


def test_n88_final_status_upload_failure_is_visible(monkeypatch, caplog):
    import sys
    import threading
    import time
    import types

    failed = threading.Event()
    class Storage:
        def put_object(self, **kwargs):
            failed.set()
            raise OSError('status unavailable')
    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(training, '_jobs', {})
    monkeypatch.setattr(training, '_stops', {})
    monkeypatch.setattr(training, '_completed', lambda *args: None)
    monkeypatch.setattr(training, 'train', lambda *args: {'result': 'ok'})
    s3 = Storage()
    job = training.start(s3, 'bucket', 'cohort')
    assert failed.wait(5)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with training._guard:
            if training._jobs[job['run_id']]['state'] == 'completed':
                break
        threading.Event().wait(.01)
    status = training.status(s3, 'bucket', job['run_id'])
    assert status['state'] == 'completed'
    assert status['status_upload_error'] == 'OSError: status unavailable'
    assert 'Failed to upload N88 training status' in caplog.text


def test_n88_cuda_loss_and_model_match_synchronous_reference(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    monkeypatch.setenv('MUSIC_GPU_LOCK_PATH', str(tmp_path / 'gpu.lock'))
    monkeypatch.setattr(training, 'BATCH_SIZE', 2)
    monkeypatch.setattr(training, 'LIVE_INTERVAL', float('inf'))
    frame = pd.DataFrame({'label': [0, 1, 0, 1, 0]})
    class Pages:
        fetches = 0
        fetch_seconds = 0
        def patches(self, rows):
            return np.zeros((len(rows), len(builder.CHANNELS), 33, 33), dtype=np.float32)
    updates = []
    model = training._train_model(frame, Pages(), np.arange(5), 1, lambda: False,
                                  lambda **fields: updates.append(fields), 'fold_1')

    class SynchronousLoss:
        def __init__(self, torch):
            self.total = self.count = 0
        def add(self, loss, size):
            self.total += float(loss.detach()) * size
            self.count += size
        def mean(self):
            return self.total / self.count
    monkeypatch.setattr(training, 'CudaLossAccumulator', SynchronousLoss)
    reference_updates = []
    reference = training._train_model(frame, Pages(), np.arange(5), 1, lambda: False,
                                      lambda **fields: reference_updates.append(fields), 'fold_1')
    assert updates[-1]['loss'] == pytest.approx(reference_updates[-1]['loss'], rel=1e-6)
    for key in model.state_dict():
        torch.testing.assert_close(model.state_dict()[key], reference.state_dict()[key], rtol=1e-5, atol=1e-6)
