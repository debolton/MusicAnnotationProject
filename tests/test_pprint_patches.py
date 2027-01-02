import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def trainer(monkeypatch):
    torch = types.ModuleType('torch')
    nn = types.ModuleType('torch.nn')
    nn.Module = object
    torch.nn = nn
    torch.from_numpy = lambda array: array
    utils = types.ModuleType('torch.utils')
    data = types.ModuleType('torch.utils.data')
    data.Dataset = object
    data.DataLoader = object
    for name, module in [('torch', torch), ('torch.nn', nn),
                         ('torch.utils', utils), ('torch.utils.data', data)]:
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).resolve().parents[1] / 'app/pprint_training/pprint_trainer.py'
    spec = importlib.util.spec_from_file_location('app.pprint_training._test_trainer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pprint_window_patches_match_reference_and_keep_order(trainer):
    rng = np.random.default_rng(42)
    arrays = {name: rng.random((7, 9), dtype=np.float32) for name in trainer.CHANNELS}
    arrays['obs'] *= 255
    arrays['norm'] *= 255
    padded = trainer.padded(arrays)
    ys = np.array([6, 0, 3, 0, 6])
    xs = np.array([8, 0, 4, 0, 0])
    expected = np.stack([
        np.stack([padded[name][y:y + 33, x:x + 33] for name in trainer.CHANNELS])
        for y, x in zip(ys, xs)
    ])
    actual = trainer.patches(padded, ys, xs)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32
    assert trainer.patches(padded, [], []).shape == (0, 11, 33, 33)


def test_pprint_window_patches_preserve_coordinate_and_finiteness_checks(trainer):
    arrays = {name: np.ones((35, 36), dtype=np.float32) for name in trainer.CHANNELS}
    with pytest.raises(ValueError, match='outside padded page'):
        trainer.patches(arrays, [-1], [0])
    with pytest.raises(ValueError, match='outside padded page'):
        trainer.patches(arrays, [0], [4])
    arrays['obs'][0, 0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite patch'):
        trainer.patches(arrays, [0], [0])


def test_collator_preserves_order_for_single_and_mixed_pages(trainer, monkeypatch):
    import pandas as pd

    frame = pd.DataFrame({'dataset_id': ['d'] * 3, 'page': ['a', 'b', 'a'],
                          'y': [0, 1, 2], 'x': [0, 0, 0], 'label': [1, 0, 1]})
    dataset = trainer.IndexDataset(frame)
    class Provider:
        def get_patches(self, ds, page, ys, xs):
            return np.broadcast_to(ys[:, None, None, None], (len(ys), 11, 33, 33)).copy()
    monkeypatch.setattr(trainer.torch, 'empty',
                        lambda shape, dtype: np.empty(shape, dtype=dtype), raising=False)
    monkeypatch.setattr(trainer.torch, 'float32', np.float32, raising=False)
    collate = trainer.batch_collator(dataset, Provider())
    for indices in ([2, 0], [2, 1, 0]):
        x, y = collate(indices)
        np.testing.assert_array_equal(x[:, 0, 0, 0], frame.y.to_numpy()[indices])
        np.testing.assert_array_equal(y, frame.label.to_numpy()[indices])


def test_pprint_final_loss_readback_is_not_live(trainer, monkeypatch):
    import contextlib
    import pandas as pd

    calls = {'locked': False, 'syncs': 0, 'steps': 0, 'reads': 0, 'acquires': 0}
    clock = [0.0]
    @contextlib.contextmanager
    def lane():
        assert not calls['locked']
        calls['locked'] = True
        calls['acquires'] += 1
        try:
            yield
        finally:
            calls['locked'] = False

    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)
        def to(self, device, **kwargs):
            assert calls['locked']
            assert kwargs['non_blocking'] is True
            return self
        def __len__(self):
            return len(self.value)
        def backward(self):
            assert calls['locked']
        def __float__(self):
            raise AssertionError('Batch loss must not be read back directly')
    class Model:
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
            assert calls['locked']
            calls['steps'] += 1
            clock[0] += 3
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
    def synchronize(device):
        assert calls['locked']
        calls['syncs'] += 1

    torch = trainer.torch
    torch.cuda = types.SimpleNamespace(synchronize=synchronize, Event=Event)
    torch.optim = types.SimpleNamespace(AdamW=Optimizer)
    torch.float32 = np.float32
    torch.tensor = lambda value, **kwargs: Tensor(value)
    trainer.nn.CrossEntropyLoss = lambda **kwargs: lambda inputs, labels: Tensor(calls['steps'] + 1)
    monkeypatch.setattr(trainer, 'TopologyCNN', Model)
    monkeypatch.setattr(trainer, 'CudaLossAccumulator', Losses)
    monkeypatch.setattr(trainer, 'seed', lambda: None)
    monkeypatch.setattr(trainer.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(trainer, 'prefetch_cpu_batches',
                        lambda loader, max_prefetch: contextlib.nullcontext(loader))
    batches = [(Tensor(np.zeros(size)), Tensor(np.zeros(size))) for size in (2, 2, 1)]
    def loader(*args, **kwargs):
        assert kwargs['pin_memory'] is True
        return batches
    monkeypatch.setattr(trainer, 'DataLoader', loader)
    frame = pd.DataFrame({'dataset_id': ['d'] * 5, 'page': ['p'] * 5,
                          'y': [0] * 5, 'x': [0] * 5, 'label': [0, 1, 0, 1, 0]})
    class Provider:
        def __init__(self):
            self.snapshots = iter([{'page_cache_hits': 2, 'page_load_seconds': 1.0},
                                   {'page_cache_hits': 5, 'page_load_seconds': 1.25}])
        def cache_stats(self):
            return next(self.snapshots)
    updates, timings = [], []
    _, history = trainer.train_fold(
        frame, Provider(), 'cuda', 1, 2, gpu_guard=lane,
        on_batch=lambda *args: None, on_diagnostics=timings.append)
    assert updates == []
    assert history[0]['mean_loss'] == pytest.approx((2 * 1 + 2 * 2 + 3) / 5)
    assert calls['locked'] is False
    assert calls['acquires'] == 2  # model setup and one complete epoch
    assert calls['syncs'] == 3  # setup, epoch entry, and epoch release
    assert calls['steps'] == 3
    assert calls['reads'] == 1
    assert timings[-1]['cuda_profile_batches'] == 1
    assert timings[-1]['page_cache_hits'] == 3
    assert timings[-1]['page_load_seconds'] == .25

    def cancel_after_batch(epoch, done, total, phase):
        if done == 1:
            raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError, match='cancelled'):
        trainer.train_fold(frame, None, 'cuda', 1, 2, gpu_guard=lane,
                           on_batch=cancel_after_batch)
    assert calls['locked'] is False
    assert calls['syncs'] == 6


def test_pprint_releases_gpu_lock_only_after_sync_on_failure(trainer):
    import contextlib

    events = []
    @contextlib.contextmanager
    def lane():
        events.append('acquire')
        try:
            yield
        finally:
            events.append('release')
    trainer.torch.cuda = types.SimpleNamespace(synchronize=lambda device: events.append('sync'))
    with pytest.raises(ValueError, match='failed'):
        with trainer.guarded_gpu('cuda', lane):
            raise ValueError('failed')
    assert events == ['acquire', 'sync', 'release']


def test_pprint_cuda_loss_and_model_match_synchronous_reference(monkeypatch, tmp_path):
    import pandas as pd
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from app.pprint_training import pprint_trainer
    from app.pprint_training.pprint_gpu_lane import gpu_lane

    monkeypatch.setenv('MUSIC_GPU_LOCK_PATH', str(tmp_path / 'gpu.lock'))
    frame = pd.DataFrame({'dataset_id': ['d'] * 5, 'page': ['p'] * 5,
                          'y': [0, 1, 2, 3, 4], 'x': [0] * 5, 'label': [0, 1, 0, 1, 0]})
    arrays = {name: np.ones((5, 5), dtype=np.float32) for name in pprint_trainer.CHANNELS}
    provider = lambda dataset, page: pprint_trainer.padded(arrays)
    guard = lambda: gpu_lane()
    model, history = pprint_trainer.train_fold(frame, provider, 'cuda', 1, 2, gpu_guard=guard)

    pprint_trainer.seed()
    dataset = pprint_trainer.IndexDataset(frame)
    with pprint_trainer.guarded_gpu('cuda', guard):
        reference = pprint_trainer.TopologyCNN().to('cuda')
        opt = torch.optim.AdamW(reference.parameters(), lr=.001, weight_decay=.0001)
        counts = np.bincount(dataset.labels, minlength=2)
        weight = torch.tensor(counts.sum() / counts, dtype=torch.float32, device='cuda')
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    sampler = pprint_trainer.PageBatchSampler(dataset, 2, seed=42)
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=sampler, num_workers=0,
        collate_fn=pprint_trainer.batch_collator(dataset, provider), pin_memory=True)
    total = 0.
    reference.train()
    for x, y in loader:
        with pprint_trainer.guarded_gpu('cuda', guard):
            torch.cuda.synchronize('cuda')
            x = x.to('cuda', non_blocking=True)
            y = y.to('cuda', non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(reference(x), y)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(y)
    assert history[0]['mean_loss'] == pytest.approx(total / len(dataset), rel=1e-6)
    for key in model.state_dict():
        torch.testing.assert_close(model.state_dict()[key], reference.state_dict()[key], rtol=1e-5, atol=1e-6)


def test_prepared_patches_wait_on_event_instead_of_regathering(trainer):
    events = []
    class Current:
        def wait_event(self, event):
            events.append(('wait', event))
    current = Current()
    class Out:
        device = 'cuda:0'
        def record_stream(self, stream):
            events.append(('record', stream))
    trainer.torch.cuda = types.SimpleNamespace(current_stream=lambda device: current)
    request = trainer.PatchRequest(provider=None, parts=[], count=3)
    out = Out()
    request.ready = (out, 'event')
    assert request.to('cuda') is out
    assert events == [('wait', 'event'), ('record', current)]
    assert request.ready is None


def test_make_optimizer_uses_fused_adamw_only_on_cuda(trainer, monkeypatch):
    seen = []
    trainer.torch.optim = types.SimpleNamespace(
        AdamW=lambda params, **kwargs: seen.append(kwargs) or kwargs)
    model = types.SimpleNamespace(parameters=lambda: [])
    trainer.make_optimizer(model, 'cuda')
    trainer.make_optimizer(model, 'cpu')
    monkeypatch.setenv('PPRINT_FUSED_ADAMW', '0')
    trainer.make_optimizer(model, 'cuda')
    assert [kwargs.get('fused') for kwargs in seen] == [True, None, None]
