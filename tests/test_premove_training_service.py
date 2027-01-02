import json

import numpy as np
import pandas as pd
import pytest

from app.premove_training import premove_spec as spec
from app.premove_training import premove_training_service as service


def synthetic(groups=10, per_group=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(groups):
        for k in range(per_group):
            remove = k % 3 != 0
            row = {name: rng.normal() for name in spec.PREDICTOR_ALLOWLIST}
            row['p_print'] = rng.uniform(0, .1) if remove else rng.uniform(.9, 1)
            rows.append({**row, 'page': f'p{g}', 'source_group': f'g{g}', 'y': k // 6, 'x': k % 6,
                         'label': 0 if remove else 1, 'safe_remove': int(remove)})
    return pd.DataFrame(rows)


def test_folds_never_split_a_source_group():
    frame = synthetic()
    folds = service.fold_assignment(frame.source_group, 5)
    assert frame.groupby('source_group').apply(lambda d: folds[d.index].tolist().count(folds[d.index[0]]) == len(d)).all()


def test_oof_policy_removes_only_runs_and_reports_false_removes():
    frame = synthetic()
    folds, raw, calibrated = service.grouped_oof(frame, 5)
    assert set(folds) == set(range(5)) and calibrated.min() >= 0 and calibrated.max() <= 1
    evaluation = service.evaluate(frame, calibrated)
    pooled = evaluation['challenger_b1']['pooled']
    assert pooled['correct_remove'] > 300 and pooled['false_remove'] <= 3
    assert evaluation['challenger_b1']['status'] == 'EVALUATED'
    assert evaluation['incumbent_b0']['status'] == 'FROZEN_INCUMBENT_EVALUATED'
    assert evaluation['thresholds_frozen'] is False and set(evaluation['challenger_b1']['by_group']) == set(frame.source_group)


def test_grouped_oof_reuses_saved_folds_without_refitting():
    frame = synthetic()
    folds, raw, calibrated = service.grouped_oof(frame, 5)
    saved = {fold: raw[folds == fold] for fold in range(5)}
    models = []
    def should_not_fit(train, test):
        raise AssertionError('A verified fold should not be refit')
    resumed_folds, resumed_raw, resumed_calibrated = service.grouped_oof(
        frame, 5, fit_predict=should_not_fit, resume_raw=saved, models=models)
    assert np.array_equal(resumed_folds, folds)
    assert np.array_equal(resumed_raw, raw)
    assert np.array_equal(resumed_calibrated, calibrated)
    assert models == [None] * 5


def test_b1_records_only_new_fold_fit_timings():
    frame = synthetic()
    folds = service.fold_assignment(frame.source_group, 5)
    observed = []
    service.grouped_oof(frame, 5, fit_predict=lambda train, test: np.full(len(test), .5),
                        resume_raw={0: np.full(sum(folds == 0), .5)},
                        fit_timing=lambda fold, seconds: observed.append((fold, seconds)))
    assert [fold for fold, _ in observed] == [1, 2, 3, 4]
    assert all(seconds >= 0 for _, seconds in observed)


def test_b1_training_persists_fold_and_whole_model_timing(monkeypatch):
    import io
    from botocore.exceptions import ClientError
    from app import training_timing

    frame = synthetic().assign(dataset_id='d', candidate_id=lambda d: np.arange(len(d)))
    monkeypatch.setattr(service, 'load_frame', lambda *args: (
        {'enough_groups_for_grouped_oof': True}, frame))
    monkeypatch.setattr(service, 'saved', lambda *args: None)
    monkeypatch.setattr(service, '_read_fold', lambda *args: None)
    monkeypatch.setattr(service, '_save_fold', lambda *args: None)
    monkeypatch.setattr(service, 'publish', lambda *args: None)
    def fit_predict(frame, models):
        def fit(train, test):
            models.append(object())
            return np.full(len(test), .5)
        return fit
    monkeypatch.setattr(service, 'b1_fit_predict', fit_predict)
    monkeypatch.setattr(service, 'new_model', lambda: type('Model', (), {
        'fit': lambda self, x, y: self})())

    class Storage:
        def __init__(self):
            self.objects = {}
        def get_object(self, *, Bucket, Key):
            if Key not in self.objects:
                raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
            raw = self.objects[Key]
            return {'Body': io.BytesIO(raw), 'ContentLength': len(raw)}
        def put_object(self, *, Bucket, Key, Body, **kwargs):
            self.objects[Key] = Body
        def list_objects_v2(self, *, Bucket, Prefix, MaxKeys):
            return {'Contents': [{'Key': key} for key in self.objects if key.startswith(Prefix)],
                    'IsTruncated': False}

    s3 = Storage()
    updates = []
    result = service.train_oof(s3, 'bucket', 'a' * 64, report=lambda **fields: updates.append(fields))
    records = training_timing.read(s3, 'bucket', service.RUNS + result['run_id'] + '/timings/')['records']
    assert len(records) == 11
    assert {record['fold'] for record in records if record['training_phase'] == 'oof'} == set(range(1, 11))
    assert records[-1]['training_phase'] == 'whole_model'
    assert len({record['attempt_id'] for record in records}) == 1
    assert len([update for update in updates if 'training_timing_last_epoch' in update]) == 11
    whole = next(update for update in updates if update.get('stage') == 'training_whole_model')
    assert whole['training_phase'] == 'whole_model' and whole['fold'] is None
    assert whole['batch'] == whole['batches'] == 0


def test_singleton_candidates_are_not_removed():
    frame = pd.DataFrame({'page': 'p', 'source_group': 'g', 'y': [0, 5, 9, 9], 'x': [0, 5, 3, 4],
                          'label': 0, 'safe_remove': 0})
    removed, region = service.region_policy(frame, np.ones(4), 0.9)
    assert removed.tolist() == [False, False, True, True] and region[2] == region[3]


def test_patches_are_centred_and_padded_with_paper():
    frame = pd.DataFrame({'dataset_id': 'd', 'page': 'p', 'y': [0, 4], 'x': [0, 5], 'p_print': [1.0, 0.0],
                          'label': 0, 'source_group': 'g'})
    page = np.zeros((10, 10), np.uint8)
    stacks = service.page_stacks(frame, {('d', 'p'): page})
    patches = service.gather(frame, service.patch_views(stacks), np.array([0, 1]))
    c = service.PATCH // 2
    assert patches.shape == (2, 3, 33, 33)
    assert patches[0, 1, c, c] == 1 and patches[0, 2, c, c] == 1 and patches[1, 1, c, c] == 1
    assert patches[0, 0, 0, 0] == 1 and patches[0, 0, c, c] == 0


def test_window_gather_matches_reference_for_shuffled_repeated_and_edge_candidates():
    rng = np.random.default_rng(42)
    pages = {('a', 'p'): np.arange(256, dtype=np.uint8).reshape(16, 16),
             ('b', 'p'): rng.integers(0, 256, (8, 12), dtype=np.uint8)}
    frame = pd.DataFrame({
        'dataset_id': ['a', 'b', 'a', 'b', 'a'],
        'page': ['p'] * 5, 'y': [0, 7, 15, 0, 8], 'x': [0, 11, 15, 0, 7],
        'p_print': [0, 1, .5, .25, .75],
    })
    stacks = service.page_stacks(frame, pages)
    views = service.patch_views(stacks)
    assert all(np.shares_memory(views[key], stacks[key]) and not views[key].flags.writeable for key in stacks)
    index = np.array([3, 0, 4, 1, 0, 2])
    expected = []
    for i in index:
        row = frame.iloc[i]
        stack = stacks[(row.dataset_id, row.page)]
        expected.append((stack[:, row.y:row.y + service.PATCH, row.x:row.x + service.PATCH] / 255.0)
                        .astype(np.float32))
    actual = service.gather(frame, views, index)
    np.testing.assert_array_equal(actual, np.stack(expected))
    assert actual.dtype == np.float32
    assert service.gather(frame, views, np.array([], dtype=int)).shape == (0, 3, 33, 33)


def test_window_gather_rejects_negative_coordinates():
    import pytest
    frame = pd.DataFrame({'dataset_id': ['d'], 'page': ['p'], 'y': [-1], 'x': [0]})
    with pytest.raises(ValueError, match='nonnegative'):
        service.gather(frame, {}, np.array([0]))


def test_t1_runs_end_to_end(monkeypatch):
    import pytest
    torch = pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    frame = synthetic(groups=4, per_group=40).assign(dataset_id='d')
    pages = {('d', f'p{g}'): np.full((20, 20), 255, np.uint8) for g in range(4)}
    timings, updates = [], []
    scores = service.t1_fit_predict(frame, pages, epochs=1, timing=timings.append,
                                    report=lambda **fields: updates.append(fields))(
        np.arange(80), np.arange(80, 160))
    assert scores.shape == (80,) and ((scores >= 0) & (scores <= 1)).all()
    assert timings[0]['timings_overlap'] is False
    assert 'batch_wait_seconds' not in timings[0]
    assert [(u['batch'], u['batches']) for u in updates if 'batch' in u] == [(0, 1), (1, 1)]


def test_t1_mixed_precision_runs_on_cuda():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    frame = synthetic(groups=4, per_group=40).assign(dataset_id='d')
    pages = {('d', f'p{g}'): np.full((20, 20), 255, np.uint8) for g in range(4)}
    timings, models = [], []
    scores = service.t1_fit_predict(frame, pages, epochs=1, timing=timings.append, models=models,
                                    mixed_precision=True)(np.arange(80), np.arange(80, 160))
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    assert all(torch.isfinite(value).all() for value in models[0].values())
    assert timings[0]['mixed_precision'] is True


def test_t1_batch_progress_tracks_batches_without_loss(monkeypatch):
    updates = []
    progress = service.t1_batch_progress(lambda **fields: updates.append(fields), 1, 3)
    progress(1)
    progress(2)
    progress(3)
    service.t1_batch_progress(lambda **fields: updates.append(fields), 2, 3)
    assert [(u['epoch'], u['batch'], u['batches']) for u in updates] == [
        (1, 0, 3), (1, 1, 3), (1, 2, 3), (2, 0, 3)]
    assert all('latest_loss' not in update and 'loss_is_live' not in update for update in updates)


def test_t1_cuda_profile_samples_and_aggregates_stream_intervals():
    class Event:
        def __init__(self, number):
            self.number = number
            self.recorded = False
        def record(self):
            self.recorded = True
        def synchronize(self):
            raise AssertionError('Profiling must not synchronize individual batches')
        def elapsed_time(self, other):
            assert self.recorded and other.recorded
            return (other.number - self.number) * 10

    class Cuda:
        def __init__(self):
            self.events = []
        def Event(self, enable_timing):
            assert enable_timing
            event = Event(len(self.events))
            self.events.append(event)
            return event

    cuda = Cuda()
    profile = service._T1CudaProfile(cuda)
    for batch in (1, 2, 65):
        profile.start(batch)
        profile.transfer_complete()
        for index in (2, 3, 4, 5):
            profile.mark(index)
        profile.finish()
    assert len(cuda.events) == 12
    assert profile.fields() == {
        'cuda_profile_batches': 2, 'cuda_profile_interval_batches': 64,
        'cuda_profile_transfer_stream_seconds': .02,
        'cuda_profile_forward_stream_seconds': .02,
        'cuda_profile_backward_stream_seconds': .02, 'cuda_profile_optimizer_stream_seconds': .02,
    }


@pytest.mark.parametrize('with_timing', [False, True])
@pytest.mark.parametrize('mixed_precision', [False, True])
def test_t1_cuda_training_reads_weighted_loss_once_per_epoch(monkeypatch, with_timing, mixed_precision):
    import contextlib
    import sys
    import types

    calls = {'device_sync': 0, 'event_sync': 0, 'steps': 0, 'readbacks': 0}
    amp_calls = []
    clock = [0.0]
    monkeypatch.setattr(service.time, 'perf_counter', lambda: clock[0])
    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)
        def to(self, device=None, dtype=None, non_blocking=False):
            if dtype is not None:
                return Tensor(self.value.astype(dtype))
            assert device == 'cuda'
            if getattr(self, 'pinned', False):
                assert non_blocking
            return self
        def pin_memory(self):
            self.pinned = True
            return self
        def detach(self):
            return Tensor(self.value)
        def __getitem__(self, index):
            return Tensor(self.value[index])
        def sum(self):
            return Tensor(self.value.sum())
        def mean(self):
            return Tensor(self.value.mean())
        def __mul__(self, other):
            return Tensor(self.value * other)
        def __add__(self, other):
            return Tensor(self.value + other.value)
        def squeeze(self, axis):
            return Tensor(self.value.squeeze(axis))
        def backward(self):
            clock[0] += .004
        def cpu(self):
            return self
        def numpy(self):
            return self.value
        def __len__(self):
            return len(self.value)
        def __float__(self):
            assert calls['steps'] == 2
            calls['readbacks'] += 1
            clock[0] += .006
            return float(self.value)
    class Model:
        def __init__(self, *args):
            pass
        def to(self, device):
            return self
        def train(self):
            pass
        def eval(self):
            pass
        def parameters(self):
            return []
        def __call__(self, x):
            clock[0] += .003
            return Tensor(np.zeros((len(x), 1), np.float32))
    class Optimizer:
        def __init__(self, *args, **kwargs):
            pass
        def zero_grad(self):
            pass
        def step(self):
            calls['steps'] += 1
            clock[0] += .005
    class Event:
        def __init__(self, enable_timing):
            assert enable_timing
        def record(self):
            pass
        def synchronize(self):
            calls['event_sync'] += 1
            clock[0] += .007
        def elapsed_time(self, other):
            assert calls['readbacks'] == 1
            return 1.0
    class Scaler:
        def __init__(self, device):
            assert device == 'cuda'
            amp_calls.append('create')
        def scale(self, loss):
            amp_calls.append('scale')
            return loss
        def step(self, optimizer):
            amp_calls.append('step')
            optimizer.step()
        def update(self):
            amp_calls.append('update')
    def autocast(*, device_type, dtype):
        assert device_type == 'cuda' and dtype == np.float16
        amp_calls.append('autocast')
        return contextlib.nullcontext()
    def synchronize():
        calls['device_sync'] += 1
        clock[0] += .006
    cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=synchronize, Event=Event,
                                 get_device_name=lambda device: 'fake CUDA')
    nn = types.SimpleNamespace(
        Sequential=Model, Conv2d=lambda *a, **k: None, BatchNorm2d=lambda *a: None,
        ReLU=lambda: None, MaxPool2d=lambda *a: None, AdaptiveAvgPool2d=lambda *a: None,
        Flatten=lambda: None, Linear=lambda *a: None,
        BCEWithLogitsLoss=lambda **k: lambda *a: Tensor(.25 if calls['steps'] == 0 else .75))
    torch = types.ModuleType('torch')
    torch.nn, torch.cuda = nn, cuda
    torch.optim = types.SimpleNamespace(AdamW=Optimizer)
    torch.amp = types.SimpleNamespace(GradScaler=Scaler)
    torch.autocast = autocast
    torch.manual_seed = lambda seed: None
    torch.tensor = lambda value, device: Tensor(value)
    torch.from_numpy = Tensor
    torch.float64 = np.float64
    torch.float16 = np.float16
    torch.stack = lambda tensors: Tensor(np.stack([tensor.value for tensor in tensors]))
    torch.no_grad = contextlib.nullcontext
    torch.sigmoid = lambda tensor: Tensor(1 / (1 + np.exp(-tensor.value)))
    monkeypatch.setitem(sys.modules, 'torch', torch)
    frame = synthetic(groups=2, per_group=260).assign(dataset_id='d')
    pages = {('d', f'p{g}'): np.full((50, 10), 255, np.uint8) for g in range(2)}
    timings, updates = [], []
    def report(**fields):
        updates.append(fields)
        if fields.get('stage') == 'training_batch':
            clock[0] += .002
    scores = service.t1_fit_predict(frame, pages, epochs=1, timing=timings.append if with_timing else None,
                                    report=report, mixed_precision=mixed_precision)(
        np.arange(513), np.arange(513, 520))
    np.testing.assert_array_equal(scores, np.full(7, .5))
    assert calls == {'device_sync': 0, 'event_sync': 0, 'steps': 2, 'readbacks': 1}
    assert amp_calls == (['create'] + ['autocast', 'scale', 'step', 'update'] * 2 if mixed_precision else [])
    assert next(u['latest_loss'] for u in updates if u.get('stage') == 'epoch_complete') == (512 * .25 + .75) / 513
    if not with_timing:
        assert timings == []
        return
    assert timings[0]['cuda_profile_batches'] == 1
    assert timings[0]['cuda_profile_transfer_stream_seconds'] == .001
    assert timings[0]['cuda_host_forward_seconds'] == .006
    assert timings[0]['cuda_host_backward_seconds'] == .008
    assert timings[0]['cuda_host_optimizer_seconds'] == .01
    assert timings[0]['cuda_loss_readback_seconds'] == .006
    assert timings[0]['mixed_precision'] is mixed_precision
    assert timings[0]['progress_status_callback_seconds'] == .004
    assert 'gpu_compute_seconds' not in timings[0]
    assert 'cuda_host_compute_sync_wait_seconds' not in timings[0]


def test_status_uploads_do_not_block_and_final_status_is_last(monkeypatch):
    import json
    import threading

    entered, release = threading.Event(), threading.Event()
    writes = []
    class Storage:
        def put_object(self, *, Bucket, Key, Body):
            state = json.loads(Body)
            if not writes:
                entered.set()
                assert release.wait(5)
            writes.append(state)

    rid = 'status-test'
    monkeypatch.setitem(service._jobs, rid, {'state': 'running'})
    uploader = service._StatusUploader(Storage(), 'bucket', rid)
    closer = None
    try:
        uploader.submit({'state': 'running', 'batch': 1})
        assert entered.wait(5)
        uploader.submit({'state': 'running', 'batch': 2})
        uploader.submit({'state': 'running', 'batch': 3})
        closer = threading.Thread(target=lambda: uploader.close({'state': 'completed', 'batch': 4}))
        closer.start()
        closer.join(.1)
        assert closer.is_alive()
    finally:
        release.set()
        if closer:
            closer.join(5)
        else:
            uploader.close({'state': 'failed'})
    assert not closer.is_alive()
    assert [(s['state'], s['batch']) for s in writes] == [('running', 1), ('completed', 4)]


def test_status_upload_failure_is_visible_and_later_success_clears_it(monkeypatch, caplog):
    import threading

    failed, retrying, release = threading.Event(), threading.Event(), threading.Event()
    class Job(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            if key == 'status_upload_error':
                failed.set()
    class Storage:
        calls = 0
        def put_object(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise OSError('upload failed')
            retrying.set()
            assert release.wait(5)

    rid = 'failure-test'
    monkeypatch.setitem(service._jobs, rid, Job(state='running'))
    uploader = service._StatusUploader(Storage(), 'bucket', rid)
    try:
        uploader.submit({'state': 'running'})
        assert failed.wait(5)
        uploader.submit({'state': 'running', 'batch': 2})
        assert retrying.wait(5)
        assert service._jobs[rid]['status_upload_error'] == 'OSError: upload failed'
    finally:
        release.set()
        uploader.close({'state': 'completed'})
    assert 'Failed to upload p_remove training status' in caplog.text
    assert 'status_upload_error' not in service._jobs[rid]


def test_final_status_upload_failure_is_visible(monkeypatch, caplog):
    class Storage:
        def put_object(self, **kwargs):
            raise OSError('final upload failed')

    rid = 'final-failure-test'
    monkeypatch.setitem(service._jobs, rid, {'state': 'running'})
    uploader = service._StatusUploader(Storage(), 'bucket', rid)
    uploader.close({'state': 'completed'})
    assert service._jobs[rid]['status_upload_error'] == 'OSError: final upload failed'
    assert 'Failed to upload p_remove training status' in caplog.text
    service._jobs[rid]['state'] = 'completed'
    monkeypatch.setattr(service, 'saved', lambda *args: {'result': 'saved'})
    assert service.status(None, 'bucket', rid)['status_upload_error'] == 'OSError: final upload failed'


def test_job_stays_running_until_final_status_upload_finishes(monkeypatch):
    import json
    import threading
    import time
    import pytest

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

    def train(s3, bucket, cohort_id, arm, cancelled, report, train_cap, epochs, mixed_precision):
        report(stage='training_batch', batch=1)
        assert entered.wait(5)
        report(stage='training_batch', batch=2)
        trained.set()
        return {'gates': {'overall': 'PASS'}}

    monkeypatch.setattr(service, '_jobs', {})
    monkeypatch.setattr(service, '_stops', {})
    monkeypatch.setattr(service, 'run_id', lambda *args: 'job')
    monkeypatch.setattr(service, 'saved', lambda *args: None)
    monkeypatch.setattr(service, 'train_oof', train)
    s3 = Storage()
    try:
        service.start(s3, 'bucket', 'cohort')
        assert trained.wait(5)
        with service._lock:
            assert service._jobs['job']['state'] == 'running'
            assert service._jobs['job']['batch'] == 2
        with pytest.raises(ValueError, match='already running'):
            service.start(s3, 'bucket', 'cohort')
    finally:
        release.set()
    assert final_written.wait(5)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with service._lock:
            if service._jobs['job']['state'] == 'completed':
                break
        threading.Event().wait(.01)
    assert service._jobs['job']['state'] == 'completed'
    assert writes[-1]['state'] == 'completed' and writes[-1]['batch'] == 2


def test_t1_prefetch_prepares_next_batch_during_consumer_work(monkeypatch):
    import sys
    import threading
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(from_numpy=lambda value: value))
    second_started, release = threading.Event(), threading.Event()
    order = np.arange(513)
    labels = order.astype(np.float32)

    def gather(frame, stacks, batch):
        if batch[0] == 512:
            second_started.set()
            if not release.wait(5):
                raise TimeoutError('Consumer did not release the second batch')
        return batch.copy()

    monkeypatch.setattr(service, 'gather', gather)
    with service.prefetch_cpu_batches(service.t1_batches(None, None, order, labels), max_prefetch=1) as batches:
        iterator = iter(batches)
        try:
            x, y, duration = next(iterator)
            assert second_started.wait(5)
            assert x.tolist() == y.tolist() == order[:512].tolist()
            assert duration >= 0
        finally:
            release.set()
        x, y, _ = next(iterator)
        assert x.tolist() == y.tolist() == [512]
        assert list(iterator) == []


def test_t1_pins_inputs_and_labels_in_prefetch_thread(monkeypatch):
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
    monkeypatch.setattr(service, 'gather', lambda frame, views, batch: batch.copy())
    with service.prefetch_cpu_batches(
            service.t1_batches(None, None, np.arange(2), np.array([0., 1.]), pin_memory=True),
            max_prefetch=1) as batches:
        x, labels, _ = next(iter(batches))
        np.testing.assert_array_equal(x.value, [0, 1])
        np.testing.assert_array_equal(labels.value, [0., 1.])
    assert len(pinned) == 2 and all(thread != threading.get_ident() for thread in pinned)


def test_t1_prefetch_propagates_preparation_errors(monkeypatch):
    import sys
    from types import SimpleNamespace
    import pytest
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(from_numpy=lambda value: value))
    def fail(frame, stacks, batch):
        raise ValueError('bad patch')
    monkeypatch.setattr(service, 'gather', fail)
    with pytest.raises(ValueError, match='bad patch'):
        with service.prefetch_cpu_batches(
                service.t1_batches(None, None, np.arange(1), np.zeros(1)), max_prefetch=1) as batches:
            list(batches)


def test_t1_cuda_prefetch_matches_synchronized_serial_training(monkeypatch):
    import contextlib
    import pytest
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    frame = synthetic(groups=2, per_group=260).assign(dataset_id='d')
    pages = {('d', f'p{g}'): np.full((50, 10), 255, np.uint8) for g in range(2)}
    train, test = np.arange(513), np.arange(513, 520)
    timings, updates = [], []
    prefetched = service.t1_fit_predict(frame, pages, epochs=1, timing=timings.append,
                                        report=lambda **fields: updates.append(fields))(train, test)
    monkeypatch.setattr(service, 'prefetch_cpu_batches', lambda batches, max_prefetch: contextlib.nullcontext(batches))
    original_step = torch.optim.AdamW.step
    def synchronized_step(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        torch.cuda.synchronize()
        return result
    monkeypatch.setattr(torch.optim.AdamW, 'step', synchronized_step)
    serial_updates = []
    serial = service.t1_fit_predict(frame, pages, epochs=1,
                                    report=lambda **fields: serial_updates.append(fields))(train, test)
    np.testing.assert_allclose(prefetched, serial, rtol=1e-5, atol=1e-6)
    loss = next(u['latest_loss'] for u in updates if u.get('stage') == 'epoch_complete')
    serial_loss = next(u['latest_loss'] for u in serial_updates if u.get('stage') == 'epoch_complete')
    np.testing.assert_allclose(loss, serial_loss, rtol=1e-5, atol=1e-6)
    assert timings[0]['timings_overlap'] is True
    assert timings[0]['batch_wait_seconds'] >= 0
    assert timings[0]['cuda_profile_batches'] == 1
    assert all(timings[0][field] >= 0 for field in (
        'cuda_profile_transfer_stream_seconds', 'cuda_profile_forward_stream_seconds',
        'cuda_profile_backward_stream_seconds', 'cuda_profile_optimizer_stream_seconds'))
    assert next(u for u in updates if u.get('stage') == 'training_batch')['batches'] == 2
    assert next(u for u in updates if u.get('stage') == 'epoch_complete')['batch'] == 2


def test_wilson_upper_is_above_the_observed_rate():
    assert service.wilson_upper(0, 0) is None
    assert 0.01 < service.wilson_upper(1, 100) < 0.06


def test_gates_fail_on_false_removes_and_flag_unevaluated_gates():
    def m(removed, bad, regions, pages):
        return {'pages': pages, 'removed': removed, 'false_remove': bad, 'correct_remove': removed - bad,
                'remove_coverage': 0.5, 'catastrophic_regions': regions}
    evaluation = {'challenger_b1': {'pooled': m(1000, 20, 3, 9), 'by_group': {'a': m(500, 20, 3, 5), 'b': m(500, 0, 0, 2)}}}
    scored = service.score_gates(evaluation)
    assert scored['overall'] == 'FAIL' and 'catastrophic_regions' in scored['failed']
    status = {r['gate']: r['status'] for r in scored['results']}
    assert status['sparse_hard_negative_false_rate'] == 'NOT_EVALUATED' and status['false_to_true_ratio_per_group'] == 'PASS'


def test_cancelled_oof_stops_before_fitting():
    import pytest
    with pytest.raises(RuntimeError, match='Cancelled'):
        service.grouped_oof(synthetic(), 5, cancelled=lambda: True)


def test_oof_reports_fold_progress():
    seen = []
    service.grouped_oof(synthetic(), 5, report=lambda **f: seen.append(f))
    folds = [f['fold'] for f in seen if f.get('stage') == 'training_fold']
    assert folds == [1, 2, 3, 4, 5] and seen[-1]['stage'] == 'calibrating'


def test_catastrophic_regions_ignore_single_stray_pixels():
    import pandas as pd
    # Region A: 40 pixels, 1 false (stray). Region B: 40 pixels, 5 false (catastrophic).
    frame = pd.DataFrame({'page': 'p', 'source_group': 'g', 'y': 0, 'x': np.arange(100),
                          'label': [0] * 100})
    labels = np.zeros(100, int)
    labels[0] = 1
    labels[50:55] = 1
    frame['label'] = labels
    region = np.full(100, -1)
    region[:40], region[50:90] = 1, 2
    removed = region > 0
    out = service.metrics(frame, removed, region)
    assert out['regions_with_false_remove'] == 2 and out['catastrophic_regions'] == 1
    worst = service.worst_regions(frame, removed, region)
    assert [w['false_pixels'] for w in worst] == [5, 1] and worst[0]['catastrophic'] and not worst[1]['catastrophic']


def test_label_diagnostics_reports_shares_and_reference():
    frame = synthetic()
    report = service.label_diagnostics(frame)
    assert report['candidates'] == len(frame) and abs(sum(report['shares'].values()) - 1) < 1e-9
    assert 0 < report['incumbent_population_remove_share'] < 1


def test_t1_run_id_depends_on_budget():
    assert service.run_id('c', 't1') != service.run_id('c', 't1', 100_000, 3)
    assert service.run_id('c', 'b1') == service.run_id('c', 'b1', 100_000, 3)
    assert service.run_id('c', 't1') != service.run_id('c', 't1', mixed_precision=True)
    assert service.run_id('c', 't1') == service.run_id('c', 't1', mixed_precision=False)


@pytest.mark.parametrize('enabled', [False, True])
def test_resume_preserves_mixed_precision(monkeypatch, enabled):
    metadata = {'cohort_id': 'cohort', 'arm': 't1', 'train_cap': 10000, 'epochs': 3}
    if enabled:
        metadata['mixed_precision'] = True
    monkeypatch.setattr(service, 'recovery_metadata', lambda *args: metadata)
    monkeypatch.setattr(service, 'start', lambda *args: args)
    assert service.resume('s3', 'bucket', 'run') == ('s3', 'bucket', 'cohort', 't1', 10000, 3, enabled)


def test_mixed_precision_is_persisted_before_training(monkeypatch):
    import io
    import json
    from botocore.exceptions import ClientError
    frame = synthetic().assign(dataset_id='d')
    monkeypatch.setattr(service, 'require_gpu', lambda: None)
    monkeypatch.setattr(service, 'load_frame', lambda *args: ({'enough_groups_for_grouped_oof': True}, frame))
    monkeypatch.setattr(service, 'saved', lambda *args: None)
    monkeypatch.setattr(service, '_read_fold', lambda *args: None)
    def stop_after_metadata(*args):
        raise RuntimeError('stop after metadata')
    monkeypatch.setattr(service, 'load_pages', stop_after_metadata)
    class Storage:
        def __init__(self):
            self.objects = {}
        def get_object(self, *, Bucket, Key):
            if Key not in self.objects:
                raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
            raw = self.objects[Key]
            return {'Body': io.BytesIO(raw), 'ContentLength': len(raw)}
        def put_object(self, *, Bucket, Key, Body):
            self.objects[Key] = Body
    storage = Storage()
    with pytest.raises(RuntimeError, match='stop after metadata'):
        service.train_oof(storage, 'bucket', 'cohort', arm='t1', mixed_precision=True)
    rid = service.run_id('cohort', 't1', mixed_precision=True)
    started = json.loads(storage.objects[service.RUNS + rid + '/run_started.json'])
    assert started['mixed_precision'] is True and started['run_id'] == rid


def test_mixed_precision_rejected_for_b1():
    with pytest.raises(ValueError, match='only supported for T1'):
        service.start(None, None, 'cohort', mixed_precision=True)


def test_training_route_passes_mixed_precision_to_start(monkeypatch):
    from app.premove_training import premove_routes
    monkeypatch.setattr(premove_routes, 'connection', lambda: ('s3', 'bucket'))
    monkeypatch.setattr(premove_routes.cohorts, 'load',
                        lambda *args: {'enough_groups_for_grouped_oof': True})
    monkeypatch.setattr(service, 'start', lambda *args: args)
    request = premove_routes.CohortRun(cohort_id='a' * 64, arm='t1', mixed_precision=True)
    assert premove_routes.train_oof(request) == ('s3', 'bucket', 'a' * 64, 't1', None, None, True)


def test_publish_stores_predictions_models_calibrators_and_manifest_before_result():
    frame = synthetic(groups=5).assign(dataset_id='d', candidate_id=lambda d: np.arange(len(d)))
    models, calibrators = [], []
    folds, raw, calibrated = service.grouped_oof(frame, 5, fit_predict=service.b1_fit_predict(frame, models),
                                                 calibrators=calibrators)
    stored = {}

    class S3:
        def put_object(self, Bucket, Key, Body):
            stored[Key] = Body
    result = {'run_id': 'r', 'cohort_id': 'c', 'spec_lock_id': 's', 'model': 'm'}
    whole_model = service.new_model().fit(
        frame[spec.PREDICTOR_ALLOWLIST].to_numpy(dtype=float),
        (frame.label.to_numpy() == 0).astype(int))
    from sklearn.isotonic import IsotonicRegression
    whole_calibrator = IsotonicRegression(out_of_bounds='clip').fit(raw, (frame.label.to_numpy() == 0).astype(int))
    service.publish(S3(), 'b', result, frame, folds, raw, calibrated, models, calibrators, 'b1',
                    whole_model, whole_calibrator)
    names = [k.split('/', 4)[-1] for k in stored]
    assert names[-1] == 'result.json' and 'oof_predictions.parquet' in names and 'run_manifest.json' in names
    assert sum(n.startswith('models/') for n in names) == 6 and sum(n.startswith('calibrators/') for n in names) == 6
    assert 'models/whole.joblib' in names and 'calibrators/whole.joblib' in names
    import io
    saved = pd.read_parquet(io.BytesIO(stored[service.RUNS + 'r/oof_predictions.parquet']))
    assert len(saved) == len(frame) and {'fold', 'raw_score', 'calibrated_score', 'region_id'} <= set(saved.columns)
    assert 'result.json' in result['artifacts']


def test_partial_premove_run_with_saved_fold_can_be_deleted():
    import io
    import json
    from botocore.exceptions import ClientError

    run_id, cohort_id, bucket = 'a' * 64, 'b' * 64, 'test'
    base = service.RUNS + run_id + '/'

    class Storage:
        def __init__(self):
            self.objects = {
                base + 'run_started.json': json.dumps({
                    'run_id': run_id, 'cohort_id': cohort_id,
                }).encode(),
                base + 'fold_evidence/fold_0_COMMIT.json': b'fold',
                base + 'models/fold_0.joblib': b'model',
                base + 'timings/' + 'c' * 32 + '.json': b'timing',
            }
        def get_object(self, *, Bucket, Key):
            if Key not in self.objects:
                raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
            body = self.objects[Key]
            return {'Body': io.BytesIO(body), 'ContentLength': len(body)}
        def list_objects_v2(self, *, Bucket, Prefix, MaxKeys, **kwargs):
            return {'Contents': [{'Key': key} for key in self.objects if key.startswith(Prefix)],
                    'IsTruncated': False}
        def put_object(self, *, Bucket, Key, Body, **kwargs):
            self.objects[Key] = Body if isinstance(Body, bytes) else Body.encode()
        def delete_objects(self, *, Bucket, Delete):
            for item in Delete['Objects']:
                self.objects.pop(item['Key'], None)
            return {'Errors': []}

    s3 = Storage()
    s3.objects[base + 'status.json'] = json.dumps({'state': 'running'}).encode()
    import pytest
    with pytest.raises(ValueError, match='may still own'):
        service.delete_partial_run(s3, bucket, run_id, run_id)
    del s3.objects[base + 'status.json']
    result = service.delete_partial_run(s3, bucket, run_id, run_id)
    assert result == {'deleted': True, 'run_id': run_id, 'objects': 4}
    assert not any(key.startswith(base) for key in s3.objects)
    audit = next(value for key, value in s3.objects.items()
                 if key.startswith(service.RUNS + 'deletion_audit/' + run_id + '/'))
    assert json.loads(audit)['schema'] == 'premove-partial-run-deletion-v1'


@pytest.mark.parametrize('uses', [
    None, {}, {'group': 'pprint_threshold'}, {'group': 'pprint_calibration'},
    {'group': 'pprint_comparison'}, {'group': 'model_training', 'held_out': 'pprint_threshold'},
])
def test_dataset_list_hides_datasets_not_wholly_designated_for_training(monkeypatch, uses):
    from app.a5_dataset_release import a5_selfserve_routes as selfserve
    from app.premove_training import premove_routes

    documents = {
        'COMMIT.json': {'schema': 'a5-build-only-v1',
                        'files': {name: 'x' for name in premove_routes.cohorts.REQUIRED_FILES}},
        'dataset_manifest.json': {'status': 'BUILD_COMPLETE_TRAINING_BLOCKED', 'candidates': 1,
                                  'source_group_intended_uses': uses},
    }
    monkeypatch.setattr(selfserve, 'list_commits', lambda *_: ['a' * 64])
    monkeypatch.setattr(selfserve, '_batch_names', lambda *_: {})
    monkeypatch.setattr(premove_routes.cohorts, 'get',
                        lambda s3, bucket, key, expected=None: json.dumps(documents[key.rsplit('/', 1)[1]]).encode())

    response = premove_routes._datasets('s3', 'bucket')

    assert response['datasets'] == []
    assert response['excluded'] == 1

