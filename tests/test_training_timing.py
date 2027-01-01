import io
import json

import numpy as np
import pytest

from app import training_timing


class Storage:
    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch, **kwargs):
        assert IfNoneMatch == '*' and Key not in self.objects
        self.objects[Key] = Body

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys, ContinuationToken=None):
        keys = sorted(key for key in self.objects if key.startswith(Prefix))
        offset = int(ContinuationToken or 0)
        next_offset = offset + 1
        return {'Contents': [{'Key': key} for key in keys[offset:next_offset]],
                'IsTruncated': next_offset < len(keys),
                'NextContinuationToken': str(next_offset) if next_offset < len(keys) else None}

    def get_object(self, *, Bucket, Key):
        data = self.objects[Key]
        return {'Body': io.BytesIO(data), 'ContentLength': len(data)}


def test_timing_records_survive_multiple_attempts_and_pagination():
    s3 = Storage()
    prefix = 'run/timings/'
    first = training_timing.write(s3, 'bucket', prefix, {
        'attempt_id': 'first', 'fold': 1, 'epoch': 1, 'cpu_seconds': 2.0})
    second = training_timing.write(s3, 'bucket', prefix, {
        'attempt_id': 'second', 'fold': 1, 'epoch': 1, 'cpu_seconds': 1.0})
    assert len(s3.objects) == 2
    records = training_timing.read(s3, 'bucket', prefix)['records']
    assert records == [first, second]
    assert all(record['schema'] == 'training-timing-v1' for record in records)


def test_timing_reads_fail_on_incomplete_pagination():
    class Broken(Storage):
        def list_objects_v2(self, **kwargs):
            return {'IsTruncated': True}

    with pytest.raises(RuntimeError, match='Incomplete timing'):
        training_timing.read(Broken(), 'bucket', 'run/timings/')


def test_cuda_loss_accumulator_weights_variable_batch_sizes_and_only_reads_on_report():
    class Tensor:
        device = 'cuda'
        def __init__(self, value):
            self.value = np.asarray(value)
        def detach(self):
            return Tensor(self.value)
        def to(self, *, dtype):
            return Tensor(self.value.astype(dtype))
        def __mul__(self, other):
            return Tensor(self.value * other.value)
        def sum(self):
            return Tensor(self.value.sum())
        def __float__(self):
            reads.append(True)
            return float(self.value)
    class Torch:
        float64 = np.float64
        @staticmethod
        def stack(values):
            return Tensor(np.stack([v.value for v in values]))
        @staticmethod
        def tensor(values, *, dtype, device):
            assert device == 'cuda'
            return Tensor(np.asarray(values, dtype=dtype))
    reads = []
    losses = training_timing.CudaLossAccumulator(Torch)
    with pytest.raises(ValueError, match='without samples'):
        losses.mean()
    losses.add(Tensor(.25), 2)
    losses.add(Tensor(.75), 1)
    assert not reads
    assert losses.mean() == pytest.approx((2 * .25 + .75) / 3)
    assert len(reads) == 1
    losses.add(Tensor(.5), 3)
    assert losses.mean() == pytest.approx((2 * .25 + .75 + 3 * .5) / 6)
    assert len(reads) == 2


def test_n88_timing_route_reads_run_records_and_validates_id(monkeypatch):
    from fastapi import HTTPException
    from app.a5_dataset_release import a5_n88_training_routes as routes
    from app.a5_dataset_release import a5_n88_training_service as n88

    s3 = Storage()
    run_id = 'a' * 64
    event = training_timing.write(s3, 'bucket', n88.RUNS_PREFIX + run_id + '/timings/', {'epoch': 1})
    monkeypatch.setattr(routes, 'connection', lambda: (s3, 'bucket'))
    assert routes.run_timings(run_id)['records'] == [event]
    with pytest.raises(HTTPException) as error:
        routes.run_timings('../invalid')
    assert error.value.status_code == 422
