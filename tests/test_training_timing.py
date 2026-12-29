import io
import json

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
