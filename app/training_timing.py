"""Durable, append-only training timing records."""
import json
import uuid
from datetime import datetime, timezone


class CudaBatchProfile:
    """Sample CUDA stream intervals until the caller has synchronized the epoch."""
    def __init__(self, cuda, interval=64):
        self.cuda = cuda
        self.interval = interval
        self.events = None
        self.samples = []

    def start(self, batch):
        if (batch - 1) % self.interval:
            self.events = None
            return
        self.events = [self.cuda.Event(enable_timing=True) for _ in range(6)]
        self.events[0].record()

    def mark(self, index):
        if self.events is not None:
            self.events[index].record()

    def transfer_complete(self):
        self.mark(1)

    def finish(self):
        if self.events is not None:
            self.samples.append(self.events)
        self.events = None

    def fields(self):
        def seconds(start, end):
            return round(sum(events[start].elapsed_time(events[end]) for events in self.samples) / 1000, 3)

        return {'cuda_profile_batches': len(self.samples),
                'cuda_profile_interval_batches': self.interval,
                'cuda_profile_transfer_stream_seconds': seconds(0, 1),
                'cuda_profile_forward_stream_seconds': seconds(2, 3),
                'cuda_profile_backward_stream_seconds': seconds(3, 4),
                'cuda_profile_optimizer_stream_seconds': seconds(4, 5)}


class CudaLossAccumulator:
    """Keep detached batch losses on-device until a weighted mean is needed."""
    def __init__(self, torch):
        self.torch = torch
        self.losses = []
        self.sizes = []
        self.samples = 0

    def add(self, loss, size):
        self.losses.append(loss.detach())
        self.sizes.append(size)
        self.samples += size

    def mean(self):
        if not self.samples:
            raise ValueError('Cannot report loss without samples')
        losses = self.torch.stack(self.losses).to(dtype=self.torch.float64)
        sizes = self.torch.tensor(self.sizes, dtype=self.torch.float64, device=losses.device)
        return float((losses * sizes).sum()) / self.samples


def write(s3, bucket, prefix, record):
    event = {'schema': 'training-timing-v1',
             'recorded_utc': datetime.now(timezone.utc).isoformat(), **record}
    key = prefix + uuid.uuid4().hex + '.json'
    s3.put_object(Bucket=bucket, Key=key,
                  Body=json.dumps(event, sort_keys=True, allow_nan=False).encode(),
                  ContentType='application/json', IfNoneMatch='*')
    return event


def read(s3, bucket, prefix):
    records, token = [], None
    while True:
        params = {'Bucket': bucket, 'Prefix': prefix, 'MaxKeys': 1000}
        if token:
            params['ContinuationToken'] = token
        page = s3.list_objects_v2(**params)
        for item in page.get('Contents', []):
            obj = s3.get_object(Bucket=bucket, Key=item['Key'])
            if obj.get('ContentLength', 0) > 65536:
                raise ValueError('Timing record exceeds size limit')
            raw = obj['Body'].read(65537)
            if len(raw) > 65536:
                raise ValueError('Timing record exceeds size limit')
            records.append(json.loads(raw))
        if not page.get('IsTruncated'):
            break
        token = page.get('NextContinuationToken')
        if not token:
            raise RuntimeError('Incomplete timing record listing')
    return {'records': sorted(records, key=lambda record: record['recorded_utc'])}
