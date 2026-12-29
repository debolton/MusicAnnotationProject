"""Durable, append-only training timing records."""
import json
import uuid
from datetime import datetime, timezone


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
