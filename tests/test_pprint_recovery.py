import io
import hashlib
import json

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from app.pprint_training import pprint_jobs as jobs
from app.pprint_training import pprint_cohorts as cohorts
from app.pprint_training import pprint_resume


RUN_ID = 'a' * 64
COHORT_ID = 'b' * 64
BUCKET = 'test'


class Storage:
    def __init__(self):
        self.objects = {}

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        if kwargs.get('IfNoneMatch') == '*' and Key in self.objects:
            raise RuntimeError('Object already exists')
        self.objects[Key] = Body if isinstance(Body, bytes) else Body.encode()

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
        data = self.objects[Key]
        return {'Body': io.BytesIO(data), 'ContentLength': len(data)}

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys, **kwargs):
        return {'Contents': [{'Key': key} for key in sorted(self.objects) if key.startswith(Prefix)],
                'IsTruncated': False}

    def delete_objects(self, *, Bucket, Delete):
        for item in Delete['Objects']:
            self.objects.pop(item['Key'], None)
        return {'Errors': []}


def seed_run(s3, *, completed=False):
    base = cohorts.RUNS + RUN_ID + '/'
    plan = {'schema': 'pprint-fold-plan-v1', 'mode': 'c1_grouped10', 'sha256': 'plan-hash'}
    started = {
        'cohort_id': COHORT_ID,
        'status': 'RUNNING_DEVELOPMENT',
        'max_folds': None,
        'fold_plan_sha256': plan['sha256'],
        'epochs': 12,
        'requested_batch_size': 32,
    }
    s3.objects[base + 'run_started.json'] = json.dumps(started).encode()
    s3.objects[base + 'fold_plan.json'] = json.dumps(plan).encode()
    s3.objects[base + 'fold_evidence/fold1_COMMIT.json'] = json.dumps({
        'schema': 'pprint-fold-evidence-v1', 'run_id': RUN_ID,
        'cohort_id': COHORT_ID, 'fold': 1,
    }).encode()
    s3.objects[base + 'models/fold1.pt'] = b'checkpoint'
    if completed:
        s3.objects[base + 'COMMIT.json'] = b'{}'
    return base


def test_resume_metadata_accepts_verified_full_run():
    s3 = Storage()
    seed_run(s3)
    assert jobs.resume_metadata(s3, BUCKET, RUN_ID) == {
        'cohort_id': COHORT_ID,
        'fold_mode': 'c1_grouped10',
        'epochs': 12,
        'batch': 32,
        'workflow': None,
    }


def test_partial_run_with_saved_fold_evidence_can_be_deleted():
    s3 = Storage()
    base = seed_run(s3)
    result = jobs.delete_empty_run(s3, BUCKET, RUN_ID, RUN_ID)
    assert result == {'deleted': True, 'run_id': RUN_ID, 'objects': 4}
    assert not any(key.startswith(base) for key in s3.objects)
    audit = next(value for key, value in s3.objects.items()
                 if key.startswith(jobs.PREFIX + 'deletion_audit/' + RUN_ID + '/'))
    assert json.loads(audit)['schema'] == 'pprint-partial-run-deletion-v1'


def test_completed_run_cannot_be_deleted():
    s3 = Storage()
    seed_run(s3, completed=True)
    with pytest.raises(ValueError, match='Completed runs'):
        jobs.delete_empty_run(s3, BUCKET, RUN_ID, RUN_ID)


def test_pprint_status_upload_does_not_block_runner_or_release_lease_early(monkeypatch):
    import threading
    import time

    entered, release, trained, final_written = (threading.Event() for _ in range(4))
    writes = []
    class BlockingStorage(Storage):
        def put_object(self, *, Bucket, Key, Body, **kwargs):
            if Key.endswith('/status.json'):
                state = json.loads(Body)
                if state['state'] == 'RUNNING' and not entered.is_set():
                    entered.set()
                    assert release.wait(5)
                writes.append(state)
                if state['state'] == 'COMPLETED':
                    final_written.set()
            return super().put_object(Bucket=Bucket, Key=Key, Body=Body, **kwargs)
        def delete_object(self, *, Bucket, Key):
            self.objects.pop(Key, None)

    def runner(s3, bucket, cohort_id, *, progress, **kwargs):
        progress(stage='gpu_training', batch_completed=1)
        assert entered.wait(5)
        progress(stage='gpu_training', batch_completed=2)
        trained.set()
        return {'run_id': RUN_ID}
    monkeypatch.setattr(jobs, '_ACTIVE', {})
    monkeypatch.setattr(jobs, '_STATUS_ERRORS', {})
    monkeypatch.setattr(cohorts, 'load', lambda *args: ({'source_groups': 3},))
    s3 = BlockingStorage()
    try:
        job = jobs.start(s3, BUCKET, COHORT_ID, runner, epochs=1)
        assert trained.wait(5)
        assert jobs.PREFIX + 'leases/' + COHORT_ID + '.json' in s3.objects
        with pytest.raises(RuntimeError, match='already active'):
            jobs.start(s3, BUCKET, COHORT_ID, runner, epochs=1)
    finally:
        release.set()
    assert final_written.wait(5)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with jobs._LOCK:
            if job['job_id'] not in jobs._ACTIVE:
                break
        threading.Event().wait(.01)
    assert job['job_id'] not in jobs._ACTIVE
    assert jobs.PREFIX + 'leases/' + COHORT_ID + '.json' not in s3.objects
    assert writes[-1]['state'] == 'COMPLETED' and writes[-1]['batch_completed'] == 2


def test_pprint_failed_final_status_upload_is_exposed(monkeypatch, caplog):
    import threading
    import time

    failed = threading.Event()
    class FailingStorage(Storage):
        def put_object(self, *, Bucket, Key, Body, **kwargs):
            if Key.endswith('/status.json') and json.loads(Body)['state'] == 'COMPLETED':
                failed.set()
                raise OSError('status unavailable')
            return super().put_object(Bucket=Bucket, Key=Key, Body=Body, **kwargs)
        def delete_object(self, *, Bucket, Key):
            self.objects.pop(Key, None)
    monkeypatch.setattr(jobs, '_ACTIVE', {})
    monkeypatch.setattr(jobs, '_STATUS_ERRORS', {})
    monkeypatch.setattr(cohorts, 'load', lambda *args: ({'source_groups': 3},))
    s3 = FailingStorage()
    job = jobs.start(s3, BUCKET, COHORT_ID, lambda *args, **kwargs: {'run_id': RUN_ID}, epochs=1)
    assert failed.wait(5)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with jobs._LOCK:
            if job['job_id'] not in jobs._ACTIVE:
                break
        threading.Event().wait(.01)
    assert job['job_id'] not in jobs._ACTIVE
    assert jobs.get(s3, BUCKET, job['job_id'])['status_upload_error'] == 'OSError: status unavailable'
    assert 'Failed to upload p_print training status' in caplog.text


def test_pprint_status_reads_do_not_reacquire_job_registry_lock(monkeypatch):
    class ForbiddenLock:
        def __enter__(self):
            raise AssertionError('Status reads must not acquire the job registry lock')
        def __exit__(self, *args):
            pass
    s3 = Storage()
    s3.objects[jobs.key(RUN_ID, 'status.json')] = b'{"state":"COMPLETED"}'
    monkeypatch.setattr(jobs, '_LOCK', ForbiddenLock())
    assert jobs.get(s3, BUCKET, RUN_ID)['state'] == 'COMPLETED'


def test_committed_fold_replays_hashed_scores_and_requires_exact_population():
    import numpy as np

    s3 = Storage()
    prefix = cohorts.RUNS + RUN_ID + '/'
    plan = {'sha256': 'plan-hash'}
    stable = pd.DataFrame([['d', 'p', 'g1', 0, 1, 0, 1]],
                          columns=['dataset_id', 'page', 'source_group', 'y', 'x', 'label', 'fold'])
    eligible = stable.copy()
    calibration = pd.DataFrame([['d', 'p2', 'g2', 1, 2, 1, 2]],
                               columns=stable.columns)
    names = [
        'models/fold1.pt', 'history/fold1.csv', 'calibrators/fold1.joblib',
        'calibrators/fold1_diagnostics.json', 'fold_evidence/fold1_stable.parquet',
        'fold_evidence/fold1_eligible.parquet', 'fold_evidence/fold1_calibration.parquet',
        'fold_evidence/fold1_provenance.json',
    ]
    frames = [stable, eligible, calibration]
    expected = [np.array([.2]), np.array([.3]), np.array([.4])]
    for name, frame, score in zip(names[4:7], frames, expected):
        rows = frame.copy()
        rows['raw_print'] = score
        buffer = io.BytesIO()
        rows.to_parquet(buffer, index=False)
        s3.objects[prefix + name] = buffer.getvalue()
    for name in names[:4] + names[7:]:
        s3.objects[prefix + name] = b'evidence'
    files = {name: hashlib.sha256(s3.objects[prefix + name]).hexdigest() for name in names}
    s3.objects[prefix + 'fold_evidence/fold1_COMMIT.json'] = json.dumps({
        'schema': 'pprint-fold-evidence-v1', 'cohort_id': COHORT_ID, 'run_id': RUN_ID,
        'fold': 1, 'fold_plan_sha256': plan['sha256'], 'epochs': 12,
        'training_profile': 'baseline_b32_e12', 'batch_selection': 'fixed', 'batch_size': 32,
        'heldout_source_groups': ['g1'], 'stable_rows': 1, 'eligible_rows': 1,
        'calibration_rows': 1, 'files': files,
    }).encode()

    result = pprint_resume.committed_fold(
        s3, BUCKET, prefix, 1, COHORT_ID, RUN_ID, stable, eligible, calibration,
        plan, 12, 'baseline_b32_e12', True, 32)
    assert all(np.array_equal(actual, wanted) for actual, wanted in zip(result[:3], expected))
    assert result[3]['fold'] == 1

    with pytest.raises(ValueError, match='sample identity'):
        pprint_resume.committed_fold(
            s3, BUCKET, prefix, 1, COHORT_ID, RUN_ID,
            stable.assign(x=9), eligible, calibration, plan, 12,
            'baseline_b32_e12', True, 32)
