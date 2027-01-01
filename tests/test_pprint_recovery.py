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
        'oof_completed': False,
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


def test_pprint_status_upload_does_not_block_runner_or_release_worker_early(monkeypatch):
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
    legacy_lease = jobs.PREFIX + 'leases/' + COHORT_ID + '.json'
    s3.objects[legacy_lease] = b'{"job_id":"old"}'
    try:
        job = jobs.start(s3, BUCKET, COHORT_ID, runner, epochs=1)
        assert trained.wait(5)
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
    assert s3.objects[legacy_lease] == b'{"job_id":"old"}'
    assert writes[-1]['state'] == 'COMPLETED' and writes[-1]['batch_completed'] == 2


def test_legacy_lease_and_stale_status_do_not_prevent_recovery(monkeypatch):
    s3 = Storage()
    base = seed_run(s3)
    commit = json.loads(s3.objects[base + 'fold_evidence/fold1_COMMIT.json'])
    commit['fold_plan_sha256'] = 'plan-hash'
    s3.objects[base + 'fold_evidence/fold1_COMMIT.json'] = json.dumps(commit).encode()
    s3.objects[jobs.PREFIX + 'leases/' + COHORT_ID + '.json'] = b'{"job_id":"old"}'
    s3.objects[jobs.key('c' * 64, 'status.json')] = json.dumps({
        'run_id': RUN_ID, 'state': 'RUNNING',
    }).encode()
    monkeypatch.setattr(jobs, '_ACTIVE', {})
    monkeypatch.setattr(cohorts, 'load', lambda *args: ({'source_groups': 10}, None, None, None))
    row = jobs.recovery_inventory(s3, BUCKET)[0]
    assert row['can_request_resume'] and row['completed_folds'] == 1
    assert jobs.monitored(s3, BUCKET, 'c' * 64)['state'] == 'INTERRUPTED'
    assert jobs.resume_metadata(s3, BUCKET, RUN_ID)['cohort_id'] == COHORT_ID
    assert jobs.delete_empty_run(s3, BUCKET, RUN_ID, RUN_ID)['deleted']


def test_active_local_worker_blocks_resume_and_deletion(monkeypatch):
    s3 = Storage()
    base = seed_run(s3)
    fold = json.loads(s3.objects[base + 'fold_evidence/fold1_COMMIT.json'])
    fold['fold_plan_sha256'] = 'plan-hash'
    s3.objects[base + 'fold_evidence/fold1_COMMIT.json'] = json.dumps(fold).encode()
    monkeypatch.setattr(jobs, '_ACTIVE', {'job': type('Worker', (), {'is_alive': lambda self: True})()})
    monkeypatch.setattr(cohorts, 'load', lambda *args: ({'source_groups': 10}, None, None, None))
    row = jobs.recovery_inventory(s3, BUCKET)[0]
    assert row['status'] == 'RUNNING' and not row['can_request_resume']
    with pytest.raises(ValueError, match='active'):
        jobs.delete_empty_run(s3, BUCKET, RUN_ID, RUN_ID)


def test_combined_run_resumes_final_only_until_matching_final_is_committed(monkeypatch):
    from app.pprint_training import pprint_final_training as final

    s3 = Storage()
    base = seed_run(s3, completed=True)
    started = json.loads(s3.objects[base + 'run_started.json'])
    workflow = {'auxiliary_cohort_id': 'c' * 64,
                'calibration_groups': ['cal'], 'threshold_groups': ['threshold']}
    started['workflow'] = workflow
    s3.objects[base + 'run_started.json'] = json.dumps(started).encode()
    fold = json.loads(s3.objects[base + 'fold_evidence/fold1_COMMIT.json'])
    fold['fold_plan_sha256'] = 'plan-hash'
    s3.objects[base + 'fold_evidence/fold1_COMMIT.json'] = json.dumps(fold).encode()
    monkeypatch.setattr(jobs, '_ACTIVE', {})
    monkeypatch.setattr(cohorts, 'load', lambda *args: ({'source_groups': 10}, None, None, None))

    assert jobs.resume_metadata(s3, BUCKET, RUN_ID)['oof_completed']
    row = jobs.recovery_inventory(s3, BUCKET)[0]
    assert row['oof_completed'] and row['can_request_resume']

    final_id = 'd' * 64
    summary = {'run_id': final_id, 'development_run_id': RUN_ID, 'epochs': 12, 'batch': 32,
               'development_cohort_id': COHORT_ID, **workflow}
    raw = json.dumps(summary).encode()
    final_base = final.FINAL_RUNS + final_id + '/'
    s3.objects[final_base + 'summary.json'] = raw
    s3.objects[final_base + 'COMMIT.json'] = json.dumps({
        'schema': 'pprint-final-run-v1', 'run_id': final_id,
        'files': {'summary.json': hashlib.sha256(raw).hexdigest()},
    }).encode()
    assert jobs.recovery_inventory(s3, BUCKET) == []
    with pytest.raises(ValueError, match='already completed'):
        jobs.resume_metadata(s3, BUCKET, RUN_ID)
    summary['batch'] = 128
    raw = json.dumps(summary).encode()
    s3.objects[final_base + 'summary.json'] = raw
    s3.objects[final_base + 'COMMIT.json'] = json.dumps({
        'schema': 'pprint-final-run-v1', 'run_id': final_id,
        'files': {'summary.json': hashlib.sha256(raw).hexdigest()},
    }).encode()
    assert jobs.resume_metadata(s3, BUCKET, RUN_ID)['oof_completed']


@pytest.fixture
def recovery_routes(monkeypatch):
    import importlib.util
    import types
    import app.pprint_training as package

    service = types.SimpleNamespace(train_oof=lambda *args, **kwargs: pytest.fail('OOF retrained'))
    preparation = types.SimpleNamespace(ready=lambda *args: {'ready': True})
    monkeypatch.setattr(package, 'pprint_training_service', service, raising=False)
    monkeypatch.setattr(package, 'pprint_prepare', preparation, raising=False)
    spec = importlib.util.spec_from_file_location(
        'app.pprint_training._test_recovery_routes',
        'app/pprint_training/pprint_training_routes.py')
    routes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(routes)
    return routes


def test_standalone_final_jobs_are_not_available(recovery_routes):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(recovery_routes.router)
    client = TestClient(app)
    assert client.post('/api/pprint-training/final/preflight', json={}).status_code == 404
    assert client.post('/api/pprint-training/final/train', json={}).status_code == 404
    with pytest.raises(ValueError, match='Invalid job kind'):
        jobs.start(None, BUCKET, COHORT_ID, None, job_kind='final')


def test_combined_resume_skips_completed_oof_and_revalidates_inputs(monkeypatch, recovery_routes):
    from app.pprint_training import pprint_final_training as final

    routes = recovery_routes
    workflow = {'auxiliary_cohort_id': 'c' * 64,
                'calibration_groups': ['cal'], 'threshold_groups': ['threshold']}
    metadata = {'cohort_id': COHORT_ID, 'fold_mode': 'c1_grouped10',
                'epochs': 12, 'batch': 32, 'workflow': workflow, 'oof_completed': True}
    inspected, trained = [], []
    monkeypatch.setattr(routes, 'connection', lambda: ('s3', BUCKET))
    monkeypatch.setattr(jobs, 'resume_metadata', lambda *args: metadata)
    monkeypatch.setattr(routes.preparation, 'ready', lambda *args: {'ready': True})
    monkeypatch.setattr(final, 'inspect_inputs', lambda *args: inspected.append(args))
    monkeypatch.setattr(final, 'train_final', lambda *args, **kwargs: trained.append(kwargs) or {
        'run_id': 'd' * 64, 'status': 'FINAL_DEVELOPMENT_SCORED',
    })
    def start(s3, bucket, cohort_id, runner, **kwargs):
        return runner(s3, bucket, cohort_id, epochs=kwargs['epochs'], batch=kwargs['batch'],
                      progress=lambda **fields: None, should_cancel=lambda: False,
                      job_id='e' * 64, max_folds=None,
                      resume_run_id=kwargs['resume_run_id'], fold_mode=kwargs['fold_mode'])
    monkeypatch.setattr(jobs, 'start', start)
    result = routes._resume_oof_run(RUN_ID)
    assert inspected[0][-1] == RUN_ID
    assert trained[0]['development_run_id'] == RUN_ID
    assert result['oof_run_id'] == RUN_ID and result['final_run_id'] == 'd' * 64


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
