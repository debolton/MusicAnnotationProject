import json
import hashlib
import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import mart_b05_api


@pytest.mark.parametrize('arm,extension', [('b1', '.joblib'), ('t1', '.pt')])
def test_stages_both_premove_whole_model_formats(tmp_path, arm, extension):
    from app.premove_training.premove_training_service import RUNS

    run = 'a' * 64
    prefix = RUNS + run + '/'
    model_name = 'models/whole' + extension
    cal_name = 'calibrators/whole.joblib'
    model, calibrator = b'model', b'calibrator'
    files = {model_name: {'sha256': hashlib.sha256(model).hexdigest()},
             cal_name: {'sha256': hashlib.sha256(calibrator).hexdigest()}}
    manifest = {'schema': 'premove-run-artifacts-v1', 'run_id': run,
                'role': 'DEVELOPMENT_ONLY', 'arm': arm, 'files': files}
    result = {'schema': 'premove-training-run-v1', 'run_id': run,
              'role': 'DEVELOPMENT_ONLY', 'whole_model_status': 'TRAINED'}
    objects = {prefix + 'run_manifest.json': json.dumps(manifest).encode(),
               prefix + 'result.json': json.dumps(result).encode(),
               prefix + model_name: model, prefix + cal_name: calibrator}

    class Storage:
        def get_object(self, Bucket, Key):
            return {'Body': io.BytesIO(objects[Key])}

    descriptor = {}
    mart_b05_api._stage_premove(Storage(), 'bucket', tmp_path, run, descriptor)
    assert descriptor['premove_arm'] == arm
    assert (tmp_path / 'premove' / ('whole' + extension)).read_bytes() == model
    assert (tmp_path / 'premove' / 'calibrator.joblib').read_bytes() == calibrator


def test_viewer_serves_only_known_page_images(tmp_path, monkeypatch):
    job = 'a' * 32
    evidence = tmp_path / job / 'evidence'
    page = evidence / 'page_000'
    page.mkdir(parents=True)
    (evidence / 'manifest.json').write_text(json.dumps({
        'pages': [{'artifact_id': 'page_000', 'page': 'Page068', 'source': 'Atlantic'}]
    }))
    (page / 'observed.png').write_bytes(b'observed')
    results = tmp_path / job / 'results'
    results.mkdir()
    (results / 'page_000_B0.png').write_bytes(b'baseline')
    (results / 'page_000_C4_COMBINED.png').write_bytes(b'combined')
    monkeypatch.setattr(mart_b05_api, 'ROOT', tmp_path)
    monkeypatch.setitem(mart_b05_api._JOBS, job, {'state': 'COMPLETE'})
    app = FastAPI()
    app.include_router(mart_b05_api.router)
    client = TestClient(app)

    viewer = client.get('/api/mart-ablation/viewer')
    assert viewer.status_code == 200
    assert '<ul>' in viewer.text
    for label in ('B0 — starting point', 'B4 and B5 — reference-only tests',
                  'C0 — same starting point', 'C1 and C2 — one alternative at a time',
                  'C3 — alternative contextual cleanup', 'C4 — combined alternatives'):
        assert f'<li><strong>{label}:</strong>' in viewer.text
    assert 'not verified historical production output' in viewer.text
    assert 'cannot be deployed' in viewer.text
    assert 'do not prove performance on new data or justify promotion' in viewer.text
    assert 'pprint-run' in viewer.text and 'n88-run' in viewer.text
    assert client.get(f'/api/mart-ablation/jobs/{job}/pages').json()['pages'][0]['page'] == 'Page068'
    base = f'/api/mart-ablation/jobs/{job}/pages'
    assert client.get(f'{base}/page_000/image/observed').content == b'observed'
    assert client.get(f'{base}/page_000/image/B0').content == b'baseline'
    assert client.get(f'{base}/page_000/image/C4_COMBINED').content == b'combined'
    assert client.get(f'{base}/page_000/image/B1').status_code == 404
    assert client.get(f'{base}/page_001/image/observed').status_code == 404
    assert client.get(f'{base}/page_000/image/manifest.json').status_code == 404


def test_challenger_run_selection_requires_all_three_and_reserves_staging_job(tmp_path, monkeypatch):
    monkeypatch.setattr(mart_b05_api, 'ROOT', tmp_path)
    monkeypatch.setattr(mart_b05_api, '_JOBS', {})
    monkeypatch.setattr(mart_b05_api._POOL, 'submit', lambda *args: None)
    monkeypatch.setenv('MART_B05_DIAGNOSTICS_ENABLED', '1')
    app = FastAPI()
    app.include_router(mart_b05_api.router)
    client = TestClient(app)
    body = {
        'pages': [{'lock_id': 'a' * 64, 'page': 'Page068', 'source': 'Atlantic'}],
        'pprint_run_id': '1' * 64,
    }
    response = client.post('/api/mart-ablation/jobs', json=body)
    assert response.status_code == 422

    body.update(premove_run_id='2' * 64, n88_run_id='3' * 64)
    response = client.post('/api/mart-ablation/jobs', json=body)
    assert response.status_code == 202
    job_id = response.json()['job_id']
    assert response.json()['challenger_comparison'] is True
    mart_b05_api._JOBS[job_id]['state'] = 'STAGING_CHALLENGERS'
    second = client.post('/api/mart-ablation/jobs', json={'pages': body['pages']})
    assert second.status_code == 409


def test_viewer_lists_all_published_sources_and_committed_n88_runs(monkeypatch):
    from app.a5_dataset_release import a5_native_pipeline as native
    from app.a5_dataset_release import a5_n88_training_service as n88
    from app.a5_dataset_release import a5_selfserve_routes as selfserve
    from app.dataset_ingestion.config import settings

    prefix = f'{settings.prefix}/' if settings.prefix else ''
    assert native.PREFIX == f'{prefix}paired_scan_evidence/v1/releases/'
    lock, run = 'a' * 64, 'b' * 64
    result = json.dumps({
        'run_id': run, 'role': 'DEVELOPMENT_ONLY',
        'training_ready_for_promotion': False, 'labels_are_provisional': True,
        'model': 'N88', 'pages': 3,
    }).encode()
    files = {'result.json': hashlib.sha256(result).hexdigest(),
             'models/whole.pt': 'x', 'calibrators/whole.joblib': 'x', 'channel_schema.json': 'x'}
    commit = json.dumps({'schema': 'a5-n88-training-run-v1', 'run_id': run, 'files': files}).encode()

    class Storage:
        def get_object(self, Bucket, Key):
            return {'Body': io.BytesIO(commit if Key.endswith('COMMIT.json') else result)}

    monkeypatch.setattr(native, 'connection', lambda: (Storage(), 'bucket'))
    monkeypatch.setattr(selfserve, 'list_commits', lambda s3, bucket, prefix:
                        [lock] if prefix == native.PREFIX else [run])
    monkeypatch.setattr(selfserve, '_batch_names', lambda s3, bucket, locks: {lock: 'Winter'})
    app = FastAPI()
    app.include_router(mart_b05_api.router)
    client = TestClient(app)
    assert client.get('/api/mart-ablation/sources').json() == {
        'releases': [{'lock_id': lock, 'name': 'Winter'}]}
    assert client.get('/api/mart-ablation/n88-runs').json() == {
        'runs': [{'run_id': run, 'model': 'N88', 'pages': 3}]}

    files.pop('models/whole.pt')
    commit = json.dumps({'schema': 'a5-n88-training-run-v1', 'run_id': run, 'files': files}).encode()
    assert client.get('/api/mart-ablation/n88-runs').json() == {'runs': []}
