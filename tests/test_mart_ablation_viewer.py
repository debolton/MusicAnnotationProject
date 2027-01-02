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
    (results / 'page_000_B0.png').write_bytes(b'original baseline')
    (results / 'page_000_CURRENT_INCUMBENT.png').write_bytes(b'current baseline')
    (results / 'page_000_CURRENT_MINUS_B0.png').write_bytes(b'delta')
    (results / 'page_000_C4_COMBINED.png').write_bytes(b'combined')
    (results / 'page_000_C4_COMBINED_DELTA.png').write_bytes(b'delta')
    monkeypatch.setattr(mart_b05_api, 'ROOT', tmp_path)
    monkeypatch.setitem(mart_b05_api._JOBS, job, {'state': 'COMPLETE'})
    app = FastAPI()
    app.include_router(mart_b05_api.router)
    client = TestClient(app)

    viewer = client.get('/api/mart-ablation/viewer')
    assert viewer.status_code == 200
    assert '<ul>' in viewer.text
    for label in ('B0 — original incumbent', 'Current incumbent',
                  'C0 — current incumbent', 'C1 and C2 — one alternative at a time',
                  'C3 — alternative contextual cleanup', 'Quick C4 — matched challenger pack'):
        assert f'<li><strong>{label}:</strong>' in viewer.text
    assert 'exact frozen V8.9, p_print, p_remove and N88 assets' in viewer.text
    assert 'cannot be deployed' in viewer.text
    assert 'Source independence is not verified by this page' in viewer.text
    assert 'Run individual B1–B5 and C1–C3 component diagnostics (slower)' in viewer.text
    assert 'pprint-run' in viewer.text and 'n88-run' in viewer.text
    assert client.get(f'/api/mart-ablation/jobs/{job}/pages').json()['pages'][0]['page'] == 'Page068'
    base = f'/api/mart-ablation/jobs/{job}/pages'
    assert client.get(f'{base}/page_000/image/observed').content == b'observed'
    assert client.get(f'{base}/page_000/image/B0').content == b'original baseline'
    assert client.get(f'{base}/page_000/image/CURRENT_INCUMBENT').content == b'current baseline'
    assert client.get(f'{base}/page_000/image/CURRENT_MINUS_B0').content == b'delta'
    assert client.get(f'{base}/page_000/image/C4_COMBINED').content == b'combined'
    assert client.get(f'{base}/page_000/image/C4_COMBINED_DELTA').content == b'delta'
    assert client.get(f'{base}/page_000/image/B1').status_code == 404
    assert client.get(f'{base}/page_001/image/observed').status_code == 404
    assert client.get(f'{base}/page_000/image/manifest.json').status_code == 404


def test_premove_inventory_includes_only_runs_with_whole_artifacts(monkeypatch):
    from botocore.exceptions import ClientError
    from app.premove_training import premove_training_service as premove

    run_ids = {'b1': 'a' * 64, 't1': 'b' * 64, 'partial': 'c' * 64, 'missing': 'd' * 64}
    manifests = {}
    results = {}
    objects = set()
    for arm, run_id in (('b1', run_ids['b1']), ('t1', run_ids['t1'])):
        extension = '.pt' if arm == 't1' else '.joblib'
        files = {'models/whole' + extension: b'model', 'calibrators/whole.joblib': b'calibrator'}
        manifests[run_id] = {
            'schema': 'premove-run-artifacts-v1', 'run_id': run_id, 'arm': arm,
            'role': 'DEVELOPMENT_ONLY',
            'files': {name: {'sha256': hashlib.sha256(content).hexdigest(),
                             'bytes': len(content)} for name, content in files.items()},
        }
        results[run_id] = {'schema': 'premove-training-run-v1', 'run_id': run_id,
                           'role': 'DEVELOPMENT_ONLY', 'whole_model_status': 'TRAINED'}
        objects.update(premove.RUNS + run_id + '/' + name for name in files)
    missing_id = run_ids['missing']
    missing_extension = '.pt'
    missing_files = {
        'models/whole' + missing_extension: b'missing model',
        'calibrators/whole.joblib': b'calibrator',
    }
    manifests[missing_id] = {
        'schema': 'premove-run-artifacts-v1', 'run_id': missing_id, 'arm': 't1',
        'role': 'DEVELOPMENT_ONLY',
        'files': {name: {'sha256': hashlib.sha256(content).hexdigest(),
                         'bytes': len(content)} for name, content in missing_files.items()},
    }
    results[missing_id] = {'schema': 'premove-training-run-v1', 'run_id': missing_id,
                           'role': 'DEVELOPMENT_ONLY', 'whole_model_status': 'TRAINED'}
    objects.add(premove.RUNS + missing_id + '/calibrators/whole.joblib')
    partial_id = run_ids['partial']
    manifests[partial_id] = {
        'schema': 'premove-run-artifacts-v1', 'run_id': partial_id, 'arm': 't1',
        'role': 'DEVELOPMENT_ONLY', 'files': {},
    }
    results[partial_id] = {'schema': 'premove-training-run-v1', 'run_id': partial_id,
                           'role': 'DEVELOPMENT_ONLY', 'whole_model_status': 'TRAINED'}

    class Storage:
        def get_object(self, Bucket, Key):
            run_id = Key.split('/')[-2]
            record = results[run_id] if Key.endswith('/result.json') else manifests[run_id]
            return {'Body': io.BytesIO(json.dumps(record).encode())}

        def head_object(self, Bucket, Key):
            if Key not in objects:
                raise ClientError({'Error': {'Code': '404'}}, 'HeadObject')
            run_id, name = Key[len(premove.RUNS):].split('/', 1)
            record = manifests[run_id]['files'][name]
            return {'ContentLength': record['bytes']}

    monkeypatch.setattr(mart_b05_api, 'get_s3_client', Storage)
    monkeypatch.setattr(mart_b05_api, 'HF_EVIDENCE_BUCKET', 'bucket')
    monkeypatch.setattr(premove, 'list_runs', lambda s3, bucket: {'runs': [
        {'run_id': run_ids['b1'], 'arm': 'b1', 'state': 'completed'},
        {'run_id': run_ids['t1'], 'arm': 't1', 'state': 'completed'},
        {'run_id': partial_id, 'arm': 't1', 'state': 'completed'},
        {'run_id': missing_id, 'arm': 't1', 'state': 'completed'},
        {'run_id': 'e' * 64, 'arm': 't1', 'state': 'failed'},
    ]})
    app = FastAPI()
    app.include_router(mart_b05_api.router)
    response = TestClient(app).get('/api/mart-ablation/premove-runs')
    assert response.status_code == 200
    assert [run['run_id'] for run in response.json()['runs']] == [
        run_ids['b1'], run_ids['t1']]


def test_challenger_run_selection_reserves_staging_job(tmp_path, monkeypatch):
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
    body.update(premove_run_id='2' * 64, n88_run_id='3' * 64)
    response = client.post('/api/mart-ablation/jobs', json=body)
    assert response.status_code == 202
    job_id = response.json()['job_id']
    assert response.json()['challenger_comparison'] is True
    mart_b05_api._JOBS[job_id]['state'] = 'STAGING_CHALLENGERS'
    second = client.post('/api/mart-ablation/jobs', json={'pages': body['pages']})
    assert second.status_code == 409


def test_quick_pack_requires_n88_to_use_selected_premove(tmp_path, monkeypatch):
    job = tmp_path / 'job'
    job.mkdir()

    def pprint(_s3, _bucket, _base, run_id, descriptor):
        descriptor['pprint_run_id'] = run_id

    def premove(_s3, _bucket, _base, run_id, descriptor):
        descriptor.update(premove_run_id=run_id, premove_pprint_run_id='a' * 64)

    def n88(_s3, _bucket, _base, run_id, descriptor):
        descriptor.update(n88_run_id=run_id, n88_pprint_run_id='a' * 64,
                          n88_premove_run_id=None)

    monkeypatch.setattr(mart_b05_api, '_stage_pprint', pprint)
    monkeypatch.setattr(mart_b05_api, '_stage_premove', premove)
    monkeypatch.setattr(mart_b05_api, '_stage_n88', n88)
    with pytest.raises(ValueError, match='trained with the selected p_remove'):
        mart_b05_api._stage_challengers(None, None, job, {
            'pprint_run_id': 'a' * 64,
            'premove_run_id': 'b' * 64,
            'n88_run_id': 'c' * 64,
        }, strict_pack=True)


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
        'runs': [{'run_id': run, 'model': 'N88', 'pages': 3,
                  'premove_run_id': None, 'pprint_run_id': None}]}

    files.pop('models/whole.pt')
    commit = json.dumps({'schema': 'a5-n88-training-run-v1', 'run_id': run, 'files': files}).encode()
    assert client.get('/api/mart-ablation/n88-runs').json() == {'runs': []}
