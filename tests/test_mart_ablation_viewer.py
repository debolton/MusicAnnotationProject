import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import mart_b05_api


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
    assert viewer.status_code == 200 and 'C0–C4 whole-page challenger replays' in viewer.text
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
