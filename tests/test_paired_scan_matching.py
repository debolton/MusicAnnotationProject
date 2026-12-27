import json
from types import SimpleNamespace

import cv2
import numpy as np
import pymupdf
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jinja2 import Environment, FileSystemLoader

from app.dataset_ingestion import paired_scan_ingestion as paired


@pytest.fixture
def client(monkeypatch):
    objects = {}
    monkeypatch.setattr(paired, 'write_verified', lambda path, data, **kwargs: objects.update({path: data}))
    monkeypatch.setattr(paired, 'request_processing', lambda batch: {'batch_id': batch, 'processing_state': 'QUEUED'})
    app = FastAPI()
    app.include_router(paired.router)
    with TestClient(app) as test_client:
        yield test_client, objects


def image(value):
    return cv2.imencode('.png', np.full((120, 120), value, np.uint8))[1].tobytes()


def pdf(pages):
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=100, height=100)
    data = doc.tobytes()
    doc.close()
    return data


def upload(clean, returned):
    return [('clean', (name, data)) for name, data in clean] + [
        ('returned', (name, data)) for name, data in returned
    ]


def test_preview_and_explicit_matching_preserve_sources(client):
    http, objects = client
    clean = [('first.png', image(10)), ('other.png', image(20))]
    returned = [('different.png', image(30)), ('first.jpg', image(40))]
    response = http.post('/api/paired-scan-ingestion/preview', files=upload(clean, returned))
    assert response.status_code == 200
    assert [page['stem'] for page in response.json()['returned']] == ['different', 'first']
    assert all(page['thumbnail'] for page in response.json()['clean'])

    response = http.post('/api/paired-scan-ingestion/batches/process',
                         data={'name': 'Batch', 'source_group': 'Group', 'pairs': '[1,0]'},
                         files=upload(clean, returned))
    assert response.status_code == 200
    batch = response.json()['batch_id']
    manifest = json.loads(objects[paired.object_path(batch, 'manifest.json')])
    assert manifest['pages']['page-0001']['files']['returned']['name'] == 'first.jpg'
    assert manifest['pages']['page-0002']['files']['returned']['name'] == 'different.png'
    assert objects[paired.page_path(batch, 'page-0001', 'returned_original.bin')] == returned[1][1]


@pytest.mark.parametrize('mapping', ['[0,0]', '[0]', '[0,2]', '[0,true]', '{}', 'invalid'])
def test_invalid_pairings_are_rejected_before_writes(client, mapping):
    http, objects = client
    files = upload([('a.png', image(1)), ('b.png', image(2))],
                   [('x.png', image(3)), ('y.png', image(4))])
    result = http.post('/api/paired-scan-ingestion/batches',
                       data={'name': 'Batch', 'source_group': 'Group', 'pairs': mapping}, files=files)
    assert result.status_code == 422
    assert not objects


def test_pdf_pages_can_be_matched_out_of_order(client):
    http, objects = client
    clean_pdf, returned_pdf = pdf(2), pdf(2)
    files = upload([('clean.pdf', clean_pdf)], [('returned.pdf', returned_pdf)])
    result = http.post('/api/paired-scan-ingestion/preview', files=files)
    assert result.status_code == 200
    assert [p['name'] for p in result.json()['clean']] == ['clean.pdf - page 1', 'clean.pdf - page 2']
    result = http.post('/api/paired-scan-ingestion/batches',
                       data={'name': 'Batch', 'source_group': 'Group', 'pairs': '[1,0]'}, files=files)
    assert result.status_code == 200
    manifest = json.loads(objects[paired.object_path(result.json()['batch_id'], 'manifest.json')])
    source = manifest['pages']['page-0001']['files']['returned']
    assert source['source_name'] == 'returned.pdf'
    assert source['source_page'] == 2
    assert source['source_sha256'] == paired.digest(returned_pdf)
    assert paired.grayscale(objects[paired.page_path(result.json()['batch_id'], 'page-0001', 'returned_original.bin')]).shape == (200, 200)


def test_legacy_stem_matching_remains_available(client):
    http, objects = client
    files = upload([('score.png', image(1))], [('score.png', image(2))])
    response = http.post('/api/paired-scan-ingestion/batches',
                         data={'name': 'Batch', 'source_group': 'Group'}, files=files)
    assert response.status_code == 200
    manifest = json.loads(objects[paired.object_path(response.json()['batch_id'], 'manifest.json')])
    assert list(manifest['pages']) == ['score']


def test_unequal_page_counts_are_rejected(client):
    http, objects = client
    files = upload([('clean.pdf', pdf(2))], [('returned.pdf', pdf(1))])
    result = http.post('/api/paired-scan-ingestion/batches',
                       data={'name': 'Batch', 'source_group': 'Group', 'pairs': '[0]'}, files=files)
    assert result.status_code == 422
    assert not objects


def test_invalid_pdf_is_rejected(client):
    http, _ = client
    result = http.post('/api/paired-scan-ingestion/preview',
                       files=upload([('bad.pdf', b'not a PDF')], [('a.png', image(1))]))
    assert result.status_code == 400


def test_ingestion_and_review_render_as_distinct_pages():
    template = Environment(loader=FileSystemLoader('app/templates')).get_template('paired_scan_ingestion.html')
    ingestion = template.render(review=False, request=SimpleNamespace(url=SimpleNamespace(path='/paired-scan-ingestion')))
    review = template.render(review=True, request=SimpleNamespace(url=SimpleNamespace(path='/paired-scan-review')))
    assert 'id="psi-upload"' in ingestion and 'id="psi-batches"' not in ingestion
    assert 'id="psi-batches"' in review and 'id="psi-upload"' not in review
    assert 'href="/paired-scan-review" data-workflow-step="review"' in review
    assert review.index('id="psi-finish"') < review.index('id="psi-rows"')
    assert '5. Finish Batch' not in review
