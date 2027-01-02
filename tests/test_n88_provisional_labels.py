import io
import json

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.a5_dataset_release import a5_native_pipeline as native
from app.a5_dataset_release import a5_n87_replacement
from app.a5_dataset_release import a5_selfserve_routes as routes
from app.a5_dataset_release import a5_n88_training_routes as training_routes
from app.a5_dataset_release import a5_n88_training_service as training


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.reads = []

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        self.objects[Key] = bytes(Body)

    def get_object(self, *, Bucket, Key):
        self.reads.append(Key)
        if Key not in self.objects:
            error = RuntimeError('NoSuchKey')
            error.response = {'Error': {'Code': 'NoSuchKey'}}
            raise error
        data = self.objects[Key]
        return {'Body': io.BytesIO(data), 'ContentLength': len(data)}

    def list_objects_v2(self, *, Bucket, Prefix, MaxKeys, **kwargs):
        return {'Contents': [{'Key': key} for key in self.objects if key.startswith(Prefix)],
                'IsTruncated': False}


def test_training_cohort_inventory_lists_saved_documents_and_pages(monkeypatch):
    s3 = MemoryS3()
    definition = {'schema': 'a5-n88-training-cohort-v1', 'pages': 3,
                  'source_groups': ['one', 'two', 'three']}
    raw = json.dumps(definition, sort_keys=True, separators=(',', ':')).encode()
    cohort_id = training.sha(raw)
    key = training.COHORTS_PREFIX + cohort_id + '/cohort.json'
    s3.objects[key] = raw
    s3.objects[training.COHORTS_PREFIX + 'a' * 64 + '/cohort.json'] = b'{}'
    calls = []

    def list_page(**kwargs):
        calls.append(kwargs)
        if 'ContinuationToken' not in kwargs:
            return {'Contents': [{'Key': training.COHORTS_PREFIX + 'not-a-cohort/cohort.json'}],
                    'IsTruncated': True, 'NextContinuationToken': 'next'}
        return {'Contents': [{'Key': key} for key in s3.objects], 'IsTruncated': False}

    monkeypatch.setattr(s3, 'list_objects_v2', list_page)
    monkeypatch.setattr(training_routes, 'connection', lambda: (s3, 'bucket'))
    app = FastAPI()
    app.include_router(training_routes.router)
    response = TestClient(app).get('/api/a5-n88-training/cohorts')
    assert response.status_code == 200
    assert response.json() == {'cohorts': [{'cohort_id': cohort_id, 'pages': 3,
                                            'source_groups': ['one', 'two', 'three'],
                                            'pprint_run_id': None}]}
    assert calls[1]['ContinuationToken'] == 'next'


def test_n88_refuses_premove_run_from_different_pprint_lineage(monkeypatch):
    import sys
    import types

    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setattr(training, 'load_cohort', lambda *args: (
        {'pprint_run_id': 'a' * 64}, None, None))
    from app.premove_training import premove_training_service
    monkeypatch.setattr(premove_training_service, 'saved', lambda *args: {
        'whole_model_status': 'TRAINED', 'pprint_run_id': 'b' * 64})
    with pytest.raises(ValueError, match='same p_print run'):
        training.start(object(), 'bucket', 'c' * 64, premove_run_id='d' * 64)


def png(array):
    success, data = cv2.imencode('.png', array)
    assert success
    return data.tobytes()


def make_source(with_registration_review=False, page='page1', source_group='group1',
                affine_rescue=False):
    s3 = MemoryS3()
    n87_id = routes.sha((page + source_group).encode())
    batch_id = routes.sha((page + source_group + 'batch').encode())[:32]
    clean = np.full((60, 60), 255, np.uint8)
    clean[30, 30] = 0
    observed = clean.copy()
    observed[10, 10] = 0
    observed[12, 12] = 80 + (sum(source_group.encode()) % 100)
    original = observed.copy()
    matrix = np.eye(3)
    if affine_rescue:
        matrix = np.array([[.9, -.03, 2.4], [.04, .95, 1.7], [0., 0., 1.]])
        observed = cv2.warpAffine(original, matrix[:2], (60, 60),
                                  flags=cv2.INTER_LINEAR, borderValue=255)
    mask = np.zeros_like(clean)
    mask[10, 10] = mask[30, 30] = 255
    ambiguous = (mask > 0).astype(np.uint8)
    npz = io.BytesIO()
    np.savez_compressed(npz, ambiguous=ambiguous,
                         p_annotation=np.zeros_like(clean, dtype=np.float32),
                         p_print=np.full_like(clean, np.nan, dtype=np.float32))
    inputs = {
        'clean.png': png(clean), 'returned_aligned.png': png(observed),
        'clean_original.bin': png(clean), 'returned_original.bin': png(original),
        'authoritative_mask.png': png(mask), 'homography.json': json.dumps(matrix.tolist()).encode(),
    }
    files = {name: routes.sha(data) for name, data in inputs.items()}
    meta = {
        'page': page, 'source_group': source_group,
        'intended_use': 'model_training', 'files': files,
        'review': {'approved': True, 'mask_sha256': files['authoritative_mask.png']},
    }
    entry = {'page': page, 'files': files, 'review': meta['review']}
    if affine_rescue:
        meta['registration'] = entry['registration'] = {'rescue_method': 'affine'}
    if with_registration_review:
        entry['registration_review'] = {
            'accepted': True, 'aligned_sha256': files['returned_aligned.png'],
            'homography_sha256': files['homography.json'],
        }
    payload = {'schema': 'paired-scans-v1', 'batch_id': batch_id,
               'source_group': source_group, 'intended_use': 'model_training',
               'pages': [entry]}
    lock = routes.sha(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                  ensure_ascii=False).encode())
    batch_base = native.PREFIX.removesuffix('releases/') + 'batches/' + batch_id + '/'
    s3.objects[batch_base + 'manifest.json'] = json.dumps({
        'batch_id': batch_id, 'lock_id': lock, 'state': 'PUBLISHED',
    }).encode()
    s3.objects[batch_base + 'locks/' + lock + '.json'] = json.dumps({
        'lock_id': lock, 'payload': payload,
    }).encode()
    pair_base = native.release_prefix(lock)
    s3.objects[pair_base + 'COMMIT.json'] = json.dumps({
        'schema': 'paired-scans-v1', 'lock_id': lock, 'pages': 1,
        'intended_use': 'model_training',
    }).encode()
    s3.objects[pair_base + 'pages/' + page + '/metadata.json'] = json.dumps(meta).encode()
    for name, data in inputs.items():
        s3.objects[pair_base + 'pages/' + page + '/' + name] = data
    a1 = png(observed)
    manifest = {
        'schema': 'a5-n87-a1-evidence-v3', 'clean_truth_read': False, 'model_training': False,
        'intended_use': 'model_training',
        'checkpoint_sha256': 'd' * 64, 'v89_operator_sha256': 'e' * 64,
        'n87_settings': {'conf': 0.20},
        'pages': [{'page': page, 'source_group': source_group,
                   'intended_use': 'model_training',
                   'observed_sha256': files['returned_aligned.png'],
                   'reviewed_mask_sha256': files['authoritative_mask.png'],
                   'outputs': {'arrays.npz': routes.sha(npz.getvalue()),
                               'A1_BASELINE.png': routes.sha(a1)}}],
    }
    source = {
        'source_identity.json': json.dumps({'source_lock': lock, 'selected_pages': [page],
                                             'post_lock_truth': False,
                                             'training_authorised': False,
                                             'intended_use': 'model_training'}).encode(),
        'manifest.json': json.dumps(manifest).encode(),
        page + '/observed.png': inputs['returned_aligned.png'],
        page + '/reviewed_seed.png': inputs['authoritative_mask.png'],
        page + '/arrays.npz': npz.getvalue(), page + '/A1_BASELINE.png': a1,
    }
    base = routes.N87 + n87_id + '/'
    for name, data in source.items():
        s3.objects[base + name] = data
    s3.objects[base + 'COMMIT.json'] = json.dumps({
        'schema': 'a5-build-only-v1',
        'files': {name: routes.sha(data) for name, data in source.items()},
    }).encode()
    return s3, n87_id, lock, page


def test_post_lock_labels_are_published_as_provisional(monkeypatch):
    s3, n87_id, _, page = make_source()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    result = routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert result['training_ready'] is False
    assert result['pages'][0]['registration_review_verified'] is False
    assert result['pages'][0]['print'] == result['pages'][0]['annotation'] == 1
    base = routes.N88_LABELS + result['release_id'] + '/'
    with np.load(io.BytesIO(s3.objects[base + page + '/labels.npz']), allow_pickle=False) as data:
        assert data['labels'][30, 30] == 0
        assert data['labels'][10, 10] == 1
    assert base + 'COMMIT.json' in s3.objects
    source = training.list_n87_sources(s3, 'bucket')['sources'][0]
    assert source['labels_built'] is True
    assert source['no_labels_exist'] is False
    assert not any(key.startswith(routes.N88_LABEL_OUTCOMES) for key in s3.objects)


def test_pprint_challenger_rebuilds_n88_channels_before_truth_read(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from app.pprint_training import pprint_run_runtime

    s3, n87_id, _, page = make_source()
    run_id = 'f' * 64
    operator_source = tmp_path / 'operator.py'
    operator_source.write_text('frozen operator')
    monkeypatch.setenv('A5_N87_V89_OPERATOR', str(operator_source))
    monkeypatch.setenv('A5_N87_PRINT_BUNDLE', str(tmp_path / 'p_print'))
    monkeypatch.setenv('A5_N87_REMOVE_BUNDLE', str(tmp_path / 'p_remove'))
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))

    class Operator:
        def run_page(self, observed, seed, page):
            assert not any(key.endswith(('/clean.png', '/clean_original.bin', '/returned_original.bin'))
                           for key in s3.reads)
            return SimpleNamespace(p_print=np.full(observed.shape, 0.42, np.float32))

    monkeypatch.setattr(pprint_run_runtime, 'load_operator', lambda *args, **kwargs: (
        Operator(), {'pprint_run_id': run_id, 'pprint_threshold': 0.8}))
    result = routes.build_n88_provisional_labels(routes.Release(
        release_id=n87_id, pprint_run_id=run_id))
    assert result['pprint_run_id'] == run_id
    assert result['pprint_identity']['pprint_threshold'] == 0.8
    base = routes.N88_LABELS + result['release_id'] + '/'
    with np.load(io.BytesIO(s3.objects[
            base + 'observable_channel_cache/' + page + '/observable_channels.npz']),
            allow_pickle=False) as channels:
        assert channels['p_print_value'][10, 10] == pytest.approx(0.42)
        assert channels['p_print_available'][10, 10] == 1
    labelled = training._label_release(s3, 'bucket', result['release_id'])
    assert labelled['manifest']['pprint_run_id'] == run_id


def test_unlabelled_pages_are_skipped_while_other_pages_are_published(monkeypatch):
    s3, n87_id, lock, page = make_source(with_registration_review=True)
    base = routes.N87 + n87_id + '/'
    commit = json.loads(s3.objects[base + 'COMMIT.json'])
    identity = json.loads(s3.objects[base + 'source_identity.json'])
    manifest = json.loads(s3.objects[base + 'manifest.json'])
    second = 'page2'
    identity['selected_pages'].append(second)
    record = dict(manifest['pages'][0], page=second)
    record['outputs'] = dict(record['outputs'])
    for name in ('observed.png', 'reviewed_seed.png', 'A1_BASELINE.png'):
        s3.objects[base + second + '/' + name] = s3.objects[base + page + '/' + name]
    with np.load(io.BytesIO(s3.objects[base + page + '/arrays.npz']), allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    arrays['ambiguous'] = np.zeros_like(arrays['ambiguous'])
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    s3.objects[base + second + '/arrays.npz'] = buffer.getvalue()
    record['outputs']['arrays.npz'] = routes.sha(buffer.getvalue())
    manifest['pages'].append(record)
    for name, value in [('source_identity.json', identity), ('manifest.json', manifest)]:
        s3.objects[base + name] = json.dumps(value).encode()
    for name in ('source_identity.json', 'manifest.json', second + '/observed.png',
                 second + '/reviewed_seed.png', second + '/A1_BASELINE.png', second + '/arrays.npz'):
        commit['files'][name] = routes.sha(s3.objects[base + name])
    s3.objects[base + 'COMMIT.json'] = json.dumps(commit).encode()
    pair_base = native.release_prefix(lock)
    for name in ('metadata.json', *native.REQUIRED, 'clean_original.bin', 'returned_original.bin'):
        value = s3.objects[pair_base + 'pages/' + page + '/' + name]
        if name == 'metadata.json':
            value = json.dumps({**json.loads(value), 'page': second}).encode()
        s3.objects[pair_base + 'pages/' + second + '/' + name] = value
    original_lock = routes.paired_source_lock(s3, 'bucket', lock)
    entry = dict(original_lock['pages'][0], page=second)
    monkeypatch.setattr(routes, 'paired_source_lock', lambda *_: {
        **original_lock, 'pages': original_lock['pages'] + [entry]})
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))

    result = routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert [row['page'] for row in result['pages']] == [page]
    assert result['skipped_pages'] == [{'page': second, 'source_group': 'group1',
                                       'reason': 'NO_AMBIGUOUS_CANDIDATES',
                                       'candidate_pixels': 0, 'uncertain_pixels': 0}]
    label_base = routes.N88_LABELS + result['release_id'] + '/'
    assert not any(key.startswith(label_base + second + '/') for key in s3.objects)
    assert not any(key.startswith(label_base + 'observable_channel_cache/' + second + '/') for key in s3.objects)
    from app.a5_dataset_release import a5_n88_training_service as training
    release = training._label_release(s3, 'bucket', result['release_id'])
    assert set(release['rows'].page) == {page}


@pytest.mark.parametrize(('uncertain', 'reason'), [
    (False, 'NO_AMBIGUOUS_CANDIDATES'),
    (True, 'NO_SUPERVISED_LABELS'),
])
def test_all_unlabelled_pages_return_skip_result_without_publishing(monkeypatch, uncertain, reason):
    s3, n87_id, _, page = make_source()
    base = routes.N87 + n87_id + '/'
    key = page + '/arrays.npz'
    with np.load(io.BytesIO(s3.objects[base + key]), allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    arrays['ambiguous'] = np.zeros_like(arrays['ambiguous'])
    if uncertain:
        arrays['ambiguous'][1, 1] = 1
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    s3.objects[base + key] = buffer.getvalue()
    manifest = json.loads(s3.objects[base + 'manifest.json'])
    manifest['pages'][0]['outputs']['arrays.npz'] = routes.sha(buffer.getvalue())
    s3.objects[base + 'manifest.json'] = json.dumps(manifest).encode()
    commit = json.loads(s3.objects[base + 'COMMIT.json'])
    for name in (key, 'manifest.json'):
        commit['files'][name] = routes.sha(s3.objects[base + name])
    s3.objects[base + 'COMMIT.json'] = json.dumps(commit).encode()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    monkeypatch.setattr(training_routes, 'connection', lambda: (s3, 'bucket'))
    assert training.list_n87_sources(s3, 'bucket')['sources'][0]['no_labels_exist'] is False
    result = routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert result['status'] == 'NO_SUPERVISED_PAGES'
    assert result['pages'] == []
    assert result['skipped_pages'] == [{
        'page': page, 'source_group': 'group1', 'reason': reason,
        'candidate_pixels': int(uncertain), 'uncertain_pixels': int(uncertain),
    }]
    assert 'release_id' not in result
    assert not any(key.startswith(routes.N88_LABELS) for key in s3.objects)
    assert json.loads(s3.objects[routes.N88_LABEL_OUTCOMES + n87_id + '.json']) == result
    source = training.list_n87_sources(s3, 'bucket')['sources'][0]
    assert source['no_labels_exist'] is True
    assert source['labels_built'] is False
    assert training.list_datasets(s3, 'bucket') == {'datasets': [], 'excluded': 0}
    for build, request in [
        (routes.build_n88_provisional_labels, routes.Release(release_id=n87_id)),
        (training_routes.build_labels, training_routes.LabelRequest(release_id=n87_id)),
    ]:
        with pytest.raises(HTTPException) as exc:
            build(request)
        assert exc.value.status_code == 409
        assert exc.value.detail == 'No labels exist for this N87 release'


def test_no_label_outcome_does_not_hide_storage_errors():
    class UnavailableS3(MemoryS3):
        def get_object(self, **kwargs):
            error = RuntimeError('AccessDenied')
            error.response = {'Error': {'Code': 'AccessDenied'}}
            raise error

    with pytest.raises(HTTPException, match='AccessDenied') as exc:
        routes.no_labels_exist(UnavailableS3(), 'bucket', 'a' * 64)
    assert exc.value.status_code == 502


def test_no_label_outcome_rejects_wrong_source():
    s3 = MemoryS3()
    s3.objects[routes.N88_LABEL_OUTCOMES + 'a' * 64 + '.json'] = json.dumps({
        'status': 'NO_SUPERVISED_PAGES', 'source_n87_release': 'b' * 64,
        'pages': [], 'training_ready': False,
    }).encode()
    with pytest.raises(HTTPException, match='Invalid N88 label outcome'):
        routes.no_labels_exist(s3, 'bucket', 'a' * 64)


def test_legacy_n87_roster_is_derived_from_verified_manifest(monkeypatch):
    s3, n87_id, _, page = make_source()
    base = routes.N87 + n87_id + '/'
    identity = json.loads(s3.objects[base + 'source_identity.json'])
    del identity['selected_pages']
    raw = json.dumps(identity).encode()
    s3.objects[base + 'source_identity.json'] = raw
    commit = json.loads(s3.objects[base + 'COMMIT.json'])
    commit['files']['source_identity.json'] = routes.sha(raw)
    s3.objects[base + 'COMMIT.json'] = json.dumps(commit).encode()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    result = routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert [record['page'] for record in result['pages']] == [page]


def test_legacy_n87_roster_must_match_paired_source_lock(monkeypatch):
    s3, n87_id, _, _ = make_source()
    base = routes.N87 + n87_id + '/'
    identity = json.loads(s3.objects[base + 'source_identity.json'])
    del identity['selected_pages']
    identity_raw = json.dumps(identity).encode()
    manifest = json.loads(s3.objects[base + 'manifest.json'])
    manifest['pages'][0]['page'] = 'another_page'
    manifest_raw = json.dumps(manifest).encode()
    commit = json.loads(s3.objects[base + 'COMMIT.json'])
    for name, raw in [('source_identity.json', identity_raw), ('manifest.json', manifest_raw)]:
        s3.objects[base + name] = raw
        commit['files'][name] = routes.sha(raw)
    s3.objects[base + 'COMMIT.json'] = json.dumps(commit).encode()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    with pytest.raises(HTTPException, match='source lock page roster mismatch'):
        routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert not any(key.startswith(routes.N88_LABELS) for key in s3.objects)


def test_affine_rescue_is_replayed_from_locked_registration(monkeypatch):
    s3, n87_id, _, _ = make_source(affine_rescue=True)
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    result = routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert result['pages'][0]['registration_replay'] == 'affine-linear'


def test_changed_registration_method_is_rejected(monkeypatch):
    s3, n87_id, lock, page = make_source(affine_rescue=True)
    key = native.release_prefix(lock) + 'pages/' + page + '/metadata.json'
    metadata = json.loads(s3.objects[key])
    metadata['registration']['rescue_method'] = 'tiled'
    s3.objects[key] = json.dumps(metadata).encode()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    with pytest.raises(HTTPException, match='source lock'):
        routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert not any(key.startswith(routes.N88_LABELS) for key in s3.objects)


def test_n87_generation_does_not_read_clean_page(monkeypatch, tmp_path):
    s3, _, lock, page = make_source(with_registration_review=True)
    for name in native.ASSET_ENV:
        asset = tmp_path / name
        asset.write_bytes(b'asset')
        monkeypatch.setenv(name, str(asset))
    monkeypatch.setattr(native, 'selected', lambda req: (s3, 'bucket', {}))
    monkeypatch.setattr(native, 'n87_completed_sources', lambda *_: set())

    def generate(roster, checkpoint, operator, print_bundle, remove_bundle, contract, out, **kwargs):
        out.mkdir()
        dest = out / page
        dest.mkdir()
        np.savez_compressed(dest / 'arrays.npz', ambiguous=np.zeros((60, 60), np.uint8),
                             p_annotation=np.zeros((60, 60), np.float32),
                             p_print=np.full((60, 60), np.nan, np.float32))
        return {'model_training': False}

    monkeypatch.setattr(a5_n87_replacement, 'generate', generate)
    routes.publish_n87(routes.Pages(lock_id=lock, pages=[page]))
    assert not any(key.endswith('/clean.png') or key.endswith('/clean_original.bin') for key in s3.reads)


def test_post_lock_labels_reject_changed_original(monkeypatch):
    s3, n87_id, lock, page = make_source()
    s3.objects[native.release_prefix(lock) + 'pages/' + page + '/returned_original.bin'] = b'changed'
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    with pytest.raises(HTTPException, match='hash mismatch'):
        routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert not any(key.startswith(routes.N88_LABELS) for key in s3.objects)


def test_registration_approval_can_be_traced_to_source_lock(monkeypatch):
    s3, n87_id, _, _ = make_source(with_registration_review=True)
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    result = routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert result['pages'][0]['mask_approval_verified'] is True
    assert result['pages'][0]['registration_review_verified'] is True


def test_post_lock_labels_reject_mutated_release_metadata(monkeypatch):
    s3, n87_id, lock, page = make_source()
    key = native.release_prefix(lock) + 'pages/' + page + '/metadata.json'
    metadata = json.loads(s3.objects[key])
    metadata['source_group'] = 'another group'
    s3.objects[key] = json.dumps(metadata).encode()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    with pytest.raises(HTTPException, match='source lock'):
        routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert not any(key.startswith(routes.N88_LABELS) for key in s3.objects)


def test_post_lock_labels_reject_source_that_read_truth(monkeypatch):
    s3, n87_id, _, _ = make_source()
    base = routes.N87 + n87_id + '/'
    manifest = json.loads(s3.objects[base + 'manifest.json'])
    manifest['clean_truth_read'] = True
    data = json.dumps(manifest).encode()
    s3.objects[base + 'manifest.json'] = data
    commit = json.loads(s3.objects[base + 'COMMIT.json'])
    commit['files']['manifest.json'] = routes.sha(data)
    s3.objects[base + 'COMMIT.json'] = json.dumps(commit).encode()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    with pytest.raises(HTTPException, match='observable lock'):
        routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))
    assert not any(key.startswith(routes.N88_LABELS) for key in s3.objects)


def test_n88_cohort_requires_three_verified_source_groups(monkeypatch):
    from app.a5_dataset_release import a5_n88_training_service as training

    s3 = MemoryS3()
    release_ids = []
    for number in range(3):
        source, n87_id, _, _ = make_source(
            with_registration_review=True,
            page=f'page{number}',
            source_group=f'group{number}',
        )
        s3.objects.update(source.objects)
        monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
        label_release = routes.build_n88_provisional_labels(
            routes.Release(release_id=n87_id))
        release_ids.append(label_release['release_id'])
    cohort = training.create_cohort(s3, 'bucket', release_ids)
    assert cohort['source_groups'] == ['group0', 'group1', 'group2']
    assert cohort['pages'] == 3
    assert all(fold['overlap_groups'] == 0 for fold in cohort['folds'])


def test_n88_trainer_extracts_ordered_normalised_patches():
    from app.a5_dataset_release import n88_dataset_builder as builder
    from app.a5_dataset_release import a5_n88_training_service as training

    arrays = {
        name: np.zeros((60, 60), dtype=np.dtype(builder.DTYPES[name]))
        for name in builder.CHANNELS
    }
    arrays['observed'].fill(255)
    arrays['local_normalised'].fill(128)
    arrays['mask_depth'].fill(16)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    s3 = MemoryS3()
    s3.objects['cache'] = buffer.getvalue()
    cache = training._PageCache(s3, 'bucket', {
        ('release', 'page1'): {
            'base': '', 'archive': 'cache', 'archive_hash': routes.sha(buffer.getvalue()),
        },
    })
    frame = pd.DataFrame([{
        'dataset_id': 'release', 'page': 'page1', 'y': 20, 'x': 20,
    }])
    patch = cache.patches(frame)
    assert patch.shape == (1, 12, 33, 33)
    assert np.all(patch[0, 0] == 1.0)
    assert np.allclose(patch[0, 1], 128 / 255)
    assert np.all(patch[0, 3] == 1.0)


def test_page_4d_renders_trainer():
    app = FastAPI()
    app.include_router(training_routes.page_router)
    response = TestClient(app).get('/a5-n88-trainer')
    assert response.status_code == 200
    assert 'Contextual Cleanup CNN Trainer' in response.text
    assert 'Build provisional labels' in response.text
    assert '/static/pprint-training/pprint_training.css' in response.text
    assert 'Those datasets do not include training labels' in response.text


def test_sources_list_only_releases_that_can_be_labelled(monkeypatch):
    s3, ready_id, _, _ = make_source(page='ready', source_group='ready')
    reserved, _, lock, page = make_source(page='reserved', source_group='reserved')
    key = native.release_prefix(lock) + 'pages/' + page + '/metadata.json'
    metadata = json.loads(reserved.objects[key])
    metadata['intended_use'] = 'pprint_threshold'
    reserved.objects[key] = json.dumps(metadata).encode()
    orphaned, _, lock, page = make_source(page='orphaned', source_group='orphaned')
    del orphaned.objects[native.release_prefix(lock) + 'COMMIT.json']
    s3.objects.update(reserved.objects)
    s3.objects.update(orphaned.objects)
    monkeypatch.setattr(training_routes, 'connection', lambda: (s3, 'bucket'))

    response = training_routes.sources()

    assert [source['release_id'] for source in response['sources']] == [ready_id]
    assert response['excluded'] == 2
    assert not any(key.endswith(('.png', '.bin', '.npz')) for key in s3.reads)


def test_sources_preflight_does_not_hide_storage_errors(monkeypatch):
    s3, _, lock, _ = make_source()
    get_object = s3.get_object

    def denied(**kwargs):
        if kwargs['Key'] == native.release_prefix(lock) + 'COMMIT.json':
            error = RuntimeError('AccessDenied')
            error.response = {'Error': {'Code': 'AccessDenied'}}
            raise error
        return get_object(**kwargs)

    monkeypatch.setattr(s3, 'get_object', denied)
    with pytest.raises(HTTPException, match='AccessDenied') as exc:
        training.list_n87_sources(s3, 'bucket', selectable_only=True)
    assert exc.value.status_code == 502


def test_invalid_label_release_does_not_break_dataset_list(monkeypatch):
    s3, n87_id, _, _ = make_source()
    monkeypatch.setattr(native, 'connection', lambda: (s3, 'bucket'))
    valid_id = routes.build_n88_provisional_labels(routes.Release(release_id=n87_id))['release_id']
    manifest = json.dumps({'schema': 'a5-n88-provisional-labels-v1', 'training_ready': False,
                           'labels_are_provisional': True}).encode()
    base = routes.N88_LABELS + 'a' * 64 + '/'
    s3.objects[base + 'manifest.json'] = manifest
    s3.objects[base + 'COMMIT.json'] = json.dumps({'schema': 'a5-build-only-v1', 'files': {
        'manifest.json': routes.sha(manifest), 'training_rows.parquet': 'b' * 64,
        'channel_schema.json': 'c' * 64}}).encode()

    response = training.list_datasets(s3, 'bucket')

    assert [item['release_id'] for item in response['datasets']] == [valid_id]
    assert response['excluded'] == 1
