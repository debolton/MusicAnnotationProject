import hashlib
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import pytest

from app.a5_dataset_release import a5_selfserve_routes as native_routes
from app.pprint_training import pprint_cohorts as cohorts


@pytest.fixture
def trainer_routes(monkeypatch):
    import app.pprint_training as package

    for name in ('pprint_training_service', 'pprint_jobs', 'pprint_prepare'):
        module = types.ModuleType(name)
        if name == 'pprint_training_service':
            module.DATASETS = cohorts.DATASETS
        monkeypatch.setitem(sys.modules, f'app.pprint_training.{name}', module)
        monkeypatch.setattr(package, name, module, raising=False)

    path = Path(__file__).resolve().parents[1] / 'app/pprint_training/pprint_training_routes.py'
    spec = importlib.util.spec_from_file_location('app.pprint_training._test_routes', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dataset_listing_uses_verified_batch_provenance_and_preserves_legacy(monkeypatch, trainer_routes):
    direct, reconciled, legacy, unverified = ('a' * 64, 'b' * 64, 'c' * 64, 'f' * 64)
    first_lock, second_lock = 'd' * 64, 'e' * 64
    objects = {}

    def put_json(key, value):
        raw = json.dumps(value, sort_keys=True).encode()
        objects[key] = raw
        return hashlib.sha256(raw).hexdigest()

    for dataset_id in (direct, reconciled, legacy, unverified):
        base = cohorts.DATASETS + dataset_id + '/'
        observable = {'pages': [{'page': 'Page Alpha'}]}
        files = {'observable_lock.json': put_json(base + 'observable_lock.json', observable)}
        if dataset_id == direct:
            files['source_identity.json'] = put_json(
                base + 'source_identity.json',
                {'source_lock': first_lock, 'selected_pages': ['Page Alpha']},
            )
        if dataset_id in (reconciled, unverified):
            put_json(native_routes.RECON + dataset_id + '.json', {
                'schema': 'a5-pprint-reconciliation-v1',
                'dataset_id': dataset_id,
                'source_lock': second_lock,
                'selected_pages': ['Page Alpha'],
                'verified': dataset_id == reconciled,
                'observable_semantic_json_sha256': hashlib.sha256(
                    json.dumps(observable, sort_keys=True).encode()
                ).hexdigest(),
            })
        put_json(base + 'COMMIT.json', {'schema': 'a5-build-only-v1', 'files': files})

    batch_base = native_routes.native.PREFIX.removesuffix('releases/') + 'batches/'
    for batch_id, lock, name in [('1' * 32, first_lock, 'Winter scans'),
                                 ('2' * 32, second_lock, 'Summer scans')]:
        put_json(batch_base + batch_id + '/manifest.json',
                 {'batch_id': batch_id, 'lock_id': lock, 'name': name, 'state': 'PUBLISHED'})

    class S3:
        def list_objects_v2(self, **kwargs):
            return {'Contents': [{'Key': key} for key in objects if key.startswith(kwargs['Prefix'])]}

        def get_paginator(self, operation):
            assert operation == 'list_objects_v2'
            return types.SimpleNamespace(paginate=lambda **kwargs: [self.list_objects_v2(**kwargs)])

        def get_object(self, *, Bucket, Key):
            if Key not in objects:
                raise RuntimeError('NoSuchKey')
            raw = objects[Key]
            return {'Body': io.BytesIO(raw), 'ContentLength': len(raw)}

    monkeypatch.setattr(trainer_routes, 'connection', lambda: (S3(), 'bucket'))
    monkeypatch.setattr(cohorts, 'discoverable_details', lambda s3, bucket, dataset_id: {
        'pages': ['Page Alpha'], 'source_group_intended_uses': {}})
    result = trainer_routes.datasets()

    assert result['datasets'] == [direct, reconciled, legacy, unverified]
    assert result['dataset_details'] == [
        {'dataset_id': direct, 'pages': ['Page Alpha'], 'source_group_intended_uses': {}, 'batch_name': 'Winter scans'},
        {'dataset_id': reconciled, 'pages': ['Page Alpha'], 'source_group_intended_uses': {}, 'batch_name': 'Summer scans'},
        {'dataset_id': legacy, 'pages': ['Page Alpha'], 'source_group_intended_uses': {}, 'batch_name': None},
        {'dataset_id': unverified, 'pages': ['Page Alpha'], 'source_group_intended_uses': {}, 'batch_name': None},
    ]


def test_source_designation_route_validates_and_passes_through(monkeypatch, trainer_routes):
    dataset_id = 'a' * 64
    uses = {'historic': 'pprint_comparison'}
    calls = []
    monkeypatch.setattr(trainer_routes, 'connection', lambda: ('storage', 'bucket'))
    monkeypatch.setattr(cohorts, 'designate', lambda *args: calls.append(args) or {'saved': True})
    result = trainer_routes.designate_source(
        dataset_id, trainer_routes.SourceDesignation(source_group_intended_uses=uses))
    assert result == {'saved': True}
    assert calls == [('storage', 'bucket', dataset_id, uses)]
    with pytest.raises(trainer_routes.HTTPException) as error:
        trainer_routes.designate_source(
            'invalid', trainer_routes.SourceDesignation(source_group_intended_uses=uses))
    assert error.value.status_code == 422
