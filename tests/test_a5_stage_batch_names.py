from app.a5_dataset_release import a5_selfserve_routes as routes


def test_obsolete_listing_routes_removed():
    paths = {route.path for route in routes.router.routes}
    assert '/api/a5-native/n87-releases' not in paths
    assert '/api/a5-native/n88-datasets' not in paths
    assert '/api/a5-native/build-n88-from-s3' in paths


def test_batch_names_use_published_matching_manifests(monkeypatch):
    base = routes.native.PREFIX.removesuffix('releases/') + 'batches/'
    batch = 'a' * 32
    lock = 'b' * 64
    manifest_key = f'{base}{batch}/manifest.json'
    manifests = {
        manifest_key: {'batch_id': batch, 'lock_id': lock, 'name': '  Winter scans  ', 'state': 'PUBLISHED'},
        f'{base}{"c" * 32}/manifest.json': {'batch_id': 'c' * 32, 'lock_id': 'd' * 64,
                                             'name': 'Draft', 'state': 'DRAFT'},
    }

    class Paginator:
        def paginate(self, **kwargs):
            assert kwargs == {'Bucket': 'bucket', 'Prefix': base}
            yield {'Contents': [{'Key': manifest_key}, {'Key': base + batch + '/pages/p.png'}]}
            yield {'Contents': [{'Key': f'{base}{"c" * 32}/manifest.json'}]}

    class S3:
        def get_paginator(self, operation):
            assert operation == 'list_objects_v2'
            return Paginator()

    monkeypatch.setattr(routes.native, 'json_at', lambda s3, bucket, key: manifests[key])
    assert routes._batch_names(S3(), 'bucket', {lock, 'd' * 64}) == {lock: 'Winter scans'}


def test_stage_queues_include_batch_name_and_preserve_missing_names(monkeypatch):
    lock, historical_lock = 'a' * 64, 'b' * 64
    release, dataset = 'c' * 64, 'd' * 64
    index = {
        'paired': [lock, historical_lock],
        'n87': {release: {'lock_id': lock, 'pages': ['page-1']}},
        'n88': {dataset: {'n87_id': release, 'lock_id': lock, 'pages': ['page-1']}},
        'pprint': {}, 'premove': {}, 'legacy': [], 'batch_names': {lock: 'Winter scans'},
    }
    monkeypatch.setattr(routes.native, 'connection', lambda: ('s3', 'bucket'))
    monkeypatch.setattr(routes, '_inventory', lambda s3, bucket: index)
    monkeypatch.setattr(routes.native, 'list_pages', lambda s3, bucket, source: ['page-2'])

    result = routes.stage_queues()
    assert result['n87'] == [{'lock_id': historical_lock, 'batch_name': None, 'pages': ['page-2']}]
    assert result['pprint'][0]['batch_name'] == 'Winter scans'
    assert result['premove'][0]['batch_name'] == 'Winter scans'

    index['n88'] = {}
    assert routes.stage_queues()['n88'][0]['batch_name'] == 'Winter scans'
