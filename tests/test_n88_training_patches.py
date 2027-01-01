import numpy as np
import pandas as pd
import pytest

from app.a5_dataset_release import a5_n88_training_service as training
from app.a5_dataset_release import n88_dataset_builder as builder


@pytest.fixture
def pages(tmp_path):
    rng = np.random.default_rng(42)
    shapes = {'large': (60, 70), 'small': (2, 3), 'single': (1, 1)}
    arrays = {}
    refs = {}
    for page, shape in shapes.items():
        folder = tmp_path / page
        folder.mkdir()
        arrays[page] = {}
        for name in builder.CHANNELS:
            dtype = np.dtype(builder.DTYPES[name])
            if dtype == np.uint8:
                values = rng.integers(0, 256, shape, dtype=np.uint8)
            else:
                values = rng.uniform(-5, 25, shape).astype(np.float32)
            arrays[page][name] = values
            np.save(folder / (name + '.npy'), values)
        refs[('dataset', page)] = {'folder': folder}
    cache = training._PageCache(None, None, refs)
    cache._materialise = lambda ref: ref['folder']
    return cache, arrays


def reference_patch(arrays, y, x):
    h, w = arrays['observed'].shape
    yi = builder.reflected_indices([y], h)
    xi = builder.reflected_indices([x], w)
    result = []
    for name in builder.CHANNELS:
        values = np.asarray(arrays[name][yi[:, :, None], xi[:, None, :]], dtype=np.float32)
        if name in ('observed', 'local_normalised'):
            values /= np.float32(255)
        elif name == 'mask_depth':
            values = np.clip(values / np.float32(16), 0, 1)
        result.append(values[0])
    return np.stack(result)


def test_n88_window_patches_match_reflection_and_preserve_order(pages):
    cache, arrays = pages
    coordinates = [('large', 16, 16), ('small', 0, 0), ('large', 0, 69),
                   ('large', 43, 53), ('single', 0, 0), ('large', 16, 16),
                   ('large', -1, 70), ('large', 44, 54)]
    rows = pd.DataFrame([{'dataset_id': 'dataset', 'page': page, 'y': y, 'x': x}
                         for page, y, x in coordinates])
    expected = np.stack([reference_patch(arrays[page], y, x) for page, y, x in coordinates])
    np.testing.assert_array_equal(cache.patches(rows), expected)
    key = ('dataset', 'large')
    assert all(np.shares_memory(cache.views[key][name], cache.data[key][name])
               and not cache.views[key][name].flags.writeable for name in builder.CHANNELS)
    assert ('dataset', 'small') not in cache.views
    assert ('dataset', 'single') not in cache.views
    np.testing.assert_array_equal(cache.data[key]['observed'], arrays['large']['observed'])
    np.testing.assert_array_equal(cache.data[key]['mask_depth'], arrays['large']['mask_depth'])


def test_n88_window_views_follow_page_cache_eviction(pages, monkeypatch):
    cache, _ = pages
    monkeypatch.setattr(training, 'MEMMAPPED_PAGES', 1)
    def row(page, y, x):
        return pd.DataFrame([{'dataset_id': 'dataset', 'page': page, 'y': y, 'x': x}])
    cache.patches(row('large', 20, 20))
    assert ('dataset', 'large') in cache.views
    cache.patches(row('small', 0, 0))
    assert ('dataset', 'large') not in cache.data
    assert ('dataset', 'large') not in cache.views
    cache.patches(row('large', 20, 20))
    assert ('dataset', 'large') in cache.views


@pytest.mark.parametrize('y,x', [(20, 20), (0, 0)])
def test_n88_window_patches_reject_nonfinite_values(pages, y, x):
    cache, _ = pages
    arrays = cache.get('dataset', 'large')
    altered = dict(arrays)
    altered['p_annotation'] = np.full((60, 70), np.nan, np.float32)
    cache.data[('dataset', 'large')] = altered
    rows = pd.DataFrame([{'dataset_id': 'dataset', 'page': 'large', 'y': y, 'x': x}])
    with pytest.raises(ValueError, match='Non-finite'):
        cache.patches(rows)
