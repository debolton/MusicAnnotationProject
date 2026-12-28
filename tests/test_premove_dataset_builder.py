import numpy as np

from app.a5_dataset_release.v89_p_remove_dataset_builder import LABELS, truth_labels


def test_truth_labels_cover_all_four_classes():
    clean = np.full((60, 60), 255, np.uint8)
    clean[20:40, 20:40] = 0
    observed = np.full(clean.shape, 255, np.uint8)
    observed[28:32, 28:32] = 0
    candidates = np.zeros(clean.shape, bool)
    for y, x in [(2, 2), (30, 30), (24, 24), (20, 20)]:
        candidates[y, x] = True
    labels = truth_labels(clean, observed, candidates)
    assert labels[2, 2] == LABELS['REMOVE']
    assert labels[30, 30] == LABELS['PROTECT']
    assert labels[24, 24] == LABELS['RECONSTRUCT']
    assert labels[20, 20] == LABELS['UNCERTAIN']
    assert (labels[~candidates] == -1).all()
