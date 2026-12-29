import numpy as np
import pytest
import cv2

from app.a5_dataset_release.n88_dataset_builder import (
    LABELS, notebook87_truth_labels, paired_truth_labels, registered_observed_validity,
)


def test_observed_validity_uses_returned_to_clean_homography():
    matrix = np.array([[1., 0., 2.], [0., 1., 1.], [0., 0., 1.]])
    valid = registered_observed_validity((3, 4), (6, 8), matrix)
    expected = np.zeros((6, 8), dtype=bool)
    expected[1:4, 2:6] = True
    np.testing.assert_array_equal(valid, expected)


def test_observed_validity_rejects_singular_homography():
    with pytest.raises(ValueError, match='invertible'):
        registered_observed_validity((3, 4), (6, 8), np.zeros((3, 3)))


def test_paired_truth_rejects_non_reproducible_registration():
    image = np.full((60, 60), 255, np.uint8)
    observed = image.copy()
    observed[20, 20] = 0
    with pytest.raises(ValueError, match='reproduce'):
        paired_truth_labels(image, observed, image, np.eye(3), np.zeros_like(image))


def test_affine_rescue_replay_requires_exact_linear_warp():
    rng = np.random.default_rng(42)
    original = rng.integers(0, 256, (60, 60), dtype=np.uint8)
    matrix = np.array([[.9, -.03, 2.4], [.04, .95, 1.7], [0., 0., 1.]])
    observed = cv2.warpAffine(original, matrix[:2], (60, 60),
                              flags=cv2.INTER_LINEAR, borderValue=255)
    clean = np.full((60, 60), 255, np.uint8)
    ambiguous = np.zeros_like(clean)
    with pytest.raises(ValueError, match='reproduce'):
        paired_truth_labels(clean, observed, original, matrix, ambiguous)
    labels, valid = paired_truth_labels(clean, observed, original, matrix, ambiguous, affine=True)
    assert labels.shape == valid.shape == clean.shape
    observed[10, 10] ^= 1
    with pytest.raises(ValueError, match='reproduce'):
        paired_truth_labels(clean, observed, original, matrix, ambiguous, affine=True)
    matrix[2, 0] = .01
    with pytest.raises(ValueError, match='affine matrix'):
        paired_truth_labels(clean, observed, original, matrix, ambiguous, affine=True)


def test_truth_classes_use_validity_tolerance_and_observed_darkness():
    clean = np.full((61, 61), 255, np.uint8)
    clean[30, 30] = 0
    observed = np.full_like(clean, 255)
    observed[5, 5] = 0
    observed[10, 10] = 0
    ambiguous = np.zeros_like(clean)
    ambiguous[30, 30:32] = 1
    ambiguous[5, 5] = ambiguous[10, 10] = ambiguous[20, 20] = 1
    valid = np.ones_like(clean)
    valid[10, 10] = 0

    labels = notebook87_truth_labels(clean, observed, ambiguous, valid, 1)

    assert labels[30, 30] == labels[30, 31] == LABELS['PRINT']
    assert labels[5, 5] == LABELS['ANNOTATION']
    assert labels[10, 10] == labels[20, 20] == LABELS['UNCERTAIN']
    assert labels[0, 0] == -1


@pytest.mark.parametrize('radius', [0, -1, 1.5, True])
def test_rejects_invalid_tolerance(radius):
    image = np.full((50, 50), 255, np.uint8)
    with pytest.raises(ValueError, match='tolerance'):
        notebook87_truth_labels(image, image, image, image, radius)


def test_rejects_misaligned_inputs():
    image = np.full((50, 50), 255, np.uint8)
    with pytest.raises(ValueError, match='aligned'):
        notebook87_truth_labels(image, image[:49], image, image, 1)
