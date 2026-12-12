import numpy as np
from utils.data_augmentation import apply_random_rotation


def test_rotation_preserves_shape():
    sample = np.zeros((64, 64, 3), dtype=np.uint8)
    out = apply_random_rotation(sample, max_angle=10.0)
    assert out.shape == sample.shape
