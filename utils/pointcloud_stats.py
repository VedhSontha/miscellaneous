import numpy as np
from typing import Dict


def compute_bounding_box(points: np.ndarray) -> Dict[str, np.ndarray]:
    """Returns min/max corners and centroid for an (N, 3) point cloud array."""
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected point cloud of shape (N, 3)")
    return {
        "min_bound": points.min(axis=0),
        "max_bound": points.max(axis=0),
        "centroid": points.mean(axis=0),
    }
