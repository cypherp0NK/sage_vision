"""How well does a predicted map match where people really looked?"""

import numpy as np

from .features import blur


def count_map(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Number of fixations in each grid cell. `points` holds x, y fractions."""
    rows, cols = shape
    r = np.minimum((points[:, 1] * rows).astype(int), rows - 1)
    c = np.minimum((points[:, 0] * cols).astype(int), cols - 1)
    return np.bincount(r * cols + c, minlength=rows * cols).reshape(rows, cols).astype(float)


def nss(p: np.ndarray, counts: np.ndarray) -> float:
    """Normalised scanpath saliency: how many standard deviations above the map's average the
    prediction is at the places people looked. 0 = chance."""
    spread = p.std()
    if spread <= 1e-9 * abs(p.mean()):  # flat, apart from rounding
        return 0.0
    return float(((p - p.mean()) / spread * counts).sum() / counts.sum())


def auc(p: np.ndarray, counts: np.ndarray) -> float:
    """Chance that a looked-at cell is ranked above a random cell. 0.5 = guessing."""
    values, inverse = np.unique(p.ravel(), return_inverse=True)
    looked = np.bincount(inverse, weights=counts.ravel(), minlength=len(values))
    everywhere = np.bincount(inverse, minlength=len(values)).astype(float)
    below = np.cumsum(everywhere) - everywhere
    return float((looked * (below + everywhere / 2)).sum() / looked.sum() / everywhere.sum())


def correlation(p: np.ndarray, counts: np.ndarray, sigma: float = 2.0) -> float:
    """Pearson correlation with the smoothed map of real fixations."""
    truth = blur(counts, sigma)
    if p.std() == 0 or truth.std() == 0:
        return 0.0
    return float(np.corrcoef(p.ravel(), truth.ravel())[0, 1])


def bits(p: np.ndarray, reference: np.ndarray, counts: np.ndarray) -> float:
    """Information gained over `reference`, in bits per fixation."""
    ratio = np.log2(np.maximum(p, 1e-9)) - np.log2(np.maximum(reference, 1e-9))
    return float((ratio * counts).sum() / counts.sum())
