"""Squash high-dimensional token vectors down to 2D so we can plot them.

Each layer gets its own PCA, then is rotated to line up with the layer before
it (orthogonal Procrustes). Without that alignment the map would flip and spin
between layers, and you couldn't watch tokens drift as context builds up.
"""

from __future__ import annotations

import numpy as np


def pca_2d(vectors: np.ndarray) -> np.ndarray:
    """Project an (n_tokens, dim) array onto its top 2 principal components."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected a 2D array, got shape {x.shape}")
    n = x.shape[0]
    if n == 0:
        return np.zeros((0, 2))
    x = x - x.mean(axis=0, keepdims=True)
    if n == 1:
        return np.zeros((1, 2))
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    comps = vt[:2]
    out = x @ comps.T
    if out.shape[1] < 2:  # only one component available
        out = np.pad(out, ((0, 0), (0, 2 - out.shape[1])))
    return out


def _normalise(points: np.ndarray) -> np.ndarray:
    scale = np.abs(points).max()
    return points / scale if scale > 1e-12 else points


def _align(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate/reflect `points` to best match `reference` (orthogonal Procrustes)."""
    u, _, vt = np.linalg.svd(points.T @ reference)
    return points @ (u @ vt)


def project_layers(layers: list[np.ndarray]) -> list[list[list[float]]]:
    """2D coordinates for every token at every layer, scaled into [-1, 1]."""
    projected: list[np.ndarray] = []
    for vectors in layers:
        pts = _normalise(pca_2d(vectors))
        if projected:
            pts = _normalise(_align(pts, projected[-1]))
        projected.append(pts)
    return [np.round(p, 4).tolist() for p in projected]
