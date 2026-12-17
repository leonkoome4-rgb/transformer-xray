import numpy as np

from app.projection import pca_2d, project_layers


def test_pca_shape_and_centering():
    x = np.random.default_rng(1).normal(size=(7, 32))
    out = pca_2d(x)
    assert out.shape == (7, 2)
    assert np.allclose(out.mean(axis=0), 0, atol=1e-9)


def test_pca_handles_tiny_inputs():
    assert pca_2d(np.zeros((0, 8))).shape == (0, 2)
    assert pca_2d(np.ones((1, 8))).shape == (1, 2)
    assert pca_2d(np.random.default_rng(2).normal(size=(2, 8))).shape == (2, 2)


def test_layers_are_scaled_into_unit_box():
    rng = np.random.default_rng(3)
    layers = [rng.normal(size=(6, 24)) * s for s in (1, 50, 0.01)]
    for layer in project_layers(layers):
        pts = np.array(layer)
        assert pts.shape == (6, 2)
        assert np.abs(pts).max() <= 1 + 1e-6


def test_alignment_undoes_a_flip():
    # The same vectors, mirrored, should land in the same place after alignment.
    x = np.random.default_rng(4).normal(size=(8, 10))
    a, b = project_layers([x, -x])
    assert np.allclose(a, b, atol=1e-3)
