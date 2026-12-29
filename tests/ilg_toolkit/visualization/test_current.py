"""Tests for Hölder conductance aggregation and cumulative current density."""

import numpy as np
import pytest
from ilg_toolkit.visualization import (
    compute_cumulative_current_density,
    holder_pool_conductance,
)


def test_holder_pool_conductance_preserves_uniform_blocks():
    c_fine = np.ones((8, 8), dtype=np.float64) * 2.0
    c_fine[:4, :] = 0.5
    c_pool = holder_pool_conductance(c_fine, factor=2, alpha=-1.0)
    assert c_pool.shape == (4, 4)
    assert np.allclose(c_pool[:2, :], 0.5)
    assert np.allclose(c_pool[2:, :], 2.0)


def test_cumulative_current_density_conserves_kirchhoff_flux():
    c_fine = np.ones((8, 8), dtype=np.float64) * 2.0
    c_fine[:4, :] = 0.5
    j_cum, pots, n_pairs = compute_cumulative_current_density(
        c_fine, patch_coords=[(1, 2), (6, 5)], patch_size=1, pixel_size_m=1000.0
    )
    assert n_pairs == 1
    assert j_cum.shape == (8, 8)
    assert np.all(j_cum >= 0.0)
    # Kirchhoff conservation across horizontal row 3 (strictly between rows 1 and 6)
    v = pots[(1, 2)] - pots[(6, 5)]
    w_v = 0.5 * (c_fine[:-1, :] + c_fine[1:, :])
    flux = float(np.sum(w_v[3, :] * (v[3, :] - v[4, :])))
    assert abs(flux) == pytest.approx(1.0, rel=1e-9)
