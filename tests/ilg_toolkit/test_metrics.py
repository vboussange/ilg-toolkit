"""Tests for conductance and embedding stability (ICC) metrics."""

import numpy as np
import pytest
from ilg_toolkit import compute_conductance_stability, compute_embedding_stability


def test_conductance_stability_identical_maps_gives_unit_icc():
    rng = np.random.default_rng(0)
    base = np.exp(rng.normal(0.0, 1.0, size=(8, 8)))
    identical = np.stack([base] * 4, axis=0)
    metrics, _, _, _ = compute_conductance_stability(identical)
    assert metrics["icc"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["mean_pair_pearson"] == pytest.approx(1.0, abs=1e-12)


def test_embedding_stability_is_invariant_to_orthogonal_rotations():
    rng = np.random.default_rng(0)
    emb_base = rng.normal(0.0, 1.0, size=(6, 6, 4))
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    emb_rot = np.einsum("hwc,cd->hwd", emb_base, q)
    metrics, _, _ = compute_embedding_stability(np.stack([emb_base, emb_rot], axis=0))
    assert metrics["icc"] == pytest.approx(1.0, abs=1e-10)
    assert metrics["icc_local_metric"] == pytest.approx(1.0, abs=1e-10)
