"""Tests for GeoTIFF conductance export."""

import numpy as np
import pytest
from ilg_toolkit.visualization import save_conductance_geotiff


def test_save_conductance_geotiff_roundtrip(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_bounds

    arr = np.linspace(0.5, 5.0, 24, dtype=np.float32).reshape(4, 6)
    out = save_conductance_geotiff(
        tmp_path / "c.tif",
        arr,
        crs="EPSG:32616",
        transform=from_bounds(0, 0, 60, 40, 6, 4),
        description="test map",
    )
    with rasterio.open(out) as ds:
        assert ds.count == 2
        assert ds.shape == (4, 6)
        b1 = ds.read(1)
        b2 = ds.read(2)
    assert np.isclose(b1.mean(), 0.0, atol=1e-5)
    assert np.allclose(b2, arr, atol=1e-5)
