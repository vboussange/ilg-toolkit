"""Tests for AlphaEarth embedding utilities."""

import numpy as np
import pytest
from ilg_toolkit.features import dequantize_alphaearth


def test_dequantize_alphaearth_maps_nodata_and_signed_squares():
    raw = np.array([-128, 0, 127, -127], dtype=np.int8)
    out = dequantize_alphaearth(raw)
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(0.0)
    assert out[2] == pytest.approx((127.0 / 127.5) ** 2, rel=1e-5)
    assert out[3] == pytest.approx(-((127.0 / 127.5) ** 2), rel=1e-5)
