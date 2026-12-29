"""Export high-resolution conductance maps to georeferenced 2-band GeoTIFFs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def save_conductance_geotiff(
    output_path: str | Path,
    conductance: np.ndarray,
    *,
    reference_raster: str | Path | None = None,
    crs: Any | None = None,
    transform: Any | None = None,
    description: str = "",
    floor: float = 1e-12,
) -> Path:
    """Writes a 2-band float32 DEFLATE GeoTIFF (centered log-conductance & conductance).

    Args:
        output_path: Destination ``.tif`` file path.
        conductance: Positive 2D conductance array ``(height, width)`` at any resolution.
        reference_raster: Optional reference GeoTIFF providing ``crs`` and ``transform``
            (bounds preserved; pixel resolution adapts to ``conductance.shape``).
        crs: Explicit CRS if ``reference_raster`` is not provided.
        transform: Explicit affine transform if ``reference_raster`` is not provided.
        description: Optional TIFF description tag.
        floor: Positive lower clip before computing ``log(conductance)``.

    Returns:
        Resolved output ``Path``.
    """
    try:
        import rasterio
        from rasterio.transform import from_bounds
    except ImportError as exc:
        raise ImportError(
            "GeoTIFF export requires `rasterio`: `pip install ilg-toolkit[viz]`."
        ) from exc

    c = np.asarray(conductance, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError(f"Expected 2D conductance array, got shape {c.shape}")
    h, w = c.shape

    if reference_raster is not None:
        with rasterio.open(reference_raster) as ref:
            crs = ref.crs if crs is None else crs
            if transform is None:
                transform = from_bounds(*ref.bounds, width=w, height=h)
    if crs is None or transform is None:
        raise ValueError("Provide either reference_raster or both crs and transform")

    log_c = np.log(np.clip(c, floor, None))
    centered = (log_c - float(np.mean(log_c))).astype(np.float32)
    c_f32 = c.astype(np.float32)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": w,
        "height": h,
        "count": 2,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "predictor": 3,
    }
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(centered, 1)
        dst.write(c_f32, 2)
        dst.set_band_description(1, "centered_log_conductance")
        dst.set_band_description(2, "conductance")
        if description:
            dst.update_tags(description=description, AREA_OR_POINT="Area")
    return out_path
