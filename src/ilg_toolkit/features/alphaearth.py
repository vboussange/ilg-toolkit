"""Download and preprocess AlphaEarth Foundations (AEF) 64-band 10 m embeddings.

Uses the public global Source Cooperative mirror (`tge-labs/aef`, annual v1 COGs)
and reads only the overlapping Cloud-Optimized GeoTIFF windows via `/vsicurl/`.
De-quantizes raw ``int8`` bands (NoData = ``-128``) via ``sign(q) * (q / 127.5)^2``
without L2 renormalization.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


SOURCECOOP_INDEX_URL = "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
SOURCECOOP_BASE_URL = "https://data.source.coop/tge-labs/aef"
AEF_NUM_BANDS = 64
AEF_NODATA = -128


def dequantize_alphaearth(raw: np.ndarray, nodata: int = AEF_NODATA) -> np.ndarray:
    r"""De-quantizes AlphaEarth ``int8`` embeddings to ``float32`` with ``NaN`` for NoData.

    Applies the official AlphaEarth Foundations inverse quantization:
    :math:`x = \operatorname{sign}(q) \cdot (q / 127.5)^2`.
    """
    arr = np.asarray(raw)
    valid = arr != nodata
    q = arr.astype(np.float32)
    out = np.sign(q) * np.square(q / np.float32(127.5))
    out[~valid] = np.nan
    return out


def _require_geo_deps() -> tuple[Any, Any, Any, Any]:
    try:
        import pyarrow.parquet as pq
        import rasterio
        from rasterio.warp import reproject, Resampling, transform_bounds
    except ImportError as exc:
        raise ImportError(
            "AlphaEarth download utilities require optional dependencies: "
            "`pip install ilg-toolkit[alphaearth]` (pyarrow, rasterio)."
        ) from exc
    return pq, rasterio, (Resampling, reproject, transform_bounds)


def load_alphaearth_index(
    cache_path: str | Path | None = None,
    *,
    index_url: str = SOURCECOOP_INDEX_URL,
):
    """Loads (and optionally caches) the global AlphaEarth annual tile index as a Geo/DataFrame."""
    import urllib.request

    pq, _, _ = _require_geo_deps()
    if cache_path is not None:
        cp = Path(cache_path)
        if not cp.exists():
            cp.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(index_url, cp)
        return pq.read_table(cp)
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
        urllib.request.urlretrieve(index_url, tmp.name)
        return pq.read_table(tmp.name)


def _resolve_tile_url(row_path: str, base_url: str = SOURCECOOP_BASE_URL) -> str:
    p = str(row_path).lstrip("/")
    if p.startswith("http://") or p.startswith("https://"):
        url = p
    else:
        url = f"{base_url.rstrip('/')}/{p}"
    return f"/vsicurl/{url}"


def download_alphaearth_for_raster(
    reference_raster: str | Path,
    *,
    year: int = 2024,
    output_path: str | Path | None = None,
    index_cache: str | Path | None = None,
    resampling: str = "average",
    max_workers: int = 4,
    nodata_fill: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Downloads & aligns 64-band AlphaEarth embeddings onto any reference GeoTIFF grid.

    Supports both native ``10 m`` grids and coarser grids (e.g. ``30 m``) via block
    averaging (default ``"average"``) without L2 renormalization.

    Args:
        reference_raster: Path to any georeferenced GeoTIFF defining target CRS,
            transform, width, and height.
        year: AlphaEarth annual vintage year (default ``2024``).
        output_path: Optional output GeoTIFF path (float32, 64 bands, DEFLATE).
        index_cache: Optional local path to cache ``aef_index.parquet``.
        resampling: Resampling method name from ``rasterio.warp.Resampling``
            (default ``"average"``).
        max_workers: Parallel COG window reader threads (default ``4``).
        nodata_fill: Value replacing remaining NaN pixels in the returned array
            (default ``0.0``).

    Returns:
        Tuple ``(array, profile)`` where ``array`` has shape ``(height, width, 64)``
        in ``float32`` and ``profile`` is the target rasterio profile.
    """
    pq, rasterio, (Resampling, reproject, transform_bounds) = _require_geo_deps()
    resamp_enum = getattr(Resampling, resampling)

    with rasterio.open(reference_raster) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        dst_h, dst_w = ref.height, ref.width
        dst_bounds = ref.bounds
        profile = ref.profile.copy()

    wgs_bounds = transform_bounds(dst_crs, "EPSG:4326", *dst_bounds, densify_pts=21)
    min_lon, min_lat, max_lon, max_lat = wgs_bounds

    table = load_alphaearth_index(cache_path=index_cache)
    cols = set(table.column_names)
    years = (
        np.asarray(table["year"].to_pylist()) if "year" in cols else np.full(table.num_rows, year)
    )
    paths = table["path"].to_pylist() if "path" in cols else table["url"].to_pylist()
    lons_min = np.asarray(
        table["wgs84_west"].to_pylist() if "wgs84_west" in cols else table["min_lon"].to_pylist(),
        dtype=np.float64,
    )
    lons_max = np.asarray(
        table["wgs84_east"].to_pylist() if "wgs84_east" in cols else table["max_lon"].to_pylist(),
        dtype=np.float64,
    )
    lats_min = np.asarray(
        table["wgs84_south"].to_pylist() if "wgs84_south" in cols else table["min_lat"].to_pylist(),
        dtype=np.float64,
    )
    lats_max = np.asarray(
        table["wgs84_north"].to_pylist() if "wgs84_north" in cols else table["max_lat"].to_pylist(),
        dtype=np.float64,
    )

    mask = (
        (years == int(year))
        & (lons_max >= min_lon)
        & (lons_min <= max_lon)
        & (lats_max >= min_lat)
        & (lats_min <= max_lat)
    )
    tile_urls = [_resolve_tile_url(paths[i]) for i in np.nonzero(mask)[0]]
    if not tile_urls:
        raise RuntimeError(
            f"No AlphaEarth tiles found for year={year} over WGS84 bounds {wgs_bounds}"
        )

    accum = np.zeros((AEF_NUM_BANDS, dst_h, dst_w), dtype=np.float64)
    count = np.zeros((dst_h, dst_w), dtype=np.float64)

    def _read_tile(url: str) -> tuple[np.ndarray, np.ndarray]:
        tile_dst = np.full((AEF_NUM_BANDS, dst_h, dst_w), np.nan, dtype=np.float32)
        with rasterio.open(url) as src:
            src_bounds = transform_bounds(dst_crs, src.crs, *dst_bounds, densify_pts=21)
            win = src.window(*src_bounds).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            if win.width <= 0 or win.height <= 0:
                return np.zeros((AEF_NUM_BANDS, dst_h, dst_w), dtype=np.float32), np.zeros(
                    (dst_h, dst_w), dtype=bool
                )
            raw = src.read(window=win)
            deq = dequantize_alphaearth(raw)
            src_transform = src.window_transform(win)
            reproject(
                source=deq,
                destination=tile_dst,
                src_transform=src_transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=resamp_enum,
            )
        valid = np.all(np.isfinite(tile_dst), axis=0)
        tile_dst[:, ~valid] = 0.0
        return tile_dst, valid

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(tile_urls)))) as ex:
        for tile_dst, valid in ex.map(_read_tile, tile_urls):
            accum[:, valid] += tile_dst[:, valid]
            count[valid] += 1.0

    out = np.full((AEF_NUM_BANDS, dst_h, dst_w), nodata_fill, dtype=np.float32)
    has_data = count > 0
    out[:, has_data] = (accum[:, has_data] / count[has_data][None, :]).astype(np.float32)

    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        dtype="float32",
        count=AEF_NUM_BANDS,
        compress="deflate",
        predictor=3,
        nodata=None,
    )
    if output_path is not None:
        op = Path(output_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(op, "w", **out_profile) as dst:
            dst.write(out)

    return np.transpose(out, (1, 2, 0)), out_profile
