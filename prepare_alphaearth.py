"""Prepare AlphaEarth Foundations (AEF) 64-band embedding rasters.

Supports both the full global Source Cooperative mirror (`tge-labs/aef`,
default) and the Major-TOM HuggingFace subset. Reads the reference 30 m UTM
region grids (`covariates.tif`, `populations.csv`, `metadata.json`) for
Wade et al. and/or Antunes et al., queries the tile index, reads only the
overlapping 10 m `int8` Cloud-Optimized GeoTIFF (COG) window via `/vsicurl/`
(or local cache), masks NoData (`-128`), de-quantizes via
``sign(q) * (q / 127.5)**2``, and resamples onto the exact 30 m region grid
using block-mean averaging (`Resampling.average`) WITHOUT L2 renormalization.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import math
import resource
import shutil
import threading
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import rasterio
from rasterio.transform import rowcol
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window


REPO_ROOT = Path(__file__).resolve().parent
SOURCECOOP_METADATA_URL = (
    "https://data.source.coop/tge-labs/aef/v1/annual/aef_index.parquet"
)
SOURCECOOP_BASE_URL = "https://data.source.coop/tge-labs/aef"
MAJORTOM_METADATA_URL = (
    "https://huggingface.co/datasets/Major-TOM/Core-AlphaEarth-Embeddings/resolve/main/metadata.parquet"
)
MAJORTOM_BASE_URL = (
    "https://huggingface.co/datasets/Major-TOM/Core-AlphaEarth-Embeddings/resolve/main"
)
DEFAULT_METADATA_URL = MAJORTOM_METADATA_URL
DEFAULT_BASE_URL = MAJORTOM_BASE_URL
FEATURE_NAMES: tuple[str, ...] = tuple(f"A{i:02d}" for i in range(64))
NODATA_INT8 = -128
VSICURL_GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "VSI_CACHE": "TRUE",
    "GDAL_CACHEMAX": 128 * 1024 * 1024,
    "VSI_CACHE_SIZE": "16777216",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_TIMEOUT": "60",
}

DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "wade": {
        "geo_dirs": (
            REPO_ROOT / "data/wade2025/processed",
            Path("/scratch/izar/adelfio/DeepILG/outputs/benchmark/processed"),
        ),
        "out_dir": REPO_ROOT / "data/wade2025/processed_alphaearth",
        "regions": ("CWMA", "GSMNP", "ORR", "PCSF", "RRG"),
    },
    "antunes": {
        "geo_dirs": (REPO_ROOT / "data/antunes/processed",),
        "out_dir": REPO_ROOT / "data/antunes/processed_alphaearth",
        "regions": (
            "D_Lm",
            "L_Lm",
            "S_Lm",
            "T_Lm",
            "U_Lm",
            "D_Lv",
            "LU_Lv",
            "S_Lv",
            "T_Lv",
        ),
    },
}

_INT8_LUT_VALS = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.float32)
_DEQUANT_LUT_BASE = (
    np.sign(_INT8_LUT_VALS) * np.square(_INT8_LUT_VALS / np.float32(127.5))
).astype(np.float32)
_DEQUANT_LUT_NAN = _DEQUANT_LUT_BASE.copy()
_DEQUANT_LUT_NAN[128] = np.nan
_DEQUANT_LUT_ZERO = _DEQUANT_LUT_BASE.copy()
_DEQUANT_LUT_ZERO[128] = np.float32(0.0)


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def dequantize_alphaearth(raw: np.ndarray) -> np.ndarray:
    """De-quantize AlphaEarth ``int8`` embeddings to ``float32`` with ``-128 -> NaN``."""
    arr = np.asarray(raw)
    if arr.dtype == np.int8:
        return _DEQUANT_LUT_NAN[arr.view(np.uint8)]
    masked = arr == NODATA_INT8
    vals = arr.astype(np.float32)
    out = np.sign(vals) * np.square(vals / np.float32(127.5))
    out = out.astype(np.float32, copy=False)
    if np.any(masked):
        out = np.where(masked, np.nan, out).astype(np.float32, copy=False)
    return out


def _download_file(url: str, dst_path: Path, *, timeout: int = 180) -> Path:
    """Stream a remote HTTP(S) resource atomically to ``dst_path``."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "ilg-toolkit/alphaearth"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as f:
        shutil.copyfileobj(resp, f, length=1 << 20)
    tmp_path.replace(dst_path)
    return dst_path


def ensure_metadata_parquet(
    metadata_url: str,
    cache_path: Path,
    *,
    refresh: bool = False,
) -> Path:
    """Download and cache `metadata.parquet` locally if not already cached."""
    if cache_path.is_file() and cache_path.stat().st_size > 0 and not refresh:
        return cache_path
    return _download_file(metadata_url, cache_path, timeout=180)


def load_lightweight_metadata(parquet_path: Path):
    """Load only spatial/indexing columns (skipping heavy binary/vector payloads)."""
    schema = pq.read_schema(parquet_path)
    available = set(schema.names)
    preferred = [
        # Source Cooperative (`tge-labs/aef`) index columns
        "path",
        "year",
        "utm_zone",
        "crs",
        "wgs84_west",
        "wgs84_south",
        "wgs84_east",
        "wgs84_north",
        "utm_west",
        "utm_south",
        "utm_east",
        "utm_north",
        "fid",
        "location",
        "url",
        # Major-TOM columns
        "grid_cell",
        "subdir",
        "timestamp",
        "centre_lat",
        "centre_lon",
        "utm_crs",
        "utm_footprint",
        "geotransform",
        "grid_row_u",
        "grid_col_r",
        "parquet_url",
        "parquet_row",
    ]
    seen: set[str] = set()
    cols = []
    for c in preferred:
        if c in available and c not in seen:
            seen.add(c)
            cols.append(c)
    if not cols:
        cols = [
            c
            for c in schema.names
            if c not in ("thumbnail", "embedding", "geometry", "geom", "bbox")
        ]
    table = pq.read_table(parquet_path, columns=cols)
    return table.to_pandas(), schema.names


def _normalize_bounds(
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Return ``(min_x, min_y, max_x, max_y)`` even for south-up (e > 0) rasters."""
    return (min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3]))


def _bounds_intersect(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> bool:
    ax0, ay0, ax1, ay1 = _normalize_bounds(a)
    bx0, by0, bx1, by1 = _normalize_bounds(b)
    return not (ax1 <= bx0 or ax0 >= bx1 or ay1 <= by0 or ay0 >= by1)


def _window_for_bounds(
    bounds: tuple[float, float, float, float],
    transform,
    width: int,
    height: int,
    *,
    pad_pixels: int = 6,
) -> Window | None:
    """Compute a padded pixel Window covering ``bounds`` regardless of y-axis sign."""
    left, bottom, right, top = _normalize_bounds(bounds)
    rows, cols = rowcol(
        transform,
        [left, right, right, left],
        [top, top, bottom, bottom],
        op=float,
    )
    col0 = max(0, int(math.floor(min(cols))) - pad_pixels)
    row0 = max(0, int(math.floor(min(rows))) - pad_pixels)
    col1 = min(width, int(math.ceil(max(cols))) + pad_pixels)
    row1 = min(height, int(math.ceil(max(rows))) + pad_pixels)
    if col1 <= col0 or row1 <= row0:
        return None
    return Window(col0, row0, col1 - col0, row1 - row0)


def _select_candidate_tiles(
    meta_df,
    dst_bounds_wgs84: tuple[float, float, float, float],
    *,
    year: int | None,
    margin_deg: float = 0.35,
):
    df = meta_df
    if year is not None and "year" in df.columns:
        valid_yr = df["year"].notna()
        df = df[valid_yr & (df["year"].astype(int) == int(year))]
    min_lon, min_lat, max_lon, max_lat = dst_bounds_wgs84
    bbox_cols = {"wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"}
    if bbox_cols.issubset(df.columns):
        tol = 0.01
        mask = (
            (df["wgs84_east"] >= min_lon - tol)
            & (df["wgs84_west"] <= max_lon + tol)
            & (df["wgs84_north"] >= min_lat - tol)
            & (df["wgs84_south"] <= max_lat + tol)
        )
        df = df[mask]
    elif "centre_lat" in df.columns and "centre_lon" in df.columns:
        mask = (
            (df["centre_lon"] >= min_lon - margin_deg)
            & (df["centre_lon"] <= max_lon + margin_deg)
            & (df["centre_lat"] >= min_lat - margin_deg)
            & (df["centre_lat"] <= max_lat + margin_deg)
        )
        df = df[mask]
    return df


def _tile_relative_path(row: Any) -> tuple[str, str]:
    grid_cell = str(row["grid_cell"])
    subdir = str(row["subdir"]).strip("/") if "subdir" in row and row["subdir"] is not None else ""
    rel = f"{subdir}/{grid_cell}.tif" if subdir else f"{grid_cell}.tif"
    return grid_cell, rel


def resolve_tile_url(row: Any, *, source: str, base_url: str) -> tuple[str, str]:
    """Resolve ``(full_http_url, relative_cache_path)`` for one index row."""
    base = base_url.rstrip("/")
    if source == "sourcecoop":
        raw_val = None
        for col in ("path", "url", "location"):
            if col in row:
                v = row[col]
                if v is not None and v == v and str(v).strip():
                    raw_val = str(v).strip()
                    break
        if raw_val is None:
            raise KeyError(
                "Source Cooperative index row lacks path/url/location column."
            )
        if raw_val.startswith("http://") or raw_val.startswith("https://"):
            if "/tge-labs/aef/" in raw_val:
                rel_path = raw_val.split("/tge-labs/aef/", 1)[1].lstrip("/")
            else:
                rel_path = Path(raw_val).name
            return raw_val, rel_path
        if raw_val.startswith("s3://"):
            after_scheme = raw_val[len("s3://") :]
            after_bucket = (
                after_scheme.split("/", 1)[1] if "/" in after_scheme else after_scheme
            )
            if after_bucket.startswith("tge-labs/aef/"):
                rel_path = after_bucket[len("tge-labs/aef/") :].lstrip("/")
            else:
                rel_path = after_bucket.lstrip("/")
            return f"{base}/{rel_path}", rel_path
        rel_path = raw_val.lstrip("/")
        if rel_path.startswith("tge-labs/aef/"):
            rel_path = rel_path[len("tge-labs/aef/") :].lstrip("/")
        return f"{base}/{rel_path}", rel_path

    if source == "majortom":
        _, rel_path = _tile_relative_path(row)
        return f"{base}/{rel_path.lstrip('/')}", rel_path

    raise ValueError(f"Unsupported AlphaEarth source: {source!r}")


def _download_tile(base_url: str, rel_path: str, cache_tiles_dir: Path) -> Path:
    local_path = cache_tiles_dir / rel_path
    if local_path.is_file() and local_path.stat().st_size > 0:
        return local_path
    url = f"{base_url.rstrip('/')}/{rel_path.lstrip('/')}"
    return _download_file(url, local_path, timeout=180)


def _download_tile_url(full_url: str, rel_path: str, cache_tiles_dir: Path) -> Path:
    local_path = cache_tiles_dir / rel_path
    if local_path.is_file() and local_path.stat().st_size > 0:
        return local_path
    return _download_file(full_url, local_path, timeout=180)


def _process_band_into_grid(
    band_raw: np.ndarray,
    *,
    band_idx: int,
    valid_mask: np.ndarray,
    all_valid: bool,
    win_transform,
    src_crs,
    dst_transform,
    dst_crs,
    reproj_buf: np.ndarray,
    positive: np.ndarray,
    sum_arr: np.ndarray,
) -> None:
    if band_raw.dtype == np.int8:
        val_2d = _DEQUANT_LUT_ZERO[band_raw.view(np.uint8)]
    else:
        val_2d = dequantize_alphaearth(band_raw)
        val_2d = np.where(np.isnan(val_2d), np.float32(0.0), val_2d).astype(
            np.float32, copy=False
        )
    if not all_valid:
        val_2d[~valid_mask] = np.float32(0.0)
    reproj_buf.fill(0.0)
    reproject(
        source=val_2d,
        destination=reproj_buf,
        src_transform=win_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=0.0,
        resampling=Resampling.average,
    )
    sum_arr[band_idx, positive] += reproj_buf[positive]


def _make_gdal_env(tile_path_or_url: str | Path):
    if str(tile_path_or_url).startswith("/vsicurl/"):
        return rasterio.Env(**VSICURL_GDAL_ENV)
    return nullcontext()


def accumulate_tile_to_grid(
    tile_path_or_url: str | Path,
    *,
    dst_crs,
    dst_transform,
    dst_shape: tuple[int, int],
    sum_arr: np.ndarray,
    cnt_arr: np.ndarray,
    pad_pixels: int = 6,
    band_chunk: int = 2,
    workers: int = 6,
    verbose: bool = False,
) -> bool:
    """Stream-read window in parallel band chunks and reproject with block-mean averaging."""
    dst_h, dst_w = dst_shape
    dst_bounds = rasterio.transform.array_bounds(dst_h, dst_w, dst_transform)
    t_start = time.monotonic()

    with _make_gdal_env(tile_path_or_url), rasterio.open(tile_path_or_url) as src:
        if src.count != 64:
            raise ValueError(
                f"Expected 64 AlphaEarth bands in {tile_path_or_url}, got {src.count}"
            )
        src_crs = src.crs
        dst_bounds_in_src = _normalize_bounds(
            transform_bounds(dst_crs, src_crs, *dst_bounds, densify_pts=21)
        )
        if not _bounds_intersect(dst_bounds_in_src, tuple(src.bounds)):
            return False

        win = _window_for_bounds(
            dst_bounds_in_src,
            src.transform,
            src.width,
            src.height,
            pad_pixels=pad_pixels,
        )
        if win is None:
            return False
        win_transform = src.window_transform(win)

        # Read band 1 first to check validity and compute destination weights once
        raw_b0 = src.read(1, window=win)
        valid_0 = raw_b0 != NODATA_INT8
        if not np.any(valid_0):
            return False
        all_valid = bool(np.all(valid_0))

        w_src = valid_0.astype(np.float32)
        reproj_w = np.zeros((dst_h, dst_w), dtype=np.float32)
        reproject(
            source=w_src,
            destination=reproj_w,
            src_transform=win_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=0.0,
            resampling=Resampling.average,
        )
        positive = reproj_w > 0.0
        if not np.any(positive):
            return False
        cnt_arr[positive] += reproj_w[positive]
        del w_src, reproj_w

        main_buf = np.zeros((dst_h, dst_w), dtype=np.float32)
        _process_band_into_grid(
            raw_b0,
            band_idx=0,
            valid_mask=valid_0,
            all_valid=all_valid,
            win_transform=win_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            reproj_buf=main_buf,
            positive=positive,
            sum_arr=sum_arr,
        )
        del raw_b0, main_buf

    step = max(1, int(band_chunk))
    n_workers = min(max(1, int(workers)), 63)
    band_slices = [
        [int(x) for x in arr]
        for arr in np.array_split(np.arange(1, 64), n_workers)
        if len(arr) > 0
    ]
    progress_lock = threading.Lock()
    done_bands = 1

    def _run_band_slice(band_indices: list[int]) -> None:
        nonlocal done_bands
        reproj_2d = np.zeros((dst_h, dst_w), dtype=np.float32)
        with _make_gdal_env(tile_path_or_url), rasterio.open(tile_path_or_url) as wsrc:
            for s0 in range(0, len(band_indices), step):
                sub = band_indices[s0 : s0 + step]
                chunk_raw = wsrc.read(indexes=[b + 1 for b in sub], window=win)
                for offset, b in enumerate(sub):
                    _process_band_into_grid(
                        chunk_raw[offset],
                        band_idx=b,
                        valid_mask=valid_0,
                        all_valid=all_valid,
                        win_transform=win_transform,
                        src_crs=src_crs,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        reproj_buf=reproj_2d,
                        positive=positive,
                        sum_arr=sum_arr,
                    )
                    if verbose:
                        with progress_lock:
                            done_bands += 1
                            if done_bands % 16 == 0 or done_bands == 64:
                                print(
                                    f"      band {done_bands}/64 ({time.monotonic() - t_start:.1f}s, "
                                    f"peak_rss={_peak_rss_mb():.0f} MiB)",
                                    flush=True,
                                )
                del chunk_raw

    if n_workers == 1:
        _run_band_slice(band_slices[0])
    else:
        with ThreadPoolExecutor(max_workers=len(band_slices)) as pool:
            futures = [pool.submit(_run_band_slice, sl) for sl in band_slices]
            for fut in futures:
                fut.result()

    return True


def build_region_alphaearth(
    region_name: str,
    geo_region_dir: Path,
    out_region_dir: Path,
    meta_df,
    *,
    year: int,
    source: str = "sourcecoop",
    base_url: str = SOURCECOOP_BASE_URL,
    cache_tiles_dir: Path,
    use_vsicurl: bool = True,
    overwrite: bool = False,
    band_chunk: int = 2,
    workers: int = 6,
) -> dict[str, Any]:
    """Build ``features.npy`` (H, W, 64), ``populations.csv``, and ``metadata.json``."""
    out_npy = out_region_dir / "features.npy"
    out_meta = out_region_dir / "metadata.json"
    out_pops = out_region_dir / "populations.csv"
    if (
        not overwrite
        and out_npy.is_file()
        and out_meta.is_file()
        and out_pops.is_file()
    ):
        existing = json.loads(out_meta.read_text(encoding="utf-8"))
        return {
            "region": region_name,
            "status": "skipped",
            "coverage_pct": existing.get("alphaearth_coverage_pct", 100.0),
            "n_tiles_used": existing.get("alphaearth_n_tiles", 0),
        }

    cov_path = geo_region_dir / "covariates.tif"
    pops_path = geo_region_dir / "populations.csv"
    meta_path = geo_region_dir / "metadata.json"
    if not cov_path.is_file():
        raise FileNotFoundError(f"Reference covariates.tif not found: {cov_path}")

    with rasterio.open(cov_path) as ref:
        dst_crs = ref.crs
        dst_transform = ref.transform
        dst_h, dst_w = ref.height, ref.width
        dst_bounds = ref.bounds
    dst_bounds_wgs84 = transform_bounds(dst_crs, "EPSG:4326", *dst_bounds, densify_pts=21)

    candidates = _select_candidate_tiles(meta_df, dst_bounds_wgs84, year=year)
    if candidates.empty:
        raise RuntimeError(
            f"No AlphaEarth tiles found (source={source}) for region {region_name} "
            f"(year={year}, bounds_wgs84={dst_bounds_wgs84})"
        )

    out_region_dir.mkdir(parents=True, exist_ok=True)
    tmp_sum = out_region_dir / ".sum_tmp.dat"
    tmp_npy = out_region_dir / ".features.tmp.npy"
    sum_mm = None
    out_mm = None
    try:
        sum_mm = np.memmap(tmp_sum, dtype=np.float32, mode="w+", shape=(64, dst_h, dst_w))
        cnt_arr = np.zeros((dst_h, dst_w), dtype=np.float32)
        n_used = 0
        n_cand = len(candidates)
        for i, (_, row) in enumerate(candidates.iterrows(), start=1):
            full_url, rel_path = resolve_tile_url(row, source=source, base_url=base_url)
            print(
                f"    [{region_name}] tile {i}/{n_cand}: {rel_path} "
                f"(peak_rss={_peak_rss_mb():.0f} MiB)",
                flush=True,
            )
            if use_vsicurl:
                src_ref: str | Path = f"/vsicurl/{full_url}"
            else:
                src_ref = _download_tile_url(full_url, rel_path, cache_tiles_dir)
            used = accumulate_tile_to_grid(
                src_ref,
                dst_crs=dst_crs,
                dst_transform=dst_transform,
                dst_shape=(dst_h, dst_w),
                sum_arr=sum_mm,
                cnt_arr=cnt_arr,
                band_chunk=band_chunk,
                workers=workers,
                verbose=True,
            )
            if used:
                n_used += 1
            sum_mm.flush()

        covered = cnt_arr > 0
        coverage_pct = float(np.mean(covered) * 100.0)
        if coverage_pct < 99.9:
            warnings.warn(
                f"[{region_name}] AlphaEarth coverage is only {coverage_pct:.2f}% "
                f"({int(np.sum(covered))}/{dst_h * dst_w} pixels); missing pixels filled with 0.0.",
                stacklevel=2,
            )

        out_mm = np.lib.format.open_memmap(
            tmp_npy, mode="w+", dtype=np.float32, shape=(dst_h, dst_w, 64)
        )
        strip_rows = 256
        for r0 in range(0, dst_h, strip_rows):
            r1 = min(dst_h, r0 + strip_rows)
            cnt_strip = cnt_arr[r0:r1, :]
            cov_strip = cnt_strip > 0.0
            strip = np.array(sum_mm[:, r0:r1, :], dtype=np.float32)
            if np.any(cov_strip):
                strip[:, cov_strip] /= cnt_strip[cov_strip]
            if not np.all(cov_strip):
                strip[:, ~cov_strip] = np.float32(0.0)
            out_mm[r0:r1, :, :] = np.transpose(strip, (1, 2, 0))
        out_mm.flush()
        del out_mm
        out_mm = None
        del sum_mm
        sum_mm = None
        tmp_sum.unlink(missing_ok=True)
        tmp_npy.replace(out_npy)
    finally:
        if out_mm is not None:
            del out_mm
        if sum_mm is not None:
            del sum_mm
        tmp_sum.unlink(missing_ok=True)
        tmp_npy.unlink(missing_ok=True)

    shutil.copy2(pops_path, out_pops)

    base_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    base_meta.update({
        "region": region_name,
        "feature_names": list(FEATURE_NAMES),
        "shape": [dst_h, dst_w, 64],
        "crs": str(dst_crs),
        "resolution_m": float(abs(dst_transform.a)),
        "feature_source": "alphaearth",
        "alphaearth_source": source,
        "alphaearth_year": int(year),
        "alphaearth_coverage_pct": round(coverage_pct, 4),
        "alphaearth_n_tiles": int(n_used),
        "alphaearth_renormalized": False,
    })
    out_meta.write_text(json.dumps(base_meta, indent=2) + "\n", encoding="utf-8")

    return {
        "region": region_name,
        "status": "built",
        "coverage_pct": coverage_pct,
        "n_candidates": int(n_cand),
        "n_tiles_used": int(n_used),
        "shape": [dst_h, dst_w, 64],
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }


def _resolve_datasets(dataset_arg: str) -> list[tuple[str, Path, Path, tuple[str, ...]]]:
    items: list[tuple[str, Path, Path, tuple[str, ...]]] = []
    targets = ["wade", "antunes"] if dataset_arg == "all" else [dataset_arg]
    for name in targets:
        cfg = DATASET_CONFIGS[name]
        geo_dir = next((p for p in cfg["geo_dirs"] if p.is_dir()), None)
        if geo_dir is None:
            raise FileNotFoundError(
                f"Processed geo directory for dataset {name!r} not found in: {cfg['geo_dirs']}"
            )
        out_dir = cfg["out_dir"]
        regions = cfg["regions"] or tuple(
            sorted(p.name for p in geo_dir.iterdir() if p.is_dir())
        )
        items.append((name, geo_dir, out_dir, regions))
    return items


def check_coverage(
    meta_df,
    schema_names: list[str],
    datasets,
    *,
    year: int,
    source: str = "sourcecoop",
    base_url: str = SOURCECOOP_BASE_URL,
) -> None:
    print(f"Source: {source} | Metadata columns: {schema_names}")
    if "year" in meta_df.columns:
        years = sorted(meta_df["year"].dropna().astype(int).unique().tolist())
        print(f"Years in index ({len(meta_df)} total rows): {years}")
        n_year = int((meta_df["year"].notna() & (meta_df["year"].astype(int) == int(year))).sum())
        print(f"Rows for year={year}: {n_year}")
    else:
        print(f"No 'year' column in metadata ({len(meta_df)} total rows)")

    sample_printed = False
    for ds_name, geo_dir, _, regions in datasets:
        print(f"\n=== Coverage check: {ds_name} (source={source}, year={year}) ===")
        for reg in regions:
            cov_path = geo_dir / reg / "covariates.tif"
            if not cov_path.is_file():
                print(f"  {reg:8s}: missing {cov_path}")
                continue
            with rasterio.open(cov_path) as ref:
                wgs_bounds = transform_bounds(ref.crs, "EPSG:4326", *ref.bounds, densify_pts=21)
                shape_30m = (ref.height, ref.width)
            cands = _select_candidate_tiles(meta_df, wgs_bounds, year=year)
            years_avail = (
                sorted(cands["year"].dropna().astype(int).unique().tolist())
                if "year" in cands.columns and not cands.empty
                else []
            )
            crs_col = "crs" if "crs" in cands.columns else ("utm_crs" if "utm_crs" in cands.columns else None)
            crs_list = (
                sorted(cands[crs_col].dropna().astype(str).unique().tolist())
                if crs_col and not cands.empty
                else []
            )
            utm_zones = (
                sorted(cands["utm_zone"].dropna().astype(str).unique().tolist())
                if "utm_zone" in cands.columns and not cands.empty
                else []
            )
            if not sample_printed and not cands.empty:
                sample_url, _ = resolve_tile_url(cands.iloc[0], source=source, base_url=base_url)
                print(f"  Sample tile URL: {sample_url}")
                sample_printed = True

            zone_str = f" | utm_zone={utm_zones}" if utm_zones else ""
            print(
                f"  {reg:8s} | grid30m={shape_30m} | wgs84={[round(x, 3) for x in wgs_bounds]} "
                f"| cand_tiles={len(cands)} | crs={crs_list}{zone_str} | years={years_avail}"
            )


def _resolve_source_defaults(
    source: str,
    metadata_url: str | None,
    base_url: str | None,
    cache_dir: Path,
    vsicurl: bool,
    cache_tiles: bool,
) -> tuple[str, str, Path, bool]:
    if source == "sourcecoop":
        resolved_meta = metadata_url or SOURCECOOP_METADATA_URL
        resolved_base = base_url or SOURCECOOP_BASE_URL
        cache_parquet = cache_dir / "aef_index.parquet"
        use_vsicurl = not cache_tiles
    elif source == "majortom":
        resolved_meta = metadata_url or MAJORTOM_METADATA_URL
        resolved_base = base_url or MAJORTOM_BASE_URL
        cache_parquet = cache_dir / "metadata.parquet"
        use_vsicurl = vsicurl and not cache_tiles
    else:
        raise ValueError(f"Unsupported source: {source!r}")
    return resolved_meta, resolved_base, cache_parquet, use_vsicurl


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download & align AlphaEarth Foundations embeddings (Source Cooperative or Major-TOM)."
    )
    parser.add_argument(
        "--source",
        default="sourcecoop",
        choices=("sourcecoop", "majortom"),
        help="AlphaEarth mirror to query (default: sourcecoop for full global coverage).",
    )
    parser.add_argument(
        "--dataset",
        default="all",
        choices=("wade", "antunes", "all"),
        help="Target benchmark dataset.",
    )
    parser.add_argument("--regions", nargs="+", default=None)
    parser.add_argument("--year", type=int, default=2021)
    parser.add_argument("--metadata-url", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "data/alphaearth_cache",
    )
    parser.add_argument("--refresh-metadata", action="store_true")
    parser.add_argument("--check-coverage", action="store_true")
    parser.add_argument(
        "--vsicurl",
        action="store_true",
        help="Stream Major-TOM tiles via /vsicurl/ instead of caching locally.",
    )
    parser.add_argument(
        "--cache-tiles",
        action="store_true",
        help="Download full tiles locally instead of windowed /vsicurl/ streaming.",
    )
    parser.add_argument(
        "--band-chunk",
        type=int,
        default=2,
        help="Number of bands read per GDAL window request (default: 2).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Number of concurrent HTTP/worker threads per tile (default: 6).",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    metadata_url, base_url, cache_parquet, use_vsicurl = _resolve_source_defaults(
        args.source,
        args.metadata_url,
        args.base_url,
        args.cache_dir,
        args.vsicurl,
        args.cache_tiles,
    )
    parquet_path = ensure_metadata_parquet(
        metadata_url,
        cache_parquet,
        refresh=args.refresh_metadata,
    )
    meta_df, schema_names = load_lightweight_metadata(parquet_path)
    datasets = _resolve_datasets(args.dataset)
    if args.regions:
        req = set(args.regions)
        datasets = [
            (ds, gdir, odir, tuple(r for r in regs if r in req))
            for ds, gdir, odir, regs in datasets
            if any(r in req for r in regs)
        ]

    if args.check_coverage:
        check_coverage(
            meta_df,
            schema_names,
            datasets,
            year=args.year,
            source=args.source,
            base_url=base_url,
        )
        return

    tiles_cache = args.cache_dir / "tiles"
    for ds_name, geo_dir, out_dir, regions in datasets:
        print(
            f"\n=== Preparing AlphaEarth ({ds_name}, source={args.source}, "
            f"year={args.year}, vsicurl={use_vsicurl}, workers={args.workers}, "
            f"band_chunk={args.band_chunk}) -> {out_dir} ==="
        )
        for reg in regions:
            info = build_region_alphaearth(
                reg,
                geo_dir / reg,
                out_dir / reg,
                meta_df,
                year=args.year,
                source=args.source,
                base_url=base_url,
                cache_tiles_dir=tiles_cache,
                use_vsicurl=use_vsicurl,
                overwrite=args.overwrite,
                band_chunk=args.band_chunk,
                workers=args.workers,
            )
            print(f"  {reg:8s}: {info}", flush=True)


if __name__ == "__main__":
    main()
