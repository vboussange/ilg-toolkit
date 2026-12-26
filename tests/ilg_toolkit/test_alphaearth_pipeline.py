"""Unit tests for the AlphaEarth Major-TOM ingestion and `--features alphaearth` loading."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds

import loop_wade
import prepare_alphaearth as pa


def test_dequantize_alphaearth_exact_values_and_nodata():
    raw = np.array([-128, -127, -64, 0, 64, 127], dtype=np.int8)
    out = pa.dequantize_alphaearth(raw)
    assert out.dtype == np.float32
    assert np.isnan(out[0])
    assert out[3] == pytest.approx(0.0, abs=1e-7)
    assert out[1] == pytest.approx(-((127.0 / 127.5) ** 2), rel=1e-6)
    assert out[5] == pytest.approx((127.0 / 127.5) ** 2, rel=1e-6)
    assert out[2] == pytest.approx(-((64.0 / 127.5) ** 2), rel=1e-6)
    assert out[4] == pytest.approx((64.0 / 127.5) ** 2, rel=1e-6)


def test_block_average_10m_to_30m_no_renormalization(tmp_path: Path):
    # Create a 6x6 grid at 10 m resolution -> 2x2 grid at 30 m resolution
    crs = "EPSG:32634"
    src_transform = from_origin(500000.0, 5000000.0, 10.0, 10.0)
    dst_transform = from_origin(500000.0, 5000000.0, 30.0, 30.0)

    tile = np.zeros((64, 6, 6), dtype=np.int8)
    # Top-left 3x3 block in channel 0: mix of +127, -64, and one nodata (-128)
    tile[0, :3, :3] = np.array(
        [
            [127, 127, -64],
            [127, -128, 0],
            [64, 64, 0],
        ],
        dtype=np.int8,
    )
    # Put non-zero data in channel 1 across top-left 3x3 so norm != 1
    tile[1, :3, :3] = 50
    # Top-left 3x3 block has one NoData (-128 across all 64 bands) at (1, 1)
    tile[:, 1, 1] = -128
    tile_path = tmp_path / "tile.tif"
    with rasterio.open(
        tile_path,
        "w",
        driver="GTiff",
        height=6,
        width=6,
        count=64,
        dtype="int8",
        crs=crs,
        transform=src_transform,
    ) as dst:
        dst.write(tile)

    sum_arr = np.zeros((64, 2, 2), dtype=np.float32)
    cnt_arr = np.zeros((2, 2), dtype=np.float32)
    used = pa.accumulate_tile_to_grid(
        tile_path,
        dst_crs=crs,
        dst_transform=dst_transform,
        dst_shape=(2, 2),
        sum_arr=sum_arr,
        cnt_arr=cnt_arr,
    )
    assert used is True
    assert cnt_arr[0, 0] == pytest.approx(8.0 / 9.0, rel=1e-5)
    assert cnt_arr[0, 1] == pytest.approx(1.0, rel=1e-5)
    out = sum_arr / cnt_arr

    raw_block_0 = np.array([127, 127, -64, 127, 0, 64, 64, 0], dtype=np.int8)
    expected_ch0 = float(np.mean(pa.dequantize_alphaearth(raw_block_0)))
    expected_ch1 = float((50.0 / 127.5) ** 2)
    assert out[0, 0, 0] == pytest.approx(expected_ch0, rel=1e-5)
    assert out[1, 0, 0] == pytest.approx(expected_ch1, rel=1e-5)
    # Crucial: NOT L2-renormalized (norm is strictly < 1.0)
    vec_norm = float(np.linalg.norm(out[:, 0, 0]))
    assert vec_norm < 0.9


def test_loop_wade_loads_synthetic_alphaearth_region(tmp_path: Path):
    ae_dir = tmp_path / "processed_alphaearth"
    reg_dir = ae_dir / "REG"
    reg_dir.mkdir(parents=True)
    H, W = 32, 32
    rng = np.random.default_rng(0)
    np.save(reg_dir / "features.npy", rng.normal(size=(H, W, 64)).astype(np.float32))
    (reg_dir / "metadata.json").write_text(
        json.dumps({"region": "REG", "feature_names": list(pa.FEATURE_NAMES)}),
        encoding="utf-8",
    )
    pops = ["p0", "p1", "p2", "p3"]
    with (reg_dir / "populations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["population_id", "pixel_row", "pixel_column"])
        for i, p in enumerate(pops):
            w.writerow([p, i * 4, i * 4])

    fst_csv = tmp_path / "REG_FST.csv"
    with fst_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + pops)
        for i, a in enumerate(pops):
            w.writerow([a] + ["NA" if i == j else f"{0.05 * abs(i - j):.3f}" for j in range(len(pops))])

    spec = loop_wade.DatasetSpec(
        name="custom",
        processed_dirs=(tmp_path / "geo",),
        fst_dirs=(tmp_path,),
        alphaearth_dirs=(ae_dir,),
    )
    resolved = spec.resolve_processed_dir("alphaearth")
    assert resolved == ae_dir
    region, obs, meta = loop_wade.load_region("REG", resolved, fst_csv)
    assert region.feature_array.shape == (H, W, 64)
    assert region.feature_names == pa.FEATURE_NAMES
    assert len(obs.observed_pairs) == 6
    assert meta["feature_names"][0] == "A00"


def test_windowed_read_matches_full_block_average(tmp_path: Path):
    # 18x18 at 10 m resolution covers 6x6 30 m pixels; query only an interior 2x2 30 m grid.
    crs = "EPSG:32634"
    src_transform = from_origin(500000.0, 5000000.0, 10.0, 10.0)
    rng = np.random.default_rng(7)
    tile = rng.integers(-120, 127, size=(64, 18, 18), dtype=np.int8)
    # Place NoData inside one interior 3x3 block
    tile[:, 7, 7] = -128

    tile_path = tmp_path / "large_tile.tif"
    with rasterio.open(
        tile_path,
        "w",
        driver="GTiff",
        height=18,
        width=18,
        count=64,
        dtype="int8",
        crs=crs,
        transform=src_transform,
    ) as dst:
        dst.write(tile)

    # Interior 2x2 30 m window starting at +60 m east, -60 m south -> 10 m rows/cols [6:12, 6:12]
    dst_transform = from_origin(500060.0, 4999940.0, 30.0, 30.0)
    sum_arr = np.zeros((64, 2, 2), dtype=np.float32)
    cnt_arr = np.zeros((2, 2), dtype=np.float32)
    used = pa.accumulate_tile_to_grid(
        tile_path,
        dst_crs=crs,
        dst_transform=dst_transform,
        dst_shape=(2, 2),
        sum_arr=sum_arr,
        cnt_arr=cnt_arr,
        pad_pixels=6,
    )
    assert used is True
    assert cnt_arr[0, 0] == pytest.approx(8.0 / 9.0, rel=1e-5)
    assert cnt_arr[1, 1] == pytest.approx(1.0, rel=1e-5)

    out = sum_arr / cnt_arr
    sub_block = pa.dequantize_alphaearth(tile[:, 6:9, 6:9])
    expected_tl = np.nanmean(sub_block, axis=(1, 2))
    np.testing.assert_allclose(out[:, 0, 0], expected_tl, rtol=1e-5, atol=1e-6)

    sub_block_br = pa.dequantize_alphaearth(tile[:, 9:12, 9:12])
    expected_br = np.mean(sub_block_br, axis=(1, 2))
    np.testing.assert_allclose(out[:, 1, 1], expected_br, rtol=1e-5, atol=1e-6)

    # Non-overlapping grid must return False and leave accumulators untouched
    off_transform = from_origin(501000.0, 5000000.0, 30.0, 30.0)
    sum_off = np.zeros((64, 2, 2), dtype=np.float32)
    cnt_off = np.zeros((2, 2), dtype=np.float32)
    assert (
        pa.accumulate_tile_to_grid(
            tile_path,
            dst_crs=crs,
            dst_transform=off_transform,
            dst_shape=(2, 2),
            sum_arr=sum_off,
            cnt_arr=cnt_off,
        )
        is False
    )
    assert np.all(cnt_off == 0)


def test_sourcecoop_url_normalization_and_bbox_selection():
    base = pa.SOURCECOOP_BASE_URL
    assert pa.resolve_tile_url(
        {"path": "s3://us-west-2.opendata.source.coop/tge-labs/aef/v1/annual/2021/34N/a.tiff"},
        source="sourcecoop",
        base_url=base,
    ) == (
        f"{base}/v1/annual/2021/34N/a.tiff",
        "v1/annual/2021/34N/a.tiff",
    )
    assert pa.resolve_tile_url(
        {"path": "v1/annual/2021/17N/b.tiff"},
        source="sourcecoop",
        base_url=base,
    ) == (
        f"{base}/v1/annual/2021/17N/b.tiff",
        "v1/annual/2021/17N/b.tiff",
    )
    assert pa.resolve_tile_url(
        {"url": f"{base}/v1/annual/2021/17N/c.tiff"},
        source="sourcecoop",
        base_url=base,
    ) == (
        f"{base}/v1/annual/2021/17N/c.tiff",
        "v1/annual/2021/17N/c.tiff",
    )

    df = pd.DataFrame([
        {
            "year": 2021,
            "path": "v1/annual/2021/17N/hit.tiff",
            "wgs84_west": -85.0,
            "wgs84_south": 35.0,
            "wgs84_east": -84.0,
            "wgs84_north": 36.0,
        },
        {
            "year": 2020,
            "path": "v1/annual/2020/17N/wrong_year.tiff",
            "wgs84_west": -85.0,
            "wgs84_south": 35.0,
            "wgs84_east": -84.0,
            "wgs84_north": 36.0,
        },
        {
            "year": 2021,
            "path": "v1/annual/2021/17N/miss.tiff",
            "wgs84_west": -70.0,
            "wgs84_south": 35.0,
            "wgs84_east": -69.0,
            "wgs84_north": 36.0,
        },
    ])
    cands = pa._select_candidate_tiles(df, (-84.6, 35.2, -84.2, 35.8), year=2021)
    assert list(cands["path"]) == ["v1/annual/2021/17N/hit.tiff"]


def test_south_up_cog_windowed_reproject_to_north_up(tmp_path: Path):
    # Source Cooperative COGs use positive y pixel size (e = +10.0, south-up).
    crs = "EPSG:32616"
    src_transform = Affine(10.0, 0.0, 700000.0, 0.0, 10.0, 3960000.0)
    tile = np.zeros((64, 12, 12), dtype=np.int8)
    # Row index 0..2 is y in [3960000, 3960030] (south); row index 9..11 is y in [3960090, 3960120] (north)
    tile[0, 3:6, 3:6] = 64   # south interior 30m cell
    tile[0, 6:9, 3:6] = 127  # north interior 30m cell

    tile_path = tmp_path / "south_up.tiff"
    with rasterio.open(
        tile_path,
        "w",
        driver="GTiff",
        height=12,
        width=12,
        count=64,
        dtype="int8",
        crs=crs,
        transform=src_transform,
    ) as dst:
        dst.write(tile)

    # Destination 2x1 north-up 30m grid covering x=[700030, 700060], y=[3960030, 3960090]
    dst_transform = from_origin(700030.0, 3960090.0, 30.0, 30.0)
    sum_arr = np.zeros((64, 2, 1), dtype=np.float32)
    cnt_arr = np.zeros((2, 1), dtype=np.float32)
    used = pa.accumulate_tile_to_grid(
        tile_path,
        dst_crs=crs,
        dst_transform=dst_transform,
        dst_shape=(2, 1),
        sum_arr=sum_arr,
        cnt_arr=cnt_arr,
    )
    assert used is True
    out = sum_arr / cnt_arr
    assert out[0, 0, 0] == pytest.approx((127.0 / 127.5) ** 2, rel=1e-5)  # top/north row
    assert out[0, 1, 0] == pytest.approx((64.0 / 127.5) ** 2, rel=1e-5)   # bottom/south row


def test_build_region_alphaearth_memmap_and_reload(tmp_path: Path):
    crs = "EPSG:32616"
    # Reference 30m 4x4 grid (x=[700000, 700120], y=[3960000, 3960120])
    dst_transform = from_origin(700000.0, 3960120.0, 30.0, 30.0)
    geo_dir = tmp_path / "geo"
    reg_geo = geo_dir / "SYNTH"
    reg_geo.mkdir(parents=True)

    with rasterio.open(
        reg_geo / "covariates.tif",
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="float32",
        crs=crs,
        transform=dst_transform,
    ) as dst:
        dst.write(np.zeros((1, 4, 4), dtype=np.float32))

    pops = ["p0", "p1", "p2", "p3"]
    with (reg_geo / "populations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["population_id", "pixel_row", "pixel_column"])
        for i, p in enumerate(pops):
            w.writerow([p, i, i])
    (reg_geo / "metadata.json").write_text(json.dumps({"region": "SYNTH"}), encoding="utf-8")

    fst_csv = tmp_path / "SYNTH_FST.csv"
    with fst_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + pops)
        for i, a in enumerate(pops):
            w.writerow([a] + ["NA" if i == j else f"{0.05 * abs(i - j):.3f}" for j in range(len(pops))])

    # South-up 10m COG covering full region (12x12 at 10m)
    tile_rel = "v1/annual/2021/16N/synth_tile.tiff"
    tiles_cache = tmp_path / "tiles"
    tile_path = tiles_cache / tile_rel
    tile_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    tile_data = rng.integers(-127, 127, size=(64, 12, 12), dtype=np.int8)
    with rasterio.open(
        tile_path,
        "w",
        driver="GTiff",
        height=12,
        width=12,
        count=64,
        dtype="int8",
        crs=crs,
        transform=Affine(10.0, 0.0, 700000.0, 0.0, 10.0, 3960000.0),
    ) as dst:
        dst.write(tile_data)

    wb = transform_bounds(crs, "EPSG:4326", 700000.0, 3960000.0, 700120.0, 3960120.0)
    meta_df = pd.DataFrame([{
        "year": 2021,
        "path": tile_rel,
        "wgs84_west": wb[0] - 0.01,
        "wgs84_south": wb[1] - 0.01,
        "wgs84_east": wb[2] + 0.01,
        "wgs84_north": wb[3] + 0.01,
    }])

    out_root = tmp_path / "processed_alphaearth"
    info = pa.build_region_alphaearth(
        "SYNTH",
        reg_geo,
        out_root / "SYNTH",
        meta_df,
        year=2021,
        source="sourcecoop",
        base_url=pa.SOURCECOOP_BASE_URL,
        cache_tiles_dir=tiles_cache,
        use_vsicurl=False,
        overwrite=True,
        band_chunk=8,
    )
    assert info["status"] == "built"
    assert info["coverage_pct"] == pytest.approx(100.0, rel=1e-4)
    assert info["shape"] == [4, 4, 64]
    assert not (out_root / "SYNTH/.sum_tmp.dat").exists()
    assert not (out_root / "SYNTH/.features.tmp.npy").exists()

    region, obs, meta = loop_wade.load_region("SYNTH", out_root, fst_csv)
    assert region.feature_array.shape == (4, 4, 64)
    assert np.all(np.isfinite(region.feature_array))
    assert meta["alphaearth_source"] == "sourcecoop"
    assert len(obs.observed_pairs) == 6
    with rasterio.Env(**pa.VSICURL_GDAL_ENV):
        pass


def test_parallel_workers_match_single_worker(tmp_path: Path):
    crs = "EPSG:32616"
    src_transform = Affine(10.0, 0.0, 700000.0, 0.0, 10.0, 3960000.0)
    rng = np.random.default_rng(99)
    tile = rng.integers(-127, 127, size=(64, 18, 18), dtype=np.int8)
    tile[:, 8, 8] = -128
    tile_path = tmp_path / "parallel_south_up.tiff"
    with rasterio.open(
        tile_path,
        "w",
        driver="GTiff",
        height=18,
        width=18,
        count=64,
        dtype="int8",
        crs=crs,
        transform=src_transform,
    ) as dst:
        dst.write(tile)

    dst_transform = from_origin(700030.0, 3960150.0, 30.0, 30.0)
    sum_1 = np.zeros((64, 4, 4), dtype=np.float32)
    cnt_1 = np.zeros((4, 4), dtype=np.float32)
    used_1 = pa.accumulate_tile_to_grid(
        tile_path,
        dst_crs=crs,
        dst_transform=dst_transform,
        dst_shape=(4, 4),
        sum_arr=sum_1,
        cnt_arr=cnt_1,
        band_chunk=2,
        workers=1,
    )
    sum_4 = np.zeros((64, 4, 4), dtype=np.float32)
    cnt_4 = np.zeros((4, 4), dtype=np.float32)
    used_4 = pa.accumulate_tile_to_grid(
        tile_path,
        dst_crs=crs,
        dst_transform=dst_transform,
        dst_shape=(4, 4),
        sum_arr=sum_4,
        cnt_arr=cnt_4,
        band_chunk=2,
        workers=4,
    )
    assert used_1 is True and used_4 is True
    np.testing.assert_allclose(cnt_4, cnt_1, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sum_4, sum_1, rtol=1e-6, atol=1e-6)
