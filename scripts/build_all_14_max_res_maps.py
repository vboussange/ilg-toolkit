"""Generate max-resolution conductance maps across ALL 14 regions (5 Wade + 9 Antunes):
- ResistanceGA2 (Geo, 960 m)
- Our GEO (C=0 Hölder Pooled: 960 m effective + 30 m native)
- Our AlphaEarth (C=0 Hölder Pooled: 960 m effective + 10 m native streamed via /vsicurl/)

Outputs under results/empty_grid_baseline/max_res_maps/:
  arrays_10m/{ds}_{reg}_ae_10m.npz               (cached float16 10 m AlphaEarth field)
  per_model/{ds}_{reg}_{rga_960m|geo_c0_30m|ae_c0_10m}.png
  comparisons/{ds}_{reg}_comparison.png          (2-row full + zoomed panel)
  all_14_regions_max_res_comparison.pdf          (unified multi-page PDF)
  max_res_maps_comparison.md                     (full index & verification table)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import sys
import threading
import time
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import prepare_alphaearth as pa  # noqa: E402


OUT_ROOT = REPO_ROOT / "results/empty_grid_baseline/max_res_maps"
ARRAYS_DIR = OUT_ROOT / "arrays_10m"
PER_MODEL_DIR = OUT_ROOT / "per_model"
COMP_DIR = OUT_ROOT / "comparisons"
AEF_INDEX_PATH = REPO_ROOT / "data/alphaearth_cache/aef_index.parquet"

PATCH_30M = 32
UPSCALE_10M = 3
PATCH_10M = PATCH_30M * UPSCALE_10M  # 96x96 native 10 m pixels per 960 m cell
ZOOM_COARSE = 5  # 5x5 coarse cells (~4.8 km x 4.8 km) = 160x160 px @30m = 480x480 px @10m
VMIN, VMAX = -3.0, 3.0
AE_YEAR = 2021

MODEL_CONFIGS = {
    "wade": {
        "geo_data": REPO_ROOT / "data/wade2025/processed",
        "rga_dir": REPO_ROOT / "results/resistancega_lopo/wade",
        "geo_c0_dir": REPO_ROOT / "results/gen_pooling/wade_geo_pooled_c0_holder_lsd7.0_asd0.2",
        "ae_c0_dir": REPO_ROOT / "results/gen_pooling/wade_ae_pooled_c0_holder_lsd3.0_asd0.2",
        "emp_raw": REPO_ROOT / "results/orig_LL/wade_empty_grid_lopo/all_populations_raw.csv",
        "regions": ("GSMNP", "PCSF", "CWMA", "ORR", "RRG"),
    },
    "antunes": {
        "geo_data": REPO_ROOT / "data/antunes/processed",
        "rga_dir": REPO_ROOT / "results/resistancega_lopo/antunes",
        "geo_c0_dir": REPO_ROOT / "results/gen_pooling/antunes_geo_pooled_c0_holder_lsd1.0_asd0.2",
        "ae_c0_dir": REPO_ROOT / "results/gen_pooling/antunes_ae_pooled_c0_holder_lsd0.5_asd0.2",
        "emp_raw": REPO_ROOT / "results/orig_LL/antunes_empty_grid_lopo/all_populations_raw.csv",
        "regions": ("LU_Lv", "S_Lm", "D_Lm", "L_Lm", "U_Lm", "T_Lm", "D_Lv", "S_Lv", "T_Lv"),
    },
}


def _standardize(arr: np.ndarray) -> np.ndarray:
    mean_val = np.nanmean(arr, dtype=np.float64)
    centered = arr - arr.dtype.type(mean_val)
    rms = np.sqrt(np.nanmean(centered**2, dtype=np.float64))
    return centered / arr.dtype.type(rms + 1e-12)
    
def _downsample_for_plot(arr: np.ndarray, max_dim: int = 2500) -> np.ndarray:
    step = max(1, max(arr.shape) // max_dim)
    return arr[::step, ::step] if step > 1 else arr


def _holder_pool(eta_fine: np.ndarray, alpha: float, p: int) -> np.ndarray:
    H, W = eta_fine.shape
    rows, cols = H // p, W // p
    blocks = (
        eta_fine[: rows * p, : cols * p]
        .reshape(rows, p, cols, p)
        .transpose(0, 2, 1, 3)
        .reshape(rows, cols, p * p)
    )
    mean_eta = np.mean(blocks, axis=2)
    delta = blocks - mean_eta[:, :, None]
    if abs(alpha) < 1e-3:
        return mean_eta + 0.5 * alpha * np.mean(delta**2, axis=2)
    scaled = alpha * delta
    m_max = np.max(scaled, axis=2, keepdims=True)
    lme = m_max[:, :, 0] + np.log(np.mean(np.exp(scaled - m_max), axis=2))
    return mean_eta + lme / alpha


def _compute_geo_30m(geo_reg_dir: Path, w_mean: np.ndarray, H_c: int, W_c: int) -> np.ndarray:
    feats = np.load(geo_reg_dir / "features.npy", mmap_mode="r")
    H_f, W_f = H_c * PATCH_30M, W_c * PATCH_30M
    eta = np.empty((H_f, W_f), dtype=np.float64)
    for r0 in range(0, H_f, 128):
        r1 = min(r0 + 128, H_f)
        blk = np.asarray(feats[r0:r1, :W_f, :], dtype=np.float64)
        eta[r0:r1, :] = blk @ w_mean
    return eta - np.mean(eta)


def _stream_ae_10m(
    ds: str,
    reg: str,
    cov_path: Path,
    w_mean: np.ndarray,
    H_c: int,
    W_c: int,
    meta_df,
    *,
    workers: int = 8,
    band_chunk: int = 4,
    overwrite: bool = False,
) -> tuple[np.ndarray, float, int]:
    """Stream native 10 m AlphaEarth tiles via /vsicurl/, project w_mean in-flight, and cache."""
    cache_path = ARRAYS_DIR / f"{ds}_{reg}_ae_10m.npz"
    if cache_path.is_file() and not overwrite:
        z = np.load(cache_path)
        return z["eta_10m"].astype(np.float32), float(z["coverage_pct"]), int(z["n_tiles"])

    ARRAYS_DIR.mkdir(parents=True, exist_ok=True)
    with rasterio.open(cov_path) as ref:
        dst_crs = ref.crs
        cov_transform = ref.transform
        cov_bounds = ref.bounds
    dst_h = H_c * PATCH_10M
    dst_w = W_c * PATCH_10M
    dst_transform = cov_transform * rasterio.Affine.scale(1.0 / UPSCALE_10M, 1.0 / UPSCALE_10M)
    dst_bounds_wgs84 = transform_bounds(dst_crs, "EPSG:4326", *cov_bounds, densify_pts=21)

    candidates = pa._select_candidate_tiles(meta_df, dst_bounds_wgs84, year=AE_YEAR)
    if candidates.empty:
        raise RuntimeError(f"No AlphaEarth {AE_YEAR} tiles found for {ds}/{reg}")

    sum_eta = np.zeros((dst_h, dst_w), dtype=np.float32)
    sum_w = np.zeros((dst_h, dst_w), dtype=np.float32)
    n_used = 0
    lut = pa._DEQUANT_LUT_ZERO  # int8(-128) -> 0.0 (masked explicitly via valid_0)
    w64 = w_mean.astype(np.float64)

    for ti, (_, row) in enumerate(candidates.iterrows(), start=1):
        full_url, rel_path = pa.resolve_tile_url(row, source="sourcecoop", base_url=pa.SOURCECOOP_BASE_URL)
        vsicurl_path = f"/vsicurl/{full_url}"
        t0 = time.monotonic()
        gdal_env = {**pa.VSICURL_GDAL_ENV, "GDAL_CACHEMAX": 16 * 1024 * 1024, "VSI_CACHE_SIZE": str(4 * 1024 * 1024)}

        with rasterio.Env(**gdal_env), rasterio.open(vsicurl_path) as src:
            src_crs = src.crs
            src_bounds = transform_bounds(dst_crs, src_crs, *cov_bounds, densify_pts=21)
            if not pa._bounds_intersect(src_bounds, src.bounds):
                continue
            win = pa._window_for_bounds(src_bounds, src.transform, src.width, src.height, pad_pixels=6)
            if win is None or win.width < 1 or win.height < 1:
                continue
            win_transform = src.window_transform(win)
            b0 = src.read(1, window=win)
            valid_0 = b0 != pa.NODATA_INT8
            if not np.any(valid_0):
                continue
            tile_h, tile_w = b0.shape
            eta_tile = lut[b0.view(np.uint8)] * np.float32(w64[0])
            del b0

        # Accumulate remaining 63 bands across parallel threads in low-RAM float32 (1 band at a time)
        lock = threading.Lock()
        n_w = min(max(1, workers), 4, 63)
        band_slices = [
            [int(b) for b in arr] for arr in np.array_split(np.arange(1, 64), n_w) if len(arr) > 0
        ]

        def _accum_bands(b_list: list[int]) -> None:
            local = np.zeros((tile_h, tile_w), dtype=np.float32)
            with rasterio.Env(**gdal_env), rasterio.open(vsicurl_path) as wsrc:
                for b in b_list:
                    raw_b = wsrc.read(b + 1, window=win)
                    local += lut[raw_b.view(np.uint8)] * np.float32(w64[b])
                    del raw_b
            with lock:
                eta_tile.__iadd__(local)
            del local

        with ThreadPoolExecutor(max_workers=len(band_slices)) as pool:
            futs = [pool.submit(_accum_bands, sl) for sl in band_slices]
            for fut in futs:
                fut.result()

        eta_tile[~valid_0] = 0.0
        wt_tile = valid_0.astype(np.float32)
        del valid_0

        reproj_eta = np.zeros((dst_h, dst_w), dtype=np.float32)
        reproject(
            source=eta_tile,
            destination=reproj_eta,
            src_transform=win_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=0.0,
            resampling=Resampling.bilinear,
        )
        del eta_tile
        sum_eta += reproj_eta
        del reproj_eta

        reproj_w = np.zeros((dst_h, dst_w), dtype=np.float32)
        reproject(
            source=wt_tile,
            destination=reproj_w,
            src_transform=win_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=0.0,
            resampling=Resampling.bilinear,
        )
        del wt_tile
        sum_w += reproj_w
        del reproj_w
        gc.collect()
        n_used += 1
        print(
            f"    [{ds}/{reg}] 10m tile {ti}/{len(candidates)} ({rel_path}) "
            f"win=({tile_h}x{tile_w}) done in {time.monotonic()-t0:.1f}s",
            flush=True,
        )

    cov_mask = sum_w > 0.0
    coverage_pct = float(np.mean(cov_mask) * 100.0)
    eta_f32 = np.zeros((dst_h, dst_w), dtype=np.float32)
    eta_f32[cov_mask] = sum_eta[cov_mask] / sum_w[cov_mask]
    eta_f32 -= np.float32(np.mean(eta_f32[cov_mask], dtype=np.float64))
    del sum_eta, sum_w, cov_mask

    np.savez_compressed(
        cache_path,
        eta_10m=eta_f32.astype(np.float16),
        coverage_pct=np.float32(coverage_pct),
        n_tiles=np.int32(n_used),
    )
    return eta_f32, coverage_pct, n_used


def _select_zoom_rc(eta_30m: np.ndarray, H_c: int, W_c: int, win: int = ZOOM_COARSE) -> tuple[int, int]:
    patches_arr = (
        eta_30m.reshape(H_c, PATCH_30M, W_c, PATCH_30M)
        .transpose(0, 2, 1, 3)
        .reshape(H_c, W_c, PATCH_30M * PATCH_30M)
    )
    sub_var = np.var(patches_arr, axis=2)
    coarse_mean = np.mean(patches_arr, axis=2)
    grad = np.abs(np.gradient(coarse_mean, axis=0)) + np.abs(np.gradient(coarse_mean, axis=1))
    score = (sub_var / (np.mean(sub_var) + 1e-12)) + 0.6 * (grad / (np.mean(grad) + 1e-12))
    margin = 2
    best_s, best_rc = -1.0, (margin, margin)
    for r0 in range(margin, max(margin + 1, H_c - win - margin + 1)):
        for c0 in range(margin, max(margin + 1, W_c - win - margin + 1)):
            s = float(np.mean(score[r0 : r0 + win, c0 : c0 + win]))
            if s > best_s:
                best_s, best_rc = s, (r0, c0)
    return best_rc


def _metrics_for_region(run_dir: Path, emp_raw: pd.DataFrame, region: str) -> dict[str, float]:
    raw = pd.read_csv(run_dir / "all_populations_raw.csv")
    g_raw = raw[raw["region"] == region]
    g_emp = emp_raw[emp_raw["region"] == region][["held_out_pop", "empty_grid_test_nll"]].rename(
        columns={"empty_grid_test_nll": "ref_emp"}
    )
    gm = g_raw.merge(g_emp, on="held_out_pop")
    dnll_emp = float((gm["model_test_nll"] - gm["ref_emp"]).sum())
    stab = pd.read_csv(run_dir / "conductance_grid_stability.csv")
    icc = float(stab.loc[stab["region"] == region, "icc"].iloc[0])
    pp_path = run_dir / "pair_predictions.csv"
    if pp_path.is_file():
        gp = pd.read_csv(pp_path)
        gp = gp[gp["region"] == region]
        y, yhat = gp["target"].to_numpy(np.float64), gp["pred_model"].to_numpy(np.float64)
        r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / float(np.sum((y - np.mean(y)) ** 2))
        r = float(np.corrcoef(y, yhat)[0, 1])
        rho = float(spearmanr(y, yhat).statistic)
    else:
        r2 = r = rho = float("nan")
    return {"dnll_emp": dnll_emp, "icc": icc, "r2": r2, "r": r, "rho": rho}


def _save_standalone(arr: np.ndarray, title: str, subtitle: str, out_path: Path, border_color: str) -> None:
    h, w = arr.shape
    aspect = w / max(h, 1)
    fig_h = 6.2
    fig_w = max(4.8, min(9.5, fig_h * aspect + 1.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="white")
    im = ax.imshow(_downsample_for_plot(arr), cmap="RdBu", norm=Normalize(VMIN, VMAX), interpolation="nearest", aspect="equal")
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_color)
        sp.set_linewidth(2.0)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10.5, fontweight="bold", pad=8, color="#1a1a1a")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.04)
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cb.set_label("Standardized Log-Conductance z  (red = barrier, blue = corridor)", fontsize=8.5, fontweight="bold")
    fig.text(0.5, 0.01, "Coordinates omitted for privacy.", ha="center", fontsize=7.2, color="#666666")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def _make_comparison_fig(bundle: dict) -> plt.Figure:
    ds, reg = bundle["ds"], bundle["reg"]
    H_c, W_c = bundle["H_c"], bundle["W_c"]
    zr, zc = bundle["zoom_rc"]

    fig = plt.figure(figsize=(18.0, 9.6), facecolor="white")
    fig.suptitle(
        f"{ds.title()} · {reg}  ({H_c}×{W_c} coarse cells) — Max-Resolution Conductance Comparison: "
        f"ResistanceGA2 (960 m) vs GEO (30 m) vs AlphaEarth (10 m)",
        fontsize=12.6,
        fontweight="bold",
        y=0.968,
        color="#1a1a1a",
    )

    outer = gridspec.GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.0, 0.96, 0.055],
        hspace=0.23,
        left=0.03,
        right=0.985,
        top=0.905,
        bottom=0.072,
    )

    cmap = plt.get_cmap("RdBu")
    norm = Normalize(vmin=VMIN, vmax=VMAX)

    # Top row: 5 full-region maps
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0], wspace=0.06)
    mr, mg, ma = bundle["m_rga"], bundle["m_geo"], bundle["m_ae"]

    top_items = [
        (
            bundle["rga_960"],
            "ResistanceGA2\n(Geo, 960 m)",
            f"ΔNLL_emp={mr['dnll_emp']:+.1f} · ICC={mr['icc']:.2f}\nR²={mr['r2']:+.2f} · r={mr['r']:.2f}",
            "#c0392b",
            1,
        ),
        (
            bundle["geo_960"],
            "Our GEO\n(960 m effective)",
            f"ΔNLL_emp={mg['dnll_emp']:+.1f} · ICC={mg['icc']:.2f}\nR²={mg['r2']:+.2f} · r={mg['r']:.2f} (α={bundle['alpha_geo']:+.2f})",
            "#2471a3",
            1,
        ),
        (
            bundle["geo_30m"],
            "Our GEO\n(30 m max res)",
            f"{H_c*PATCH_30M}×{W_c*PATCH_30M} px\n(1,024× finer than 960 m)",
            "#1a5276",
            PATCH_30M,
        ),
        (
            bundle["ae_960"],
            "Our AlphaEarth\n(960 m effective)",
            f"ΔNLL_emp={ma['dnll_emp']:+.1f} · ICC={ma['icc']:.2f}\nR²={ma['r2']:+.2f} · r={ma['r']:.2f} (α={bundle['alpha_ae']:+.2f})",
            "#27ae60",
            1,
        ),
        (
            bundle["ae_10m"],
            "Our AlphaEarth\n(10 m native max res)",
            f"{H_c*PATCH_10M}×{W_c*PATCH_10M} px · r_rep={bundle['check_r_10m']:.3f}\n(9,216× finer than 960 m)",
            "#145a32",
            PATCH_10M,
        ),
    ]

    im_ref = None
    for ci, (arr, t_str, cap_str, col, scale) in enumerate(top_items):
        ax = fig.add_subplot(top_gs[0, ci])
        step = max(1, max(arr.shape) // 2500)
        arr_plot = arr[::step, ::step] if step > 1 else arr
        scale_plot = scale / step
        im_ref = ax.imshow(arr_plot, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.0 if ci in (2, 4) else 1.3)
        ax.set_title(t_str, fontsize=9.6, fontweight="bold", color=col, pad=6)
        ax.set_xlabel(cap_str, fontsize=7.6, color="#222222", labelpad=4)

        # Zoom box (~4.8 km x 4.8 km)
        rect_w = patches.Rectangle(
            (zc * scale_plot - 0.5, zr * scale_plot - 0.5),
            ZOOM_COARSE * scale_plot,
            ZOOM_COARSE * scale_plot,
            linewidth=2.0,
            edgecolor="white",
            linestyle="-",
            facecolor="none",
            zorder=4,
        )
        rect_d = patches.Rectangle(
            (zc * scale_plot - 0.5, zr * scale_plot - 0.5),
            ZOOM_COARSE * scale_plot,
            ZOOM_COARSE * scale_plot,
            linewidth=1.3,
            edgecolor="black",
            linestyle="--",
            facecolor="none",
            zorder=5,
        )
        ax.add_patch(rect_w)
        ax.add_patch(rect_d)
        
    # Bottom row: 3 magnified ~4.8 x 4.8 km zooms (RGA 960 m | GEO 30 m | AE 10 m)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.08)
    rga_z = bundle["rga_960"][zr : zr + ZOOM_COARSE, zc : zc + ZOOM_COARSE]
    geo_z = bundle["geo_30m"][zr * PATCH_30M : (zr + ZOOM_COARSE) * PATCH_30M, zc * PATCH_30M : (zc + ZOOM_COARSE) * PATCH_30M]
    ae_z = bundle["ae_10m"][zr * PATCH_10M : (zr + ZOOM_COARSE) * PATCH_10M, zc * PATCH_10M : (zc + ZOOM_COARSE) * PATCH_10M]

    km_size = ZOOM_COARSE * 0.96
    bot_items = [
        (rga_z, f"Zoom ({km_size:.1f}×{km_size:.1f} km) — ResistanceGA2 (5×5 @ 960 m)", "25 cells total", "#c0392b", 1, False),
        (geo_z, f"Zoom ({km_size:.1f}×{km_size:.1f} km) — Our GEO (160×160 @ 30 m)", "25,600 px (30 m resolution)", "#1a5276", PATCH_30M, True),
        (ae_z, f"Zoom ({km_size:.1f}×{km_size:.1f} km) — Our AlphaEarth (480×480 @ 10 m)", "230,400 px (native 10 m resolution!)", "#145a32", PATCH_10M, True),
    ]
    for ci, (arr, t_str, cap_str, col, scale, show_bar) in enumerate(bot_items):
        ax = fig.add_subplot(bot_gs[0, ci])
        ax.imshow(arr, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for k in range(1, ZOOM_COARSE):
            pos = k * scale - 0.5
            ax.axhline(pos, color="black", linewidth=0.55, alpha=0.32 if scale > 1 else 0.45, linestyle="--" if scale > 1 else "-")
            ax.axvline(pos, color="black", linewidth=0.55, alpha=0.32 if scale > 1 else 0.45, linestyle="--" if scale > 1 else "-")
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.0)
        ax.set_title(t_str, fontsize=9.2, fontweight="bold", color=col, pad=6)
        ax.set_xlabel(cap_str, fontsize=7.9, color="#222222", labelpad=4)
        

        if show_bar:
            px_per_m = 1.0 / 30.0 if ci == 1 else 1.0 / 10.0
            bar_px = 1000.0 * px_per_m
            x0, y0 = 0.04 * arr.shape[1], 0.94 * arr.shape[0]
            ax.plot([x0, x0 + bar_px], [y0, y0], color="black", linewidth=3.4, solid_capstyle="butt")
            ax.plot([x0, x0 + bar_px], [y0, y0], color="white", linewidth=1.7, solid_capstyle="butt")
            ax.text(
                x0 + bar_px / 2,
                y0 - 0.025 * arr.shape[0],
                "1 km",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="black",
                bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
            )

    cax = fig.add_subplot(outer[2])
    cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cb.set_label(
        "Standardized Log-Conductance z  (red = landscape barrier, blue = dispersal corridor  ·  shared scale [−3, +3])",
        fontsize=9.2,
        fontweight="bold",
        labelpad=3,
    )
    cb.ax.tick_params(labelsize=8.4)

    fig.text(
        0.03,
        0.012,
        "Coordinates and population dots omitted for privacy.  Faint dashed grid on zoomed panels marks the 960 m coarse cell boundaries.  "
        f"AlphaEarth 10 m streamed natively from Source Cooperative ({AE_YEAR}).",
        fontsize=7.6,
        color="#555555",
    )
    return fig


def write_markdown(sdf: pd.DataFrame) -> None:
    """Scrive l'indice markdown con delta rispetto a LL Pooled a 960 m (stesso modello a risoluzione normale)."""
    core = pd.read_csv(REPO_ROOT / "results/empty_grid_baseline/core_benchmark_empty_grid_per_region.csv")
    ll = {}
    for _, row in core.iterrows():
        if row["model"] in ("LL Geo Pooled", "LL Geo Pooled evo_unit"):
            ll[("geo", row["dataset"], row["region"])] = float(row["sum_delta_nll_vs_empty"])
        elif row["model"] in ("LL AlphaEarth Pooled", "LL AlphaEarth Pooled evo_unit"):
            ll[("ae", row["dataset"], row["region"])] = float(row["sum_delta_nll_vs_empty"])
    rs = sdf["r_10m_vs_960m"]
    md = [
        "# Max-Resolution Conductance Map Comparisons — All 14 Regions (`960 m` / `30 m` / `10 m`)",
        "",
        "- **Unified multi-page PDF (all 14 regions):** [all_14_regions_max_res_comparison.pdf](all_14_regions_max_res_comparison.pdf)",
        "- **GEOS comparison PDF (`ResistanceGA2`-GEOS vs our `GEOS` 30 m vs our `AlphaEarth` 10 m):** [all_14_regions_geos_max_res_comparison.pdf](all_14_regions_geos_max_res_comparison.pdf)",
        "- **GEO vs GEOS PDF (`ResistanceGA2` and our `C=0` Hölder, GEO vs GEO+slope):** [all_14_regions_geo_vs_geos_comparison.pdf](all_14_regions_geo_vs_geos_comparison.pdf)",
        "- **Shared color scale:** `RdBu` **standardized centered log-conductance** $z_p = (\\ell_p - \\bar{\\ell}) / \\mathrm{RMS}(\\ell - \\bar{\\ell}) \\in [-3, +3]$ (red = barrier, blue = corridor).",
        "- **Resolutions:** `ResistanceGA2` = `960 m`; **Our `GEO`** (`C=0` Hölder Pooled) = `960 m` eff. & **`30 m` native**; **Our `AlphaEarth`** (`C=0` Hölder Pooled) = `960 m` eff. & **`10 m` native** (streamed from Source Cooperative `2021`).",
        f"- **10 m AlphaEarth streaming check:** `{sdf['cov_10m_pct'].min():.1f}%` valid-pixel coverage in all 14 regions (`{int(sdf['n_tiles'].min())}–{int(sdf['n_tiles'].max())}` GeoTIFF tiles stitched per region); Pearson $r$ between the `10 m` field re-pooled to `960 m` and the saved LOPO `960 m` surface is `{rs.min():.4f}–{rs.max():.4f}`.",
        "- **Parenthetical delta `(±X.X)`:** change in $\\Delta\\text{NLL}_{\\text{emp}}$ of the `C=0` Hölder Pooled model (max-res) relative to the `LL Pooled` model with the same features at standard `960 m` resolution (negative = better).",
        "- **Privacy:** no geographic coordinates or population markers are displayed on any map.",
        "",
        "| Dataset | Region | 960 m Grid | 10 m Shape | `RGA` ΔNLL_emp (`ICC`) | `GEO` ΔNLL_emp (vs `LL` 960 m) · `ICC` | `AE` ΔNLL_emp (vs `LL` 960 m) · `ICC` | Comparison PNG | Standalone Max-Res |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for _, r in sdf.iterrows():
        ds, reg = r["dataset"], r["region"]
        dg = r["geo_dnll_emp"] - ll[("geo", ds, reg)]
        da = r["ae_dnll_emp"] - ll[("ae", ds, reg)]
        md.append(
            f"| {ds} | **{reg}** | `{r['grid_960m']}` | `{r['shape_10m']}` | "
            f"`{r['rga_dnll_emp']:+.1f}` (`{r['rga_icc']:.2f}`) | "
            f"`{r['geo_dnll_emp']:+.1f}` (`{dg:+.1f}`) · `{r['geo_icc']:.2f}` | "
            f"`{r['ae_dnll_emp']:+.1f}` (`{da:+.1f}`) · `{r['ae_icc']:.2f}` | "
            f"[comparison](comparisons/{ds}_{reg}_comparison.png) | "
            f"[RGA](per_model/{ds}_{reg}_rga_960m.png) · [GEO 30m](per_model/{ds}_{reg}_geo_c0_30m.png) · [AE 10m](per_model/{ds}_{reg}_ae_c0_10m.png) |"
        )
    master = (REPO_ROOT / "results/empty_grid_baseline/master_benchmark_tables_empty_grid.md").read_text(encoding="utf-8")
    i0 = master.index("## Table 1A")
    i1 = master.index("## Secondary Experiment Suites")
    section = master[i0:i1].rstrip().rstrip("-").rstrip()
    md += ["", "---", "", "# Complete Model Comparison (Baseline: Empty Grid `c_p ≡ 1`)", "", section]
    (OUT_ROOT / "max_res_maps_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="*", default=None, help="Optional subset of regions (e.g. ORR PCSF)")
    parser.add_argument("--skip-pdf", action="store_true", help="Skip writing unified PDF (for single-region tests)")
    parser.add_argument("--overwrite-10m", action="store_true", help="Re-stream 10 m arrays even if cached")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    COMP_DIR.mkdir(parents=True, exist_ok=True)

    meta_df = None
    rga_core = pd.read_csv(REPO_ROOT / "results/empty_grid_baseline/core_benchmark_empty_grid_per_region.csv")

    all_targets = [
        (ds, reg) for ds in ("wade", "antunes") for reg in MODEL_CONFIGS[ds]["regions"]
    ]
    if args.regions:
        req = set(args.regions)
        all_targets = [(ds, reg) for ds, reg in all_targets if reg in req]

    pdf_path = OUT_ROOT / "all_14_regions_max_res_comparison.pdf"
    pdf_ctx = PdfPages(pdf_path) if not args.skip_pdf else None
    summary_rows = []

    try:
        for ds, reg in all_targets:
            t_reg = time.monotonic()
            cfg = MODEL_CONFIGS[ds]
            emp_raw = pd.read_csv(cfg["emp_raw"])
            print(f"\n=== [{ds}/{reg}] ===", flush=True)

            zrga = np.load(cfg["rga_dir"] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
            zgeo = np.load(cfg["geo_c0_dir"] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
            zae = np.load(cfg["ae_c0_dir"] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)

            rga_960 = np.asarray(zrga["consensus_mean_log"], dtype=np.float64)
            geo_960 = np.asarray(zgeo["consensus_mean_log"], dtype=np.float64)
            ae_960 = np.asarray(zae["consensus_mean_log"], dtype=np.float64)
            w_geo = np.mean(np.asarray(zgeo["coefficients"], dtype=np.float64), axis=0)
            w_ae = np.mean(np.asarray(zae["coefficients"], dtype=np.float64), axis=0)
            alpha_geo = float(np.mean(zgeo["pooling_alphas"]))
            alpha_ae = float(np.mean(zae["pooling_alphas"]))
            H_c, W_c = geo_960.shape

            # 30 m GEO (instant from local features.npy)
            geo_30m = _compute_geo_30m(cfg["geo_data"] / reg, w_geo, H_c, W_c)

            # 10 m native AlphaEarth (streamed via /vsicurl/ and cached; lazy-load parquet index only if needed)
            cache_path_10m = ARRAYS_DIR / f"{ds}_{reg}_ae_10m.npz"
            if (not cache_path_10m.is_file() or args.overwrite_10m) and meta_df is None:
                loaded_meta = pa.load_lightweight_metadata(AEF_INDEX_PATH)
                meta_df = loaded_meta[0] if isinstance(loaded_meta, tuple) else loaded_meta
            cov_path = cfg["geo_data"] / reg / "covariates.tif"
            ae_10m, cov_pct, n_tiles = _stream_ae_10m(
                ds, reg, cov_path, w_ae, H_c, W_c, meta_df,
                workers=args.workers, overwrite=args.overwrite_10m,
            )

            # Verify 10 m -> 960 m Hölder pooling matches saved 960 m NPZ
            ae_repooled = _holder_pool(ae_10m.astype(np.float32), alpha_ae, PATCH_10M)
            ae_repooled -= np.mean(ae_repooled)
            check_r_10m = float(np.corrcoef(ae_repooled.ravel(), ae_960.ravel())[0, 1])

            # Metrics
            rr = rga_core[
                (rga_core["dataset"] == ds)
                & (rga_core["model"] == "ResistanceGA2 (Geo, Single)")
                & (rga_core["region"] == reg)
            ].iloc[0]
            m_rga = {
                "dnll_emp": float(rr["sum_delta_nll_vs_empty"]),
                "icc": float(rr["icc_raw"]),
                "r2": float(rr["within_r2"]),
                "r": float(rr["within_r"]),
                "rho": float(rr["within_rho"]),
            }
            m_geo = _metrics_for_region(cfg["geo_c0_dir"], emp_raw, reg)
            m_ae = _metrics_for_region(cfg["ae_c0_dir"], emp_raw, reg)

            zoom_rc = _select_zoom_rc(ae_10m[::UPSCALE_10M, ::UPSCALE_10M], H_c, W_c, ZOOM_COARSE)

            # Standardize all fields (unit RMS) for plotting on shared [-3, +3] scale
            rga_960_z = _standardize(rga_960)
            geo_960_z = _standardize(geo_960)
            geo_30m_z = _standardize(geo_30m)
            ae_960_z = _standardize(ae_960)
            ae_10m_z = _standardize(ae_10m)

            bundle = {
                "ds": ds,
                "reg": reg,
                "H_c": H_c,
                "W_c": W_c,
                "rga_960": rga_960_z,
                "geo_960": geo_960_z,
                "geo_30m": geo_30m_z,
                "ae_960": ae_960_z,
                "ae_10m": ae_10m_z,
                "alpha_geo": alpha_geo,
                "alpha_ae": alpha_ae,
                "check_r_10m": check_r_10m,
                "m_rga": m_rga,
                "m_geo": m_geo,
                "m_ae": m_ae,
                "zoom_rc": zoom_rc,
            }

            # Save standalone max-res PNGs per model
            _save_standalone(
                rga_960_z, f"{ds.title()} {reg} — ResistanceGA2 (Geo, 960 m)",
                f"ΔNLL_emp={m_rga['dnll_emp']:+.1f} · ICC={m_rga['icc']:.2f} · R²={m_rga['r2']:+.2f} · r={m_rga['r']:.2f}",
                PER_MODEL_DIR / f"{ds}_{reg}_rga_960m.png", "#c0392b",
            )
            _save_standalone(
                geo_30m_z, f"{ds.title()} {reg} — Our GEO (C=0 Hölder, 30 m max res)",
                f"ΔNLL_emp={m_geo['dnll_emp']:+.1f} · ICC={m_geo['icc']:.2f} · R²={m_geo['r2']:+.2f} · α={alpha_geo:+.2f}",
                PER_MODEL_DIR / f"{ds}_{reg}_geo_c0_30m.png", "#1a5276",
            )
            _save_standalone(
                ae_10m_z, f"{ds.title()} {reg} — Our AlphaEarth (C=0 Hölder, native 10 m max res)",
                f"ΔNLL_emp={m_ae['dnll_emp']:+.1f} · ICC={m_ae['icc']:.2f} · R²={m_ae['r2']:+.2f} · α={alpha_ae:+.2f} · r_rep={check_r_10m:.3f}",
                PER_MODEL_DIR / f"{ds}_{reg}_ae_c0_10m.png", "#145a32",
            )

            # Save comparison PNG + PDF page
            fig = _make_comparison_fig(bundle)
            comp_png = COMP_DIR / f"{ds}_{reg}_comparison.png"
            fig.savefig(comp_png, dpi=220, facecolor="white")
            if pdf_ctx is not None:
                pdf_ctx.savefig(fig, facecolor="white")
            plt.close(fig)

            elapsed = time.monotonic() - t_reg
            print(
                f"  DONE {ds}/{reg} in {elapsed:.1f}s | 10m cov={cov_pct:.2f}% ({n_tiles} tiles) | "
                f"r(10m→960m vs NPZ)={check_r_10m:.4f} | "
                f"ΔNLL_emp: RGA={m_rga['dnll_emp']:+.1f}, GEO={m_geo['dnll_emp']:+.1f}, AE={m_ae['dnll_emp']:+.1f}",
                flush=True,
            )
            summary_rows.append(
                {
                    "dataset": ds,
                    "region": reg,
                    "grid_960m": f"{H_c}x{W_c}",
                    "shape_10m": f"{H_c*PATCH_10M}x{W_c*PATCH_10M}",
                    "cov_10m_pct": cov_pct,
                    "n_tiles": n_tiles,
                    "r_10m_vs_960m": check_r_10m,
                    "rga_dnll_emp": m_rga["dnll_emp"],
                    "geo_dnll_emp": m_geo["dnll_emp"],
                    "ae_dnll_emp": m_ae["dnll_emp"],
                    "rga_icc": m_rga["icc"],
                    "geo_icc": m_geo["icc"],
                    "ae_icc": m_ae["icc"],
                }
            )
    finally:
        if pdf_ctx is not None:
            pdf_ctx.close()

    if not args.regions:
        sdf = pd.DataFrame(summary_rows)
        sdf.to_csv(OUT_ROOT / "max_res_verification_summary.csv", index=False)
        write_markdown(sdf)
        print(f"\nWrote unified PDF: {pdf_path}")
        print(f"Wrote index MD:    {OUT_ROOT / 'max_res_maps_comparison.md'}")


if __name__ == "__main__":
    main()