"""Generate high-resolution (30 m native) conductance map comparisons of the best
Generalized Hölder Pooling model (Wade AE C=0 Pooled) vs ResistanceGA2 (960 m).

Outputs (under results/empty_grid_baseline/figures_30m/):
    wade_30m_holder_vs_rga_top3.png / .pdf     (GSMNP, CWMA, PCSF full regions)
    wade_30m_zoom_vs_rga.png / .pdf            (GSMNP & PCSF 12x12 coarse = 384x384 px zoom)
    wade_30m_holder_vs_rga_orr_rrg.png / .pdf  (ORR, RRG full regions)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parent.parent
C0_DIR = REPO_ROOT / "results/gen_pooling/wade_ae_pooled_c0_holder_lsd3.0_asd0.2"
RGA_DIR = REPO_ROOT / "results/resistancega_lopo/wade"
RGA_EMP_REG = REPO_ROOT / "results/empty_grid_baseline/runs/resistancega_lopo/wade/regions_summary.csv"
RGA_PER_REG = REPO_ROOT / "results/empty_grid_baseline/core_benchmark_empty_grid_per_region.csv"
EMP_RAW = REPO_ROOT / "results/orig_LL/wade_empty_grid_lopo/all_populations_raw.csv"
AE_DATA = REPO_ROOT / "data/wade2025/processed_alphaearth"

OUT_DIR = REPO_ROOT / "results/empty_grid_baseline/figures_30m"
PATCH_SIZE = 32
VMIN, VMAX = -3.0, 3.0
ZOOM_PATCHES = 12  # 12x12 coarse cells = 384x384 native 30m pixels (~11.5 km x 11.5 km)


def _holder_pool(eta_fine: np.ndarray, alpha: float, p: int = PATCH_SIZE) -> np.ndarray:
    H, W = eta_fine.shape
    rows, cols = H // p, W // p
    patches_arr = (
        eta_fine[: rows * p, : cols * p]
        .reshape(rows, p, cols, p)
        .transpose(0, 2, 1, 3)
        .reshape(rows, cols, p * p)
    )
    mean_eta = np.mean(patches_arr, axis=2)
    delta = patches_arr - mean_eta[:, :, None]
    if abs(alpha) < 1e-3:
        m2 = np.mean(delta**2, axis=2)
        return mean_eta + 0.5 * alpha * m2
    scaled = alpha * delta
    m_max = np.max(scaled, axis=2, keepdims=True)
    lme = m_max[:, :, 0] + np.log(np.mean(np.exp(scaled - m_max), axis=2))
    return mean_eta + lme / alpha


def _compute_eta_30m(region: str, w_mean: np.ndarray, H_c: int, W_c: int) -> np.ndarray:
    feat_path = AE_DATA / region / "features.npy"
    feats = np.load(feat_path, mmap_mode="r")
    H_f, W_f, C = feats.shape
    assert C == w_mean.shape[0], f"{region}: channel mismatch {C} vs {w_mean.shape[0]}"
    assert H_f >= H_c * PATCH_SIZE and W_f >= W_c * PATCH_SIZE

    eta = np.empty((H_c * PATCH_SIZE, W_c * PATCH_SIZE), dtype=np.float64)
    chunk = 128
    for r0 in range(0, H_c * PATCH_SIZE, chunk):
        r1 = min(r0 + chunk, H_c * PATCH_SIZE)
        blk = np.asarray(feats[r0:r1, : W_c * PATCH_SIZE, :], dtype=np.float64)
        if np.isnan(blk).any():
            raise ValueError(f"{region}: NaN detected in features.npy rows {r0}:{r1}")
        eta[r0:r1, :] = blk @ w_mean
    return eta - np.mean(eta)


def _select_zoom_window(eta_30m: np.ndarray, H_c: int, W_c: int, win: int = ZOOM_PATCHES) -> tuple[int, int]:
    """Select interior win x win coarse-cell window maximizing sub-patch variance + spatial contrast."""
    patches_arr = (
        eta_30m.reshape(H_c, PATCH_SIZE, W_c, PATCH_SIZE)
        .transpose(0, 2, 1, 3)
        .reshape(H_c, W_c, PATCH_SIZE * PATCH_SIZE)
    )
    sub_var = np.var(patches_arr, axis=2)
    coarse_mean = np.mean(patches_arr, axis=2)
    coarse_grad = np.abs(np.gradient(coarse_mean, axis=0)) + np.abs(np.gradient(coarse_mean, axis=1))
    # Favor regions with BOTH high sub-patch variance AND rich coarse barrier/corridor contrast
    score_map = (sub_var / (np.mean(sub_var) + 1e-12)) + 0.6 * (coarse_grad / (np.mean(coarse_grad) + 1e-12))

    margin = 3
    best_score = -1.0
    best_rc = (margin, margin)
    for r0 in range(margin, H_c - win - margin + 1):
        for c0 in range(margin, W_c - win - margin + 1):
            s = float(np.mean(score_map[r0 : r0 + win, c0 : c0 + win]))
            if s > best_score:
                best_score = s
                best_rc = (r0, c0)
    return best_rc


def _load_region_bundle(region: str, c0_raw: pd.DataFrame, c0_pp: pd.DataFrame, c0_stab: pd.DataFrame,
                        emp_raw: pd.DataFrame, rga_preg: pd.DataFrame) -> dict:
    zc0 = np.load(C0_DIR / "conductance_grids" / f"{region}.npz", allow_pickle=True)
    zrga = np.load(RGA_DIR / "conductance_grids" / f"{region}.npz", allow_pickle=True)

    c0_960 = np.asarray(zc0["consensus_mean_log"], dtype=np.float64)
    rga_960 = np.asarray(zrga["consensus_mean_log"], dtype=np.float64)
    coeffs = np.asarray(zc0["coefficients"], dtype=np.float64)
    alphas = np.asarray(zc0["pooling_alphas"], dtype=np.float64)
    w_mean = np.mean(coeffs, axis=0)
    alpha_mean = float(np.mean(alphas))
    H_c, W_c = c0_960.shape

    eta_30m = _compute_eta_30m(region, w_mean, H_c, W_c)
    # Sanity-check exact agreement between recomputed Holder-pooled 30m map and saved 960m NPZ
    repooled = _holder_pool(eta_30m, alpha_mean, PATCH_SIZE)
    repooled -= np.mean(repooled)
    check_r = float(np.corrcoef(repooled.ravel(), c0_960.ravel())[0, 1])

    # Metrics for C=0 vs Empty Grid
    g_raw = c0_raw[c0_raw["region"] == region]
    g_emp = emp_raw[emp_raw["region"] == region][["held_out_pop", "empty_grid_test_nll"]].rename(
        columns={"empty_grid_test_nll": "ref_empty_grid_test_nll"}
    )
    gm = g_raw.merge(g_emp, on="held_out_pop")
    c0_dnll_emp = float((gm["model_test_nll"] - gm["ref_empty_grid_test_nll"]).sum())
    c0_icc = float(c0_stab.loc[c0_stab["region"] == region, "icc"].iloc[0])
    gp = c0_pp[c0_pp["region"] == region]
    y, yhat = gp["target"].to_numpy(dtype=np.float64), gp["pred_model"].to_numpy(dtype=np.float64)
    c0_r2 = 1.0 - float(np.sum((y - yhat) ** 2)) / float(np.sum((y - np.mean(y)) ** 2))
    c0_r = float(np.corrcoef(y, yhat)[0, 1])
    c0_rho = float(spearmanr(y, yhat).statistic)

    # Metrics for ResistanceGA2 vs Empty Grid
    rr = rga_preg[(rga_preg["dataset"] == "wade") & (rga_preg["model"] == "ResistanceGA2 (Geo, Single)") & (rga_preg["region"] == region)].iloc[0]

    print(
        f"{region:5s} | repooled_r={check_r:.6f} | α={alpha_mean:+.3f} | "
        f"RGA[{np.percentile(rga_960,2):+.2f}, {np.percentile(rga_960,98):+.2f}] "
        f"C0_960[{np.percentile(c0_960,2):+.2f}, {np.percentile(c0_960,98):+.2f}] "
        f"30m[{np.percentile(eta_30m,2):+.2f}, {np.percentile(eta_30m,98):+.2f}] | "
        f"ΔNLL_emp C0={c0_dnll_emp:+.2f} vs RGA={rr['sum_delta_nll_vs_empty']:+.2f}"
    )
    if check_r < 0.99:
        raise RuntimeError(f"{region}: repooled correlation too low ({check_r:.4f})")

    return {
        "region": region,
        "H_c": H_c,
        "W_c": W_c,
        "rga_960": rga_960,
        "c0_960": c0_960,
        "eta_30m": eta_30m,
        "alpha": alpha_mean,
        "check_r": check_r,
        "c0_dnll_emp": c0_dnll_emp,
        "c0_icc": c0_icc,
        "c0_r2": c0_r2,
        "c0_r": c0_r,
        "c0_rho": c0_rho,
        "rga_dnll_emp": float(rr["sum_delta_nll_vs_empty"]),
        "rga_icc": float(rr["icc_raw"]),
        "rga_r2": float(rr["within_r2"]),
        "rga_r": float(rr["within_r"]),
        "zoom_rc": _select_zoom_window(eta_30m, H_c, W_c, ZOOM_PATCHES),
    }


def _plot_full_regions(bundles: list[dict], title: str, out_stem: Path, show_zoom_for: set[str]) -> None:
    n_rows = len(bundles)
    fig_h = 3.95 * n_rows + 1.55
    fig = plt.figure(figsize=(15.4, fig_h), facecolor="white")
    fig.suptitle(title, fontsize=13.2, fontweight="bold", y=1.0 - 0.34 / fig_h, color="#1a1a1a")

    gs = gridspec.GridSpec(
        n_rows + 1,
        3,
        figure=fig,
        height_ratios=[1.0] * n_rows + [0.075 if n_rows == 3 else 0.105],
        wspace=0.06,
        hspace=0.22,
        left=0.055,
        right=0.985,
        top=1.0 - 0.92 / fig_h,
        bottom=0.92 / fig_h,
    )

    cmap = plt.get_cmap("RdBu")
    norm = Normalize(vmin=VMIN, vmax=VMAX)

    col_headers = [
        "ResistanceGA2  (Geo, 960 m)",
        "AE + Hölder Pooling  (960 m effective grid)",
        "AE + Hölder Pooling — Native 30 m  (1,024× finer)",
    ]
    im_ref = None
    for ri, b in enumerate(bundles):
        reg = b["region"]
        H_c, W_c = b["H_c"], b["W_c"]
        zr, zc = b["zoom_rc"]

        panels = [
            (
                b["rga_960"],
                f"ΔNLL_emp = {b['rga_dnll_emp']:+.1f}  ·  ICC = {b['rga_icc']:.2f}  ·  R² = {b['rga_r2']:+.2f}  ·  r = {b['rga_r']:.2f}",
                False,
            ),
            (
                b["c0_960"],
                f"ΔNLL_emp = {b['c0_dnll_emp']:+.1f}  ·  ICC = {b['c0_icc']:.2f}  ·  R² = {b['c0_r2']:+.2f}  ·  r = {b['c0_r']:.2f}",
                False,
            ),
            (
                b["eta_30m"],
                f"Same w_lin evaluated per 30 m pixel ({H_c*PATCH_SIZE}×{W_c*PATCH_SIZE} px; α={b['alpha']:+.2f})",
                True,
            ),
        ]

        for ci, (arr, caption, is_fine) in enumerate(panels):
            ax = fig.add_subplot(gs[ri, ci])
            im_ref = ax.imshow(arr, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#1e8449" if ci == 2 else ("#c0392b" if ci == 0 else "#2471a3"))
                sp.set_linewidth(1.8 if ci == 2 else 1.2)

            if ri == 0:
                ax.set_title(
                    col_headers[ci],
                    fontsize=10.3,
                    fontweight="bold",
                    pad=9,
                    color="#145a32" if ci == 2 else ("#922b21" if ci == 0 else "#1b4f72"),
                )

            if ci == 0:
                ax.set_ylabel(
                    f"{reg}\n({H_c}×{W_c} cells)",
                    fontsize=10.5,
                    fontweight="bold",
                    color="#1a1a1a",
                    labelpad=8,
                )

            ax.set_xlabel(caption, fontsize=8.0, color="#2c3e50", labelpad=4)

            if reg in show_zoom_for:
                scale = PATCH_SIZE if is_fine else 1
                rect = patches.Rectangle(
                    (zc * scale - 0.5, zr * scale - 0.5),
                    ZOOM_PATCHES * scale,
                    ZOOM_PATCHES * scale,
                    linewidth=1.8,
                    edgecolor="#111111",
                    linestyle="--",
                    facecolor="none",
                    zorder=5,
                )
                ax.add_patch(rect)
                rect_w = patches.Rectangle(
                    (zc * scale - 0.5, zr * scale - 0.5),
                    ZOOM_PATCHES * scale,
                    ZOOM_PATCHES * scale,
                    linewidth=0.7,
                    edgecolor="white",
                    linestyle="-",
                    facecolor="none",
                    alpha=0.8,
                    zorder=4,
                )
                ax.add_patch(rect_w)

    cax = fig.add_subplot(gs[n_rows, :])
    cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cb.set_ticks([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cb.set_label(
        "Centered Log-Conductance ℓ̃ₚ  (red = landscape barrier, blue = dispersal corridor  ·  shared scale [−3, +3])",
        fontsize=9.3,
        fontweight="bold",
        labelpad=4,
    )
    cb.ax.tick_params(labelsize=8.6)

    fig.text(
        0.055,
        0.08 / fig_h,
        "Coordinates and population markers omitted for privacy.  "
        "Dashed boxes mark the 12×12 coarse-cell (384×384 px at 30 m) zoom windows shown in wade_30m_zoom_vs_rga.png."
        if show_zoom_for
        else "Coordinates and population markers omitted for privacy.  All panels share identical color scale [−3, +3].",
        fontsize=7.8,
        color="#555555",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_stem.with_suffix('.png')}")


def _plot_zoom(bundles: list[dict], out_stem: Path) -> None:
    n_rows = len(bundles)
    fig = plt.figure(figsize=(15.4, 9.1), facecolor="white")
    fig.suptitle(
        "Sub-Patch Detail Zoom (~11.5 km × 11.5 km = 12×12 Coarse Cells = 384×384 Native 30 m Pixels)",
        fontsize=13.0,
        fontweight="bold",
        y=0.962,
        color="#1a1a1a",
    )

    gs = gridspec.GridSpec(
        n_rows + 1,
        3,
        figure=fig,
        height_ratios=[1.0, 1.0, 0.068],
        wspace=0.07,
        hspace=0.22,
        left=0.055,
        right=0.985,
        top=0.885,
        bottom=0.082,
    )

    cmap = plt.get_cmap("RdBu")
    norm = Normalize(vmin=VMIN, vmax=VMAX)

    col_headers = [
        "ResistanceGA2  (12×12 cells @ 960 m)",
        "AE + Hölder Pooling  (12×12 cells @ 960 m)",
        "AE + Hölder — Native 30 m  (384×384 pixels)",
    ]
    im_ref = None
    for ri, b in enumerate(bundles):
        reg = b["region"]
        zr, zc = b["zoom_rc"]
        rga_crop = b["rga_960"][zr : zr + ZOOM_PATCHES, zc : zc + ZOOM_PATCHES]
        c0_crop = b["c0_960"][zr : zr + ZOOM_PATCHES, zc : zc + ZOOM_PATCHES]
        f0_r, f0_c = zr * PATCH_SIZE, zc * PATCH_SIZE
        f1_r, f1_c = (zr + ZOOM_PATCHES) * PATCH_SIZE, (zc + ZOOM_PATCHES) * PATCH_SIZE
        fine_crop = b["eta_30m"][f0_r:f1_r, f0_c:f1_c]

        # Re-center display? Keep EXACT global region centering so colors match full-region figure!
        items = [
            (rga_crop, False, f"Geo 3-band · ΔNLL_emp = {b['rga_dnll_emp']:+.1f}  (1 cell = 960 m × 960 m)"),
            (c0_crop, False, f"Harmonic-like pooling α = {b['alpha']:+.2f} · ΔNLL_emp = {b['c0_dnll_emp']:+.1f}"),
            (fine_crop, True, f"1,024 pixels inside every 960 m cell  (subtle dashed grid = 960 m cells)"),
        ]

        for ci, (arr, is_fine, caption) in enumerate(items):
            ax = fig.add_subplot(gs[ri, ci])
            im_ref = ax.imshow(arr, cmap=cmap, norm=norm, interpolation="nearest", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])

            # Faint 960 m cell grid overlay on ALL 3 columns so 1:1,024 correspondence is instant
            for k in range(1, ZOOM_PATCHES):
                pos = (k * PATCH_SIZE if is_fine else k) - 0.5
                alpha_line = 0.28 if is_fine else 0.35
                ax.axhline(pos, color="black", linewidth=0.5, alpha=alpha_line, linestyle="--" if is_fine else "-")
                ax.axvline(pos, color="black", linewidth=0.5, alpha=alpha_line, linestyle="--" if is_fine else "-")

            for sp in ax.spines.values():
                sp.set_edgecolor("#1e8449" if ci == 2 else ("#c0392b" if ci == 0 else "#2471a3"))
                sp.set_linewidth(2.0 if ci == 2 else 1.4)

            if ri == 0:
                ax.set_title(
                    col_headers[ci],
                    fontsize=10.3,
                    fontweight="bold",
                    pad=9,
                    color="#145a32" if ci == 2 else ("#922b21" if ci == 0 else "#1b4f72"),
                )
            if ci == 0:
                ax.set_ylabel(
                    f"{reg}\n(11.5 × 11.5 km)",
                    fontsize=10.5,
                    fontweight="bold",
                    color="#1a1a1a",
                    labelpad=8,
                )
            ax.set_xlabel(caption, fontsize=8.0, color="#2c3e50", labelpad=4)

            # Simple privacy-safe scale bar (2 km) in bottom-left of 30 m panel
            if ci == 2:
                bar_px = 2000.0 / 30.0  # 66.7 px = 2 km
                x0, y0 = 14, ZOOM_PATCHES * PATCH_SIZE - 18
                ax.plot([x0, x0 + bar_px], [y0, y0], color="black", linewidth=3.2, solid_capstyle="butt")
                ax.plot([x0, x0 + bar_px], [y0, y0], color="white", linewidth=1.6, solid_capstyle="butt")
                ax.text(
                    x0 + bar_px / 2,
                    y0 - 7,
                    "2 km",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="black",
                    bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.8),
                )

    cax = fig.add_subplot(gs[n_rows, :])
    cb = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cb.set_ticks([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    cb.set_label(
        "Centered Log-Conductance ℓ̃ₚ  (identical global region centering & scale [−3, +3] as full-region maps)",
        fontsize=9.2,
        fontweight="bold",
        labelpad=4,
    )
    cb.ax.tick_params(labelsize=8.6)

    fig.text(
        0.055,
        0.012,
        "Coordinates omitted for privacy.  Narrow 30 m ridges/gorges (red) visible at native resolution pull the Hölder-pooled 960 m cell conductance down (α = −0.68), "
        "whereas Geo / ResistanceGA2 sees only patch-averaged elevation and forest cover.",
        fontsize=7.7,
        color="#555555",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(out_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_stem.with_suffix('.png')}")


def main() -> None:
    c0_raw = pd.read_csv(C0_DIR / "all_populations_raw.csv")
    c0_pp = pd.read_csv(C0_DIR / "pair_predictions.csv")
    c0_stab = pd.read_csv(C0_DIR / "conductance_grid_stability.csv")
    emp_raw = pd.read_csv(EMP_RAW)
    rga_preg = pd.read_csv(RGA_PER_REG)

    bundles = {}
    for reg in ["GSMNP", "CWMA", "PCSF", "ORR", "RRG"]:
        bundles[reg] = _load_region_bundle(reg, c0_raw, c0_pp, c0_stab, emp_raw, rga_preg)

    _plot_full_regions(
        [bundles["GSMNP"], bundles["CWMA"], bundles["PCSF"]],
        "Wade Salamanders: Best AE + Hölder Pooling (Native 30 m) vs ResistanceGA2 (960 m) — Top 3 Regions",
        OUT_DIR / "wade_30m_holder_vs_rga_top3",
        show_zoom_for={"GSMNP", "PCSF"},
    )
    _plot_zoom(
        [bundles["GSMNP"], bundles["PCSF"]],
        OUT_DIR / "wade_30m_zoom_vs_rga",
    )
    _plot_full_regions(
        [bundles["ORR"], bundles["RRG"]],
        "Wade Salamanders: Best AE + Hölder Pooling (Native 30 m) vs ResistanceGA2 (960 m) — ORR & RRG",
        OUT_DIR / "wade_30m_holder_vs_rga_orr_rrg",
        show_zoom_for=set(),
    )


if __name__ == "__main__":
    main()
