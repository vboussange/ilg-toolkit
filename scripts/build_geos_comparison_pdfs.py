"""Two 14-region comparison PDFs (no coordinates / population dots):

1. all_14_regions_geos_max_res_comparison.pdf : ResistanceGA2-GEOS (960 m) | Our GEOS (960 m eff. + 30 m) | Our AlphaEarth (960 m eff. + 10 m)
2. all_14_regions_geo_vs_geos_comparison.pdf  : RGA-GEO | RGA-GEOS | Our GEO (30 m) | Our GEOS (30 m)

Metrics are read from results/empty_grid_baseline/core_benchmark_empty_grid_per_region.csv.
Cached 10 m AlphaEarth fields are read from max_res_maps/arrays_10m (no network).
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent))
import build_all_14_max_res_maps as b  # noqa: E402

REPO = b.REPO_ROOT
OUT = b.OUT_ROOT
VMIN, VMAX = b.VMIN, b.VMAX
P30, P10, ZC = b.PATCH_30M, b.PATCH_10M, b.ZOOM_COARSE

GEOS_DIRS = {
    "wade": REPO / "results/gen_pooling/wade_geos_pooled_c0_holder_lsd7.0_asd0.2",
    "antunes": REPO / "results/gen_pooling/antunes_geos_pooled_c0_holder_lsd1.0_asd0.2",
}
RGA_GEOS = {ds: REPO / f"results/resistancega_geos_lopo/{ds}" for ds in ("wade", "antunes")}
GEOS_DATA = {"wade": REPO / "data/wade2025/processed_geos", "antunes": REPO / "data/antunes/processed_geos"}

M_RGA_GEO = "ResistanceGA2 (Geo, Single)"
M_RGA_GEOS = "ResistanceGA2 (GEOS, Single)"
M_GEO = "C=0 Hölder Geo Pooled"
M_GEOS = "C=0 Hölder GEOS Pooled"
M_AE = "C=0 Hölder AE Pooled"


def _load_metrics() -> dict:
    df = pd.read_csv(REPO / "results/empty_grid_baseline/core_benchmark_empty_grid_per_region.csv")
    df = df[df["split"] == "lopo"]
    out = {}
    for _, r in df.iterrows():
        out[(r["dataset"], r["region"], r["model"])] = {
            "dnll": float(r["sum_delta_nll_vs_empty"]),
            "icc": float(r["icc_raw"]),
            "r2": float(r["within_r2"]),
            "r": float(r["within_r"]),
        }
    return out


def _txt(m: dict, alpha: float | None = None, ref: dict | None = None) -> str:
    s = f"ΔNLL_emp={m['dnll']:+.1f}"
    if ref is not None:
        s += f" ({m['dnll'] - ref['dnll']:+.1f})"
    s += f" · ICC={m['icc']:.2f}\nR²={m['r2']:+.2f} · r={m['r']:.2f}"
    if alpha is not None:
        s += f" · α={alpha:+.2f}"
    return s


def _draw_full(ax, arr, title, cap, col, scale, zr, zc, thick=False):
    step = max(1, max(arr.shape) // 1600)
    ap = arr[::step, ::step] if step > 1 else arr
    sp_ = scale / step
    im = ax.imshow(ap, cmap="RdBu", norm=Normalize(VMIN, VMAX), interpolation="nearest", aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(col)
        sp.set_linewidth(2.0 if thick else 1.3)
    ax.set_title(title, fontsize=9.4, fontweight="bold", color=col, pad=6)
    ax.set_xlabel(cap, fontsize=7.4, color="#222222", labelpad=4)
    for lw, ec, ls, z in ((2.0, "white", "-", 4), (1.3, "black", "--", 5)):
        ax.add_patch(
            patches.Rectangle(
                (zc * sp_ - 0.5, zr * sp_ - 0.5), ZC * sp_, ZC * sp_,
                linewidth=lw, edgecolor=ec, linestyle=ls, facecolor="none", zorder=z,
            )
        )
    return im


def _draw_zoom(ax, arr, title, cap, col, scale, zr, zc):
    ax.imshow(
        arr[zr * scale : (zr + ZC) * scale, zc * scale : (zc + ZC) * scale],
        cmap="RdBu", norm=Normalize(VMIN, VMAX), interpolation="nearest", aspect="equal",
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for k in range(1, ZC):
        pos = k * scale - 0.5
        a = 0.32 if scale > 1 else 0.45
        ls = "--" if scale > 1 else "-"
        ax.axhline(pos, color="black", linewidth=0.55, alpha=a, linestyle=ls)
        ax.axvline(pos, color="black", linewidth=0.55, alpha=a, linestyle=ls)
    for sp in ax.spines.values():
        sp.set_edgecolor(col)
        sp.set_linewidth(2.0)
    ax.set_title(title, fontsize=9.0, fontweight="bold", color=col, pad=6)
    ax.set_xlabel(cap, fontsize=7.6, color="#222222", labelpad=4)
    if scale > 1:
        mpp = 960.0 / scale
        bar = 1000.0 / mpp
        h, w = ZC * scale, ZC * scale
        x0, y0 = 0.04 * w, 0.94 * h
        ax.plot([x0, x0 + bar], [y0, y0], color="black", linewidth=3.4, solid_capstyle="butt")
        ax.plot([x0, x0 + bar], [y0, y0], color="white", linewidth=1.7, solid_capstyle="butt")
        ax.text(x0 + bar / 2, y0 - 0.025 * h, "1 km", ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82))


def _fig(suptitle, top_items, zoom_items, zr, zc, foot, figsize):
    n_top, n_bot = len(top_items), len(zoom_items)
    fig = plt.figure(figsize=figsize, facecolor="white")
    fig.suptitle(suptitle, fontsize=12.4, fontweight="bold", y=0.968, color="#1a1a1a")
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.0, 0.96, 0.055], hspace=0.23,
                              left=0.03, right=0.985, top=0.905, bottom=0.072)
    tg = gridspec.GridSpecFromSubplotSpec(1, n_top, subplot_spec=outer[0], wspace=0.06)
    bg = gridspec.GridSpecFromSubplotSpec(1, n_bot, subplot_spec=outer[1], wspace=0.08)
    im = None
    for i, (arr, t, c, col, sc, thick) in enumerate(top_items):
        im = _draw_full(fig.add_subplot(tg[0, i]), arr, t, c, col, sc, zr, zc, thick)
    for i, (arr, t, c, col, sc) in enumerate(zoom_items):
        _draw_zoom(fig.add_subplot(bg[0, i]), arr, t, c, col, sc, zr, zc)
    cb = fig.colorbar(im, cax=fig.add_subplot(outer[2]), orientation="horizontal")
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3])
    cb.set_label("Standardized centered log-conductance z  (red = barrier, blue = corridor  ·  shared scale [−3, +3])",
                 fontsize=9.2, fontweight="bold", labelpad=3)
    fig.text(0.03, 0.012, foot, fontsize=7.6, color="#555555")
    return fig


def main() -> None:
    met = _load_metrics()
    (OUT / "comparisons_geos").mkdir(parents=True, exist_ok=True)
    (OUT / "comparisons_geo_vs_geos").mkdir(parents=True, exist_ok=True)
    pdf1 = PdfPages(OUT / "all_14_regions_geos_max_res_comparison.pdf")
    pdf2 = PdfPages(OUT / "all_14_regions_geo_vs_geos_comparison.pdf")
    foot = "Coordinates and population dots omitted for privacy. Faint dashed grid on zoomed panels marks 960 m coarse-cell boundaries."
    km = ZC * 0.96
    try:
        for ds in ("wade", "antunes"):
            cfg = b.MODEL_CONFIGS[ds]
            for reg in cfg["regions"]:
                print(f"[{ds}/{reg}]", flush=True)
                z_rga_geo = np.load(cfg["rga_dir"] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
                z_rga_geos = np.load(RGA_GEOS[ds] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
                z_geo = np.load(cfg["geo_c0_dir"] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
                z_geos = np.load(GEOS_DIRS[ds] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
                z_ae = np.load(cfg["ae_c0_dir"] / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
                rga_geo = b._standardize(np.asarray(z_rga_geo["consensus_mean_log"], dtype=np.float64))
                rga_geos = b._standardize(np.asarray(z_rga_geos["consensus_mean_log"], dtype=np.float64))
                geos_960 = b._standardize(np.asarray(z_geos["consensus_mean_log"], dtype=np.float64))
                ae_960 = b._standardize(np.asarray(z_ae["consensus_mean_log"], dtype=np.float64))
                H_c, W_c = rga_geo.shape
                w_geo = np.mean(np.asarray(z_geo["coefficients"], dtype=np.float64), axis=0)
                w_geos = np.mean(np.asarray(z_geos["coefficients"], dtype=np.float64), axis=0)
                a_geo = float(np.mean(z_geo["pooling_alphas"]))
                a_geos = float(np.mean(z_geos["pooling_alphas"]))
                a_ae = float(np.mean(z_ae["pooling_alphas"]))
                geo_30 = b._standardize(b._compute_geo_30m(cfg["geo_data"] / reg, w_geo, H_c, W_c))
                geos_30 = b._standardize(b._compute_geo_30m(GEOS_DATA[ds] / reg, w_geos, H_c, W_c))
                ae_10 = b._standardize(
                    np.load(b.ARRAYS_DIR / f"{ds}_{reg}_ae_10m.npz")["eta_10m"].astype(np.float32)
                )
                zr, zc = b._select_zoom_rc(geos_30, H_c, W_c, ZC)
                r_rga = float(np.corrcoef(rga_geo.ravel(), rga_geos.ravel())[0, 1])
                r_geo_geos = float(np.corrcoef(geo_30.ravel()[::7], geos_30.ravel()[::7])[0, 1])
                m = lambda name: met[(ds, reg, name)]  # noqa: E731

                # ---- PDF 1: RGA-GEOS (960 m) | Our GEOS (960 m eff, 30 m) | Our AlphaEarth (960 m eff, 10 m)
                top = [
                    (rga_geos, "ResistanceGA2\n(GEOS, 960 m)", _txt(m(M_RGA_GEOS)), "#c0392b", 1, False),
                    (geos_960, "Our GEOS\n(960 m effective)", _txt(m(M_GEOS), a_geos), "#2471a3", 1, False),
                    (geos_30, "Our GEOS\n(30 m max res)", f"{H_c*P30}×{W_c*P30} px\n(1,024× finer than 960 m)", "#1a5276", P30, True),
                    (ae_960, "Our AlphaEarth\n(960 m effective)", _txt(m(M_AE), a_ae), "#27ae60", 1, False),
                    (ae_10, "Our AlphaEarth\n(10 m native max res)", f"{H_c*P10}×{W_c*P10} px\n(9,216× finer than 960 m)", "#145a32", P10, True),
                ]
                zoom = [
                    (rga_geos, f"Zoom ({km:.1f}×{km:.1f} km) — ResistanceGA2 GEOS (5×5 @ 960 m)", "25 cells total", "#c0392b", 1),
                    (geos_30, f"Zoom ({km:.1f}×{km:.1f} km) — Our GEOS (160×160 @ 30 m)", "25,600 px (30 m resolution)", "#1a5276", P30),
                    (ae_10, f"Zoom ({km:.1f}×{km:.1f} km) — Our AlphaEarth (480×480 @ 10 m)", "230,400 px (native 10 m resolution!)", "#145a32", P10),
                ]
                fig = _fig(f"{ds.title()} · {reg}  ({H_c}×{W_c} coarse cells) — ResistanceGA2 (GEOS) vs Our GEOS (30 m) vs Our AlphaEarth (10 m)",
                           top, zoom, zr, zc, foot, figsize=(18.0, 9.6))
                fig.savefig(OUT / "comparisons_geos" / f"{ds}_{reg}_geos_comparison.png", dpi=160, facecolor="white")
                pdf1.savefig(fig, facecolor="white")
                plt.close(fig)

                # ---- PDF 2: RGA-GEO | RGA-GEOS | Our GEO 30 m | Our GEOS 30 m
                top = [
                    (rga_geo, "ResistanceGA2\n(GEO, 960 m)", _txt(m(M_RGA_GEO)), "#922b21", 1, False),
                    (rga_geos, "ResistanceGA2\n(GEOS, 960 m)", _txt(m(M_RGA_GEOS), ref=m(M_RGA_GEO)) + f"\nr(GEO,GEOS)={r_rga:.2f}", "#c0392b", 1, False),
                    (geo_30, "Our GEO\n(C=0 Hölder, 30 m)", _txt(m(M_GEO), a_geo), "#2471a3", P30, True),
                    (geos_30, "Our GEOS\n(C=0 Hölder, 30 m)", _txt(m(M_GEOS), a_geos, ref=m(M_GEO)) + f"\nr(GEO,GEOS)={r_geo_geos:.2f}", "#1a5276", P30, True),
                ]
                zoom = [
                    (rga_geo, f"Zoom ({km:.1f} km) — RGA GEO (5×5 @ 960 m)", "25 cells", "#922b21", 1),
                    (rga_geos, f"Zoom ({km:.1f} km) — RGA GEOS (5×5 @ 960 m)", "25 cells", "#c0392b", 1),
                    (geo_30, f"Zoom ({km:.1f} km) — Our GEO (160×160 @ 30 m)", "25,600 px", "#2471a3", P30),
                    (geos_30, f"Zoom ({km:.1f} km) — Our GEOS (160×160 @ 30 m)", "25,600 px", "#1a5276", P30),
                ]
                fig = _fig(f"{ds.title()} · {reg}  ({H_c}×{W_c} coarse cells) — GEO vs GEOS (GEO + 30 m slope): ResistanceGA2 and Our C=0 Hölder",
                           top, zoom, zr, zc, foot + "  Parenthetical Δ = change vs the same model with GEO.", figsize=(20.0, 9.6))
                fig.savefig(OUT / "comparisons_geo_vs_geos" / f"{ds}_{reg}_geo_vs_geos.png", dpi=160, facecolor="white")
                pdf2.savefig(fig, facecolor="white")
                plt.close(fig)

                del rga_geo, rga_geos, geos_960, ae_960, geo_30, geos_30, ae_10, top, zoom, fig
                gc.collect()
    finally:
        pdf1.close()
        pdf2.close()
    print("DONE")


if __name__ == "__main__":
    main()
