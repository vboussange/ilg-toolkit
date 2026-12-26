"""Generate the joint (ICC_raw, Mean ΔNLL) diagnostic figure with a 2x2 grid
of real representative conductance maps illustrating each quadrant.

Outputs:
    results/presentation_export/icc_vs_dnll_diagnostic_maps.png
    results/presentation_export/icc_vs_dnll_diagnostic_maps.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
METRICS_CSV = REPO_ROOT / "obsoleted/results/ecological_analysis/icc_dnll_vs_traditional_metrics.csv"
OUT_DIR = REPO_ROOT / "results/presentation_export"
OUT_PNG = OUT_DIR / "icc_vs_dnll_diagnostic_maps.png"
OUT_PDF = OUT_DIR / "icc_vs_dnll_diagnostic_maps.pdf"

Y_MIN, Y_MAX = -8.8, 6.8
CLIP_MIN, CLIP_MAX = -8.5, 6.5
COND_VMIN, COND_VMAX = -2.5, 2.5
SD_VMIN, SD_VMAX = 0.0, 1.0

# Exclude the discarded Wade AE pooled sigma=7.0 run
EXCLUDED_MODELS = {"LL AE Pooled (σ=7.0)"}

REPRESENTATIVES = [
    {
        "id": "B1",
        "grid_pos": (0, 0),  # Top-Left: Low ICC, ΔNLL > 0
        "dataset": "Antunes",
        "region": "D_Lv",
        "model": "ResistanceGA2",
        "display_model": "ResistanceGA2",
        "npz": REPO_ROOT / "results/resistancega_lopo/antunes/conductance_grids/D_Lv.npz",
        "color": "#c0392b",
        "bg": "#fdf2f2",
        "quad_label": "Low ICC, ΔNLL > 0  (Unstable)",
        "callout_xy": (0.28, 4.9),
        "callout_text": (
            "B1 · Unstable / Fold Disagreement\n"
            "ResistanceGA2 · D_Lv  (ICC=0.64, ΔNLL=+204.3*)\n"
            "High fold SD (0.53); min fold r = -0.04"
        ),
    },
    {
        "id": "B2",
        "grid_pos": (0, 1),  # Top-Right: High ICC, ΔNLL > 0
        "dataset": "Wade",
        "region": "CWMA",
        "model": "LL AE Pooled (σ=3.0)",
        "display_model": "LL AE Pooled (σ=3.0)",
        "npz": REPO_ROOT / "results/orig_LL/wade_ll_ae_pooled_sd3.0/conductance_grids/CWMA.npz",
        "color": "#d35400",
        "bg": "#fef6ee",
        "quad_label": "High ICC, ΔNLL > 0  (Miscalibrated)",
        "callout_xy": (0.48, 2.3),
        "callout_text": (
            "B2 · Stable but Over-Contrasted\n"
            "LL AE Pooled · CWMA  (ICC=0.96, r=0.83)\n"
            "Consistent map, yet ΔNLL=+40.8"
        ),
    },
    {
        "id": "B3",
        "grid_pos": (1, 0),  # Bottom-Left: Low ICC, ΔNLL < 0
        "dataset": "Antunes",
        "region": "S_Lm",
        "model": "ResNet9 AE [5-fold]",
        "display_model": "ResNet9 AE (5-fold)",
        "npz": REPO_ROOT / "results/ResNet/antunes_resnet_ae_ms3_rsd0.02_hsd0.004/conductance_grids/S_Lm.npz",
        "color": "#7d3c98",
        "bg": "#f7f1fa",
        "quad_label": "Low ICC, ΔNLL < 0  (Flat / Empty Grid)",
        "callout_xy": (0.04, -6.9),
        "callout_text": (
            "B3 · Collapsed Flat Grid\n"
            "ResNet9 AE · S_Lm  (ICC=0.21, r=0.82)\n"
            "V_grid=0.0003, ΔNLL=-45.9"
        ),
    },
    {
        "id": "B4",
        "grid_pos": (1, 1),  # Bottom-Right: High ICC, ΔNLL < 0
        "dataset": "Wade",
        "region": "GSMNP",
        "model": "LL AE Pooled (σ=3.0)",
        "display_model": "LL AE Pooled (σ=3.0)",
        "npz": REPO_ROOT / "results/orig_LL/wade_ll_ae_pooled_sd3.0/conductance_grids/GSMNP.npz",
        "color": "#1e8449",
        "bg": "#eef8f2",
        "quad_label": "High ICC, ΔNLL < 0  (Reliable & Predictive)",
        "callout_xy": (0.45, -7.8),
        "callout_text": (
            "B4 · Reliable & Predictive\n"
            "LL AE Pooled · GSMNP  (ICC=0.97, r=0.78)\n"
            "Low fold SD (0.24), ΔNLL=-99.9"
        ),
    },
]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(METRICS_CSV)
    df = df[~df["model"].isin(EXCLUDED_MODELS)].copy()
    df["Mean_dNLL_clip"] = df["Mean_dNLL"].clip(CLIP_MIN, CLIP_MAX)
    df["is_clipped"] = (df["Mean_dNLL"] < CLIP_MIN) | (df["Mean_dNLL"] > CLIP_MAX)
    return df


def find_rep_row(df: pd.DataFrame, rep: dict) -> pd.Series:
    sub = df[
        (df["dataset"] == rep["dataset"])
        & (df["region"] == rep["region"])
        & (df["model"] == rep["model"])
    ]
    if len(sub) != 1:
        raise ValueError(
            f"Expected 1 row for {rep['id']} ({rep['dataset']}, {rep['region']}, {rep['model']}), "
            f"got {len(sub)}"
        )
    return sub.iloc[0]


def make_figure() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.9,
        }
    )

    df = load_data()

    fig = plt.figure(figsize=(16.8, 8.2), facecolor="white")
    # Clean vertical gap between title and Panel A / B headers
    fig.suptitle(
        "Joint Validation via (ICC_raw + Out-of-Sample ΔNLL): Representative Conductance Maps for Every Quadrant",
        fontsize=13.5,
        fontweight="bold",
        y=0.962,
        color="#1a1a1a",
    )

    outer = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.02, 1.18],
        wspace=0.13,
        left=0.055,
        right=0.985,
        top=0.84,
        bottom=0.095,
    )

    # ------------------------------------------------------------------
    # PANEL A: Scatter (ICC_raw vs clipped Mean ΔNLL) + Pearson r colorbar
    # ------------------------------------------------------------------
    left_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0], width_ratios=[1.0, 0.038], wspace=0.045
    )
    ax_sc = fig.add_subplot(left_gs[0])
    cax_r = fig.add_subplot(left_gs[1])

    # Quadrant background tinting (subtle, with stronger green in reliable zone)
    ax_sc.axvspan(0.90, 1.03, ymin=0.0, ymax=(0.0 - Y_MIN) / (Y_MAX - Y_MIN),
                  color="#d9f2e1", alpha=0.65, zorder=0)
    ax_sc.axvspan(0.0, 0.90, ymin=(0.0 - Y_MIN) / (Y_MAX - Y_MIN), ymax=1.0,
                  color="#fbeaea", alpha=0.22, zorder=0)
    ax_sc.axvspan(0.90, 1.03, ymin=(0.0 - Y_MIN) / (Y_MAX - Y_MIN), ymax=1.0,
                  color="#fdf0e2", alpha=0.30, zorder=0)
    ax_sc.axvspan(0.0, 0.90, ymin=0.0, ymax=(0.0 - Y_MIN) / (Y_MAX - Y_MIN),
                  color="#f3ecf7", alpha=0.30, zorder=0)

    # Threshold lines
    ax_sc.axvline(0.90, color="#1e8449", linestyle="--", linewidth=1.35, zorder=1)
    ax_sc.axhline(0.0, color="#2c3e50", linestyle="--", linewidth=1.2, zorder=1)

    # Subtle grid
    ax_sc.grid(True, linestyle=":", linewidth=0.6, color="#cccccc", zorder=0)

    r_norm = Normalize(vmin=0.25, vmax=0.88)
    cmap_r = plt.get_cmap("viridis")

    rga_df = df[df["model"] == "ResistanceGA2"]
    ilg_df = df[df["model"] != "ResistanceGA2"]

    sc = ax_sc.scatter(
        ilg_df["ICC_raw"],
        ilg_df["Mean_dNLL_clip"],
        c=ilg_df["Pearson_r"],
        cmap=cmap_r,
        norm=r_norm,
        s=58,
        marker="o",
        edgecolors="#222222",
        linewidths=0.65,
        alpha=0.92,
        zorder=3,
    )
    ax_sc.scatter(
        rga_df["ICC_raw"],
        rga_df["Mean_dNLL_clip"],
        c=rga_df["Pearson_r"],
        cmap=cmap_r,
        norm=r_norm,
        s=58,
        marker="s",
        edgecolors="#222222",
        linewidths=0.7,
        alpha=0.95,
        zorder=3,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#222222",
            markeredgewidth=1.0,
            markersize=7.2,
            label="ResistanceGA2",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="white",
            markeredgecolor="#222222",
            markeredgewidth=1.0,
            markersize=7.2,
            label="ilg-toolkit (LL / ResNet9)",
        ),
    ]
    ax_sc.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        edgecolor="#bbbbbb",
        framealpha=0.94,
        borderpad=0.45,
        handletextpad=0.5,
    )

    # Colorbar for Pearson r
    cb_r = fig.colorbar(sc, cax=cax_r)
    cb_r.set_label("Within-Region Pearson r  (Traditional Metric)", fontsize=9.8, fontweight="bold", labelpad=8)
    cb_r.ax.tick_params(labelsize=8.8)

    # Reliable corner tag (placed cleanly out of the way of points)
    ax_sc.text(
        0.965,
        -0.45,
        "RELIABLE\nICC ≥ 0.90\n& ΔNLL < 0",
        ha="center",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color="#145a32",
        alpha=0.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#d9f2e1", edgecolor="#1e8449", linewidth=0.7, alpha=0.85),
        zorder=4,
    )

    # Highlight the 4 representative points with rings, badges, and clean callouts
    rep_rows = {}
    for rep in REPRESENTATIVES:
        row = find_rep_row(df, rep)
        rep_rows[rep["id"]] = row
        x = float(row["ICC_raw"])
        y = float(row["Mean_dNLL_clip"])
        color = rep["color"]

        # Double highlight ring (match marker shape: square for ResistanceGA2)
        ring_marker = "s" if rep["model"] == "ResistanceGA2" else "o"
        ring_s_inner = 205 if ring_marker == "s" else 230
        ring_s_outer = 295 if ring_marker == "s" else 330
        ax_sc.scatter(
            [x],
            [y],
            s=ring_s_inner,
            marker=ring_marker,
            facecolors="none",
            edgecolors=color,
            linewidths=2.3,
            zorder=5,
        )
        ax_sc.scatter(
            [x],
            [y],
            s=ring_s_outer,
            marker=ring_marker,
            facecolors="none",
            edgecolors="white",
            linewidths=1.2,
            zorder=4,
        )

        # Callout box with arrow
        tx, ty = rep["callout_xy"]
        ax_sc.annotate(
            rep["callout_text"],
            xy=(x, y),
            xytext=(tx, ty),
            ha="left",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#1f1f1f",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=rep["bg"],
                edgecolor=color,
                linewidth=1.25,
                alpha=0.96,
            ),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.5,head_width=0.28",
                color=color,
                linewidth=1.4,
                shrinkA=3,
                shrinkB=9,
                connectionstyle="arc3,rad=0.06",
            ),
            zorder=6,
        )

        # Small crisp badge right beside the ring
        badge_dx, badge_dy = {
            "B1": (-0.048, -0.05),
            "B2": (-0.044, 0.56),
            "B3": (0.036, 0.54),
            "B4": (-0.054, 0.02),
        }[rep["id"]]
        ax_sc.text(
            x + badge_dx,
            y + badge_dy,
            rep["id"],
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", facecolor=color, edgecolor="white", linewidth=0.8),
            zorder=7,
        )

    ax_sc.set_xlim(-0.01, 1.03)
    ax_sc.set_ylim(Y_MIN, Y_MAX)
    ax_sc.set_xlabel("Inter-Fold Conductance Stability  ICC_raw", fontsize=10.5, fontweight="bold", labelpad=7)
    ax_sc.set_ylabel("Out-of-Sample Mean ΔNLL per Population  (clipped to [−8.5, +6.5])", fontsize=10.0, fontweight="bold", labelpad=7)
    ax_sc.set_title(
        "A. Joint (ICC_raw, ΔNLL) Space Colored by Traditional Pearson r\n"
        "(12 core suites · 84 region-model evaluations · □ ResistanceGA2, ○ ilg-toolkit)",
        fontsize=10.5,
        fontweight="bold",
        pad=14,
        color="#1a1a1a",
    )
    ax_sc.tick_params(labelsize=9.0)

    # Small footnote inside Panel A bottom-right? Wait: keep footnote below figure.

    # ------------------------------------------------------------------
    # PANEL B: 2x2 Grid of Real Representative Conductance Maps + Fold SD Inset
    # ------------------------------------------------------------------
    right_outer = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[1], height_ratios=[0.085, 1.0, 0.062], hspace=0.19
    )
    maps_gs = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=right_outer[1], wspace=0.11, hspace=0.36
    )

    # Panel B overall title aligned with Panel A title above the 2x2 grid
    right_bbox = right_outer[1].get_position(fig)
    fig.text(
        0.5 * (right_bbox.x0 + right_bbox.x1),
        0.880,
        "B. Representative Conductance Maps for Each Quadrant (Shared Scale)\n"
        "(Main: centered log-conductance ℓ̃ₚ · Corner inset: inter-fold SD)",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#1a1a1a",
    )

    cond_cmap = plt.get_cmap("RdBu")
    cond_norm = Normalize(vmin=COND_VMIN, vmax=COND_VMAX)
    sd_cmap = plt.get_cmap("YlOrRd")
    sd_norm = Normalize(vmin=SD_VMIN, vmax=SD_VMAX)

    im_cond_ref = None
    im_sd_ref = None

    for rep in REPRESENTATIVES:
        r_idx, c_idx = rep["grid_pos"]
        row = rep_rows[rep["id"]]
        z = np.load(rep["npz"], allow_pickle=True)
        mean_log = np.asarray(z["consensus_mean_log"], dtype=np.float64)
        sd_log = np.asarray(z["consensus_sd_log"], dtype=np.float64)
        rms_sd = float(np.sqrt(np.nanmean(sd_log**2)))

        ax_m = fig.add_subplot(maps_gs[r_idx, c_idx])
        im_cond_ref = ax_m.imshow(
            mean_log,
            cmap=cond_cmap,
            norm=cond_norm,
            interpolation="nearest",
            aspect="equal",
        )
        ax_m.set_xticks([])
        ax_m.set_yticks([])

        # Match border color to Panel A ring
        for spine in ax_m.spines.values():
            spine.set_edgecolor(rep["color"])
            spine.set_linewidth(2.4)

        # Two-line title above map
        ax_m.set_title(
            f"{rep['id']} · {rep['quad_label']}\n{rep['display_model']} · {rep['dataset']} {rep['region']}",
            fontsize=8.3,
            fontweight="bold",
            color=rep["color"],
            pad=5,
            linespacing=1.24,
        )

        # Corner inset showing inter-fold SD (bottom-right of map, fixed shared scale)
        inset = ax_m.inset_axes([0.66, 0.03, 0.31, 0.31])
        im_sd_ref = inset.imshow(
            sd_log,
            cmap=sd_cmap,
            norm=sd_norm,
            interpolation="nearest",
            aspect="equal",
        )
        inset.set_xticks([])
        inset.set_yticks([])
        for sp in inset.spines.values():
            sp.set_edgecolor("#1f1f1f")
            sp.set_linewidth(1.0)
        inset.text(
            0.5,
            1.06,
            "Fold SD",
            transform=inset.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color="#1f1f1f",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#444444", linewidth=0.5, alpha=0.92),
        )

        # Clean stats caption below each tile
        v_grid = float(row["V_cons"])
        v_str = f"{v_grid:.4f}" if v_grid < 0.01 else f"{v_grid:.2f}"
        stats_line = (
            f"ICC={row['ICC_raw']:.2f}  ·  Sum ΔNLL={row['Sum_dNLL']:+.1f}  ·  "
            f"r={row['Pearson_r']:.2f}\n"
            f"V_grid={v_str}  ·  RMS fold SD={rms_sd:.2f}"
        )
        ax_m.set_xlabel(
            stats_line,
            fontsize=7.6,
            color="#222222",
            labelpad=4.5,
            linespacing=1.22,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=rep["bg"],
                edgecolor=rep["color"],
                linewidth=0.75,
            ),
        )

    # Shared horizontal colorbars neatly below the 2x2 map grid
    cb_gs = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=right_outer[2], width_ratios=[1.55, 1.0], wspace=0.22
    )
    cax_cond = fig.add_subplot(cb_gs[0])
    cax_sd = fig.add_subplot(cb_gs[1])

    cb_cond = fig.colorbar(im_cond_ref, cax=cax_cond, orientation="horizontal")
    cb_cond.set_ticks([-2.5, -1.25, 0.0, 1.25, 2.5])
    cb_cond.set_label(
        "Centered Log-Conductance ℓ̃ₚ  (red = barrier, blue = corridor)",
        fontsize=8.4,
        fontweight="bold",
        labelpad=3,
    )
    cb_cond.ax.tick_params(labelsize=7.8)

    cb_sd = fig.colorbar(im_sd_ref, cax=cax_sd, orientation="horizontal")
    cb_sd.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cb_sd.set_label(
        "Inter-Fold SD  (corner insets)",
        fontsize=8.4,
        fontweight="bold",
        labelpad=3,
    )
    cb_sd.ax.tick_params(labelsize=7.8)

    # Subtle bottom footnote (no coordinates leaked, clarifies clipped marker)
    fig.text(
        0.055,
        0.015,
        "*D_Lv (ResistanceGA2) has Mean ΔNLL = +18.6 per pop (Sum ΔNLL = +204.3), clipped to +6.5 in Panel A.  "
        "Axes/coordinates omitted from maps for privacy; all maps share identical color scales for direct contrast comparison.",
        fontsize=7.6,
        color="#555555",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    fig.savefig(OUT_PDF, facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT_PNG}")
    print(f"Saved: {OUT_PDF}")


if __name__ == "__main__":
    make_figure()
