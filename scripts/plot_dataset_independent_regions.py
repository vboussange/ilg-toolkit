"""Plot geographic dataset overview maps showing independent regional rasters.

Outputs under results/presentation_export/:
  - dataset_regions_wade_appalachians.{png,pdf}
  - dataset_regions_antunes_carpathians.{png,pdf}
  - dataset_regions_overview_combined.{png,pdf}

Shows ONLY the exact projected regional raster footprints (NO individual
population GPS markers).
"""

from __future__ import annotations

import io
import math
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from PIL import Image  # noqa: E402
from pyproj import Transformer  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "results/presentation_export"

T_4326_TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

BASEMAP_URLS = [
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
    "https://a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png",
    "https://tile.opentopomap.org/{z}/{x}/{y}.png",
]

WADE_COLORS = {
    "CWMA": "#1b4f72",
    "GSMNP": "#c0392b",
    "ORR": "#1e8449",
    "PCSF": "#7d3c98",
    "RRG": "#d35400",
}

WADE_REGIONS = ("CWMA", "GSMNP", "ORR", "PCSF", "RRG")
ANTUNES_REGIONS = ("D_Lm", "L_Lm", "S_Lm", "T_Lm", "U_Lm", "D_Lv", "LU_Lv", "S_Lv", "T_Lv")


def _deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0**zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _num2deg(xtile: float, ytile: float, zoom: int) -> tuple[float, float]:
    n = 2.0**zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg


def _fetch_basemap(lon_min: float, lon_max: float, lat_min: float, lat_max: float, zoom: int = 7, blend: float = 0.18):
    x0, y0 = _deg2num(lat_max, lon_min, zoom)
    x1, y1 = _deg2num(lat_min, lon_max, zoom)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1

    last_err = None
    for url_tpl in BASEMAP_URLS:
        try:
            canvas = Image.new("RGB", (nx * 256, ny * 256), (242, 242, 242))
            for ix, tx in enumerate(range(x0, x1 + 1)):
                for iy, ty in enumerate(range(y0, y1 + 1)):
                    url = url_tpl.format(z=zoom, x=tx, y=ty)
                    req = urllib.request.Request(url, headers={"User-Agent": "ilg-toolkit-research/1.0"})
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        tile = Image.open(io.BytesIO(resp.read())).convert("RGB")
                    canvas.paste(tile, (ix * 256, iy * 256))
            arr = np.asarray(canvas, dtype=np.float32)
            # Softly lighten basemap so region footprints & labels pop clearly
            arr = np.clip((1.0 - blend) * arr + blend * 255.0, 0, 255).astype(np.uint8)
            lat_top, lon_left = _num2deg(x0, y0, zoom)
            lat_bot, lon_right = _num2deg(x1 + 1, y1 + 1, zoom)
            xmin, ymin = T_4326_TO_3857.transform(lon_left, lat_bot)
            xmax, ymax = T_4326_TO_3857.transform(lon_right, lat_top)
            return arr, (xmin, xmax, ymin, ymax), url_tpl
        except Exception as exc:
            last_err = exc
            print(f"[warn] Basemap failed ({url_tpl.split('/')[2]}): {exc}")
    raise RuntimeError(f"All basemap tile servers failed; last error: {last_err}")


def _add_locator_minimap(ax, main_bounds, ctx_bm, ctx_ext, ctx_bounds, inset_rect=(0.67, 0.72, 0.31, 0.26)):
    lon_min, lon_max, lat_min, lat_max = main_bounds
    c_lon_min, c_lon_max, c_lat_min, c_lat_max = ctx_bounds

    iax = ax.inset_axes(list(inset_rect), zorder=15)
    iax.imshow(ctx_bm, extent=ctx_ext, aspect="equal", zorder=0)

    cxmin, cymin = T_4326_TO_3857.transform(c_lon_min, c_lat_min)
    cxmax, cymax = T_4326_TO_3857.transform(c_lon_max, c_lat_max)
    iax.set_xlim(cxmin, cxmax)
    iax.set_ylim(cymin, cymax)

    mx0, my0 = T_4326_TO_3857.transform(lon_min, lat_min)
    mx1, my1 = T_4326_TO_3857.transform(lon_max, lat_max)
    rect = mpatches.Rectangle(
        (mx0, my0),
        mx1 - mx0,
        my1 - my0,
        facecolor="#c0392b",
        edgecolor="#c0392b",
        alpha=0.22,
        linewidth=1.8,
        zorder=5,
    )
    rect_border = mpatches.Rectangle(
        (mx0, my0),
        mx1 - mx0,
        my1 - my0,
        facecolor="none",
        edgecolor="#c0392b",
        linewidth=1.8,
        zorder=6,
    )
    iax.add_patch(rect)
    iax.add_patch(rect_border)
    iax.set_xticks([])
    iax.set_yticks([])
    for sp in iax.spines.values():
        sp.set_edgecolor("#333333")
        sp.set_linewidth(1.1)


def _load_region_footprint(data_root: Path, reg: str) -> dict:
    cov = data_root / reg / "covariates.tif"
    pops_df = pd.read_csv(data_root / reg / "populations.csv")
    with rasterio.open(cov) as src:
        b = src.bounds
        t_to_3857 = Transformer.from_crs(src.crs, "EPSG:3857", always_xy=True)
        n_edge = 20
        xs = np.concatenate([
            np.linspace(b.left, b.right, n_edge),
            np.full(n_edge, b.right),
            np.linspace(b.right, b.left, n_edge),
            np.full(n_edge, b.left),
        ])
        ys = np.concatenate([
            np.full(n_edge, b.bottom),
            np.linspace(b.bottom, b.top, n_edge),
            np.full(n_edge, b.top),
            np.linspace(b.top, b.bottom, n_edge),
        ])
        mx, my = t_to_3857.transform(xs, ys)
        cx, cy = t_to_3857.transform(0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top))
        km_w = src.width * abs(src.transform.a) / 1000.0
        km_h = src.height * abs(src.transform.e) / 1000.0
    return {
        "region": reg,
        "n_pops": int(len(pops_df)),
        "km_w": km_w,
        "km_h": km_h,
        "mx": np.asarray(mx),
        "my": np.asarray(my),
        "cx": float(cx),
        "cy": float(cy),
    }


def _add_scale_bar_and_north(ax, lon_min, lon_max, lat_min, lat_max, bar_km=100.0):
    mid_lat = 0.5 * (lat_min + lat_max)
    # In EPSG:3857, scale factor = 1 / cos(lat)
    bar_m = (bar_km * 1000.0) / math.cos(math.radians(mid_lat))
    xmin, ymin = T_4326_TO_3857.transform(lon_min, lat_min)
    xmax, ymax = T_4326_TO_3857.transform(lon_max, lat_max)
    w, h = xmax - xmin, ymax - ymin

    # Scale bar bottom-left
    x0 = xmin + 0.045 * w
    y0 = ymin + 0.055 * h
    ax.plot([x0, x0 + bar_m], [y0, y0], color="#1a1a1a", linewidth=4.2, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0 + bar_m], [y0, y0], color="white", linewidth=2.0, solid_capstyle="butt", zorder=11)
    ax.text(
        x0 + 0.5 * bar_m,
        y0 + 0.018 * h,
        f"{int(bar_km)} km",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
        color="#1a1a1a",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
        zorder=12,
    )

    # North arrow bottom-right
    nx = xmax - 0.055 * w
    ny0 = ymin + 0.05 * h
    ny1 = ny0 + 0.075 * h
    ax.annotate(
        "",
        xy=(nx, ny1),
        xytext=(nx, ny0),
        arrowprops=dict(arrowstyle="-|>", color="#1a1a1a", lw=1.8, mutation_scale=13),
        zorder=12,
    )
    ax.text(
        nx,
        ny1 + 0.01 * h,
        "N",
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#1a1a1a",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75),
        zorder=12,
    )


def _set_latlon_ticks(ax, lon_ticks, lat_ticks, lon_min, lon_max, lat_min, lat_max):
    xmin, ymin = T_4326_TO_3857.transform(lon_min, lat_min)
    xmax, ymax = T_4326_TO_3857.transform(lon_max, lat_max)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    xticks = [T_4326_TO_3857.transform(lon, lat_min)[0] for lon in lon_ticks]
    yticks = [T_4326_TO_3857.transform(lon_min, lat)[1] for lat in lat_ticks]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{abs(l):.0f}°{'W' if l < 0 else 'E'}" for l in lon_ticks], fontsize=8.5, color="#333333")
    ax.set_yticklabels([f"{abs(l):.0f}°{'S' if l < 0 else 'N'}" for l in lat_ticks], fontsize=8.5, color="#333333")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#666666", alpha=0.35, zorder=2)


def _plot_wade_panel(ax, bm_arr, bm_ext, ctx_bm, ctx_ext, ctx_bounds, footprints: list[dict], title: str):
    lon_min, lon_max, lat_min, lat_max = -86.6, -82.0, 34.3, 38.6
    ax.imshow(bm_arr, extent=bm_ext, aspect="equal", zorder=0)

    # Carefully chosen non-overlapping label positions in (lon, lat)
    label_pos = {
        "RRG": (-84.65, 37.82, "right"),
        "CWMA": (-85.08, 36.70, "right"),
        "ORR": (-83.92, 36.72, "left"),
        "GSMNP": (-82.22, 35.22, "right"),
        "PCSF": (-84.72, 34.72, "left"),
    }

    for fp in footprints:
        reg = fp["region"]
        col = WADE_COLORS[reg]
        ax.fill(fp["mx"], fp["my"], facecolor=col, alpha=0.28, edgecolor="none", zorder=4)
        ax.plot(fp["mx"], fp["my"], color=col, linewidth=2.2, solid_joinstyle="round", zorder=5)

        lon_l, lat_l, ha = label_pos[reg]
        lx, ly = T_4326_TO_3857.transform(lon_l, lat_l)
        # Anchor line to nearest corner/side midpoint of region
        if reg == "CWMA":
            ax_x, ax_y = fp["cx"], fp["my"].max()
        elif reg == "ORR":
            ax_x, ax_y = fp["mx"].max(), fp["my"].max()
        elif reg == "GSMNP":
            ax_x, ax_y = fp["mx"].max(), fp["my"].min()
        elif reg == "PCSF":
            ax_x, ax_y = fp["mx"].max(), fp["my"].min()
        else:
            ax_x, ax_y = fp["mx"].min(), fp["cy"]

        txt = f"{reg}\n{fp['n_pops']} pops · {fp['km_w']:.0f}×{fp['km_h']:.0f} km"
        ax.annotate(
            txt,
            xy=(ax_x, ax_y),
            xytext=(lx, ly),
            ha=ha,
            va="center",
            fontsize=8.3,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=col, linewidth=1.4, alpha=0.93),
            arrowprops=dict(arrowstyle="-", color=col, linewidth=1.3, shrinkA=2, shrinkB=1),
            zorder=9,
        )

    _set_latlon_ticks(ax, [-86, -85, -84, -83, -82], [35, 36, 37, 38], lon_min, lon_max, lat_min, lat_max)
    _add_scale_bar_and_north(ax, lon_min, lon_max, lat_min, lat_max, bar_km=100)
    _add_locator_minimap(ax, (lon_min, lon_max, lat_min, lat_max), ctx_bm, ctx_ext, ctx_bounds, inset_rect=(0.715, 0.735, 0.265, 0.245))
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10, color="#1a1a1a")
    for sp in ax.spines.values():
        sp.set_edgecolor("#444444")
        sp.set_linewidth(1.1)


def _plot_antunes_panel(ax, bm_arr, bm_ext, ctx_bm, ctx_ext, ctx_bounds, footprints: list[dict], title: str):
    lon_min, lon_max, lat_min, lat_max = 21.6, 28.4, 45.9, 50.2
    ax.imshow(bm_arr, extent=bm_ext, aspect="equal", zorder=0)

    col_lm = "#1f5fa0"
    col_lv = "#d95f02"

    # Lm labels placed North/West; Lv labels placed South/East to prevent any overlap
    label_cfg = {
        "D_Lm": (22.58, 49.45, "right", "min", "mid"),
        "D_Lv": (24.08, 49.55, "left", "max", "mid"),
        "L_Lm": (22.72, 48.66, "right", "min", "max"),
        "U_Lm": (24.30, 48.62, "left", "max", "max"),
        "LU_Lv": (22.72, 47.72, "right", "min", "min"),
        "S_Lm": (25.10, 48.10, "center", "mid", "max"),
        "S_Lv": (26.82, 47.82, "left", "max", "max"),
        "T_Lm": (25.70, 46.30, "right", "min", "min"),
        "T_Lv": (27.32, 47.12, "left", "max", "max"),
    }

    for fp in footprints:
        reg = fp["region"]
        is_lm = reg.endswith("_Lm")
        col = col_lm if is_lm else col_lv
        ls = "-" if is_lm else "--"
        ax.fill(fp["mx"], fp["my"], facecolor=col, alpha=0.25 if is_lm else 0.20, edgecolor="none", zorder=4 if is_lm else 5)
        ax.plot(fp["mx"], fp["my"], color=col, linewidth=2.0, linestyle=ls, solid_joinstyle="round", zorder=6 if is_lm else 7)

        lon_l, lat_l, ha, ax_mode, ay_mode = label_cfg[reg]
        lx, ly = T_4326_TO_3857.transform(lon_l, lat_l)
        ax_x = {"min": fp["mx"].min(), "max": fp["mx"].max(), "mid": fp["cx"]}[ax_mode]
        ax_y = {"min": fp["my"].min(), "max": fp["my"].max(), "mid": fp["cy"]}[ay_mode]

        txt = f"{reg} ({fp['n_pops']})\n{fp['km_w']:.0f}×{fp['km_h']:.0f} km"
        ax.annotate(
            txt,
            xy=(ax_x, ax_y),
            xytext=(lx, ly),
            ha=ha,
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=col, linewidth=1.3, alpha=0.93),
            arrowprops=dict(arrowstyle="-", color=col, linewidth=1.2, linestyle=ls, shrinkA=2, shrinkB=1),
            zorder=9,
        )

    lm_pops = sum(f["n_pops"] for f in footprints if f["region"].endswith("_Lm"))
    lv_pops = sum(f["n_pops"] for f in footprints if f["region"].endswith("_Lv"))
    legend_handles = [
        mpatches.Patch(facecolor=col_lm, edgecolor=col_lm, alpha=0.35, linewidth=1.8, linestyle="-",
                       label=f"L. montandoni (Lm, 5 regions, {lm_pops} pops)"),
        mpatches.Patch(facecolor=col_lv, edgecolor=col_lv, alpha=0.30, linewidth=1.8, linestyle="--",
                       label=f"L. vulgaris (Lv, 4 regions, {lv_pops} pops)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.015, 0.13),
        frameon=True,
        facecolor="white",
        edgecolor="#888888",
        framealpha=0.92,
        fontsize=8.0,
    )

    _set_latlon_ticks(ax, [22, 23, 24, 25, 26, 27, 28], [46, 47, 48, 49, 50], lon_min, lon_max, lat_min, lat_max)
    _add_scale_bar_and_north(ax, lon_min, lon_max, lat_min, lat_max, bar_km=100)
    _add_locator_minimap(ax, (lon_min, lon_max, lat_min, lat_max), ctx_bm, ctx_ext, ctx_bounds, inset_rect=(0.715, 0.735, 0.265, 0.245))
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10, color="#1a1a1a")
    for sp in ax.spines.values():
        sp.set_edgecolor("#444444")
        sp.set_linewidth(1.1)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wade_fps = [_load_region_footprint(REPO / "data/wade2025/processed_geos", r) for r in WADE_REGIONS]
    ant_fps = [_load_region_footprint(REPO / "data/antunes/processed_geos", r) for r in ANTUNES_REGIONS]

    print("Fetching Wade basemap tiles (zoom 7)...", flush=True)
    wade_bm, wade_ext, wade_src = _fetch_basemap(-86.6, -82.0, 34.3, 38.6, zoom=7)
    print(f"  OK ({wade_src.split('/')[2]})", flush=True)

    print("Fetching Antunes basemap tiles (zoom 7)...", flush=True)
    ant_bm, ant_ext, ant_src = _fetch_basemap(21.6, 28.4, 45.9, 50.2, zoom=7)
    print(f"  OK ({ant_src.split('/')[2]})", flush=True)

    wade_ctx_bounds = (-105.0, -66.0, 24.0, 50.0)
    ant_ctx_bounds = (-5.0, 38.0, 36.0, 58.0)
    print("Fetching locator minimap tiles (zoom 3)...", flush=True)
    wade_ctx_bm, wade_ctx_ext, _ = _fetch_basemap(*wade_ctx_bounds, zoom=3, blend=0.12)
    ant_ctx_bm, ant_ctx_ext, _ = _fetch_basemap(*ant_ctx_bounds, zoom=3, blend=0.12)

    # 1. Standalone Wade
    fig, ax = plt.subplots(figsize=(9.5, 7.5), facecolor="white")
    _plot_wade_panel(
        ax, wade_bm, wade_ext, wade_ctx_bm, wade_ctx_ext, wade_ctx_bounds, wade_fps,
        "Wade Dataset — Southern/Central Appalachians (USA)\n5 independent regional rasters · 68 populations total",
    )
    fig.text(0.5, 0.012, "Basemap: Esri World Topo Map.", ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(OUT_DIR / "dataset_regions_wade_appalachians.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "dataset_regions_wade_appalachians.pdf", facecolor="white")
    plt.close(fig)

    # 2. Standalone Antunes
    fig, ax = plt.subplots(figsize=(10.0, 7.5), facecolor="white")
    _plot_antunes_panel(
        ax, ant_bm, ant_ext, ant_ctx_bm, ant_ctx_ext, ant_ctx_bounds, ant_fps,
        "Antunes Dataset — Carpathian Mountains (Central-Eastern Europe)\n9 independent regional rasters · 157 populations total",
    )
    fig.text(0.5, 0.012, "Basemap: Esri World Topo Map.", ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(OUT_DIR / "dataset_regions_antunes_carpathians.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "dataset_regions_antunes_carpathians.pdf", facecolor="white")
    plt.close(fig)

    # 3. Combined 2-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.9), facecolor="white")
    _plot_wade_panel(
        ax1, wade_bm, wade_ext, wade_ctx_bm, wade_ctx_ext, wade_ctx_bounds, wade_fps,
        "(A) Wade — Appalachians (5 independent regions, 68 pops)",
    )
    _plot_antunes_panel(
        ax2, ant_bm, ant_ext, ant_ctx_bm, ant_ctx_ext, ant_ctx_bounds, ant_fps,
        "(B) Antunes — Carpathians (9 independent regions, 157 pops)",
    )
    fig.text(0.5, 0.012, "Basemap: Esri World Topo Map.", ha="center", fontsize=7.8, color="#555555")
    fig.tight_layout(rect=(0, 0.025, 1, 1))
    fig.savefig(OUT_DIR / "dataset_regions_overview_combined.png", dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "dataset_regions_overview_combined.pdf", facecolor="white")
    plt.close(fig)

    print("DONE! Saved all 6 files under", OUT_DIR)


if __name__ == "__main__":
    main()
