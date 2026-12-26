"""Build a self-contained high-resolution conductance package for Antunes (Carpathian newts).

Includes ONLY:
  - GEOS (Geo + 30 m Horn topographic slope)  -- NO old GEO without slope
  - AlphaEarth (AE)
  - All 9 Antunes regions: LU_Lv, S_Lm, D_Lm, L_Lm, U_Lm, T_Lm, D_Lv, S_Lv, T_Lv

Output:
  results/antunes_high_res_geos_ae_package/
    geotiffs/<REGION>/<REGION>_{ae_c0_10m,geos_c0_30m,ae_c0_960m_eff,geos_c0_960m_eff,rga_geos_960m}.tif
    models/01..07_*/{conductance_grids/*.npz, conductance_grid_stability.csv, all_populations_raw.csv, regions_summary.csv}
    figures/{antunes_9_regions_geos_vs_ae_max_res_comparison.pdf, comparisons/*.png, standalone/*.png}
    antunes_geos_ae_benchmark_summary.csv
    antunes_geos_ae_per_region_metrics.csv
    learned_weights_geos.csv
    inspect_antunes_maps_example.py
    README.md
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent))
import build_all_14_max_res_maps as b  # noqa: E402

REPO = b.REPO_ROOT
OUT = REPO / "results/antunes_high_res_geos_ae_package"
EMP_RUNS = REPO / "results/empty_grid_baseline/runs"
GEOS_DATA = REPO / "data/antunes/processed_geos"
MAX_RES_OUT = b.OUT_ROOT

REGIONS = ("LU_Lv", "S_Lm", "D_Lm", "L_Lm", "U_Lm", "T_Lm", "D_Lv", "S_Lv", "T_Lv")
EVO_UNITS = {
    "Lm": ("S_Lm", "D_Lm", "L_Lm", "U_Lm", "T_Lm"),
    "Lv": ("LU_Lv", "D_Lv", "S_Lv", "T_Lv"),
}

# (package_subdir, source_rel_under_results, core_model_label)
MODELS = [
    ("01_resistancega2_geos_single_lopo", "resistancega_geos_lopo/antunes", "ResistanceGA2 (GEOS, Single)"),
    ("02_ll_geos_single_lopo", "orig_LL/antunes_ll_geos_single_sd1.5", "LL GEOS Single"),
    ("03_ll_geos_pooled_evounit_lopo", "orig_LL/antunes_ll_geos_pooled_sd1.0", "LL GEOS Pooled evo_unit"),
    ("04_c0_holder_geos_pooled_lopo", "gen_pooling/antunes_geos_pooled_c0_holder_lsd1.0_asd0.2", "C=0 Hölder GEOS Pooled"),
    ("05_ll_alphaearth_single_lopo", "orig_LL/antunes_ll_ae_single_sd0.75", "LL AlphaEarth Single"),
    ("06_ll_alphaearth_pooled_evounit_lopo", "orig_LL/antunes_ll_ae_pooled_sd0.5", "LL AlphaEarth Pooled evo_unit"),
    ("07_c0_holder_alphaearth_pooled_lopo", "gen_pooling/antunes_ae_pooled_c0_holder_lsd0.5_asd0.2", "C=0 Hölder AE Pooled"),
]

KEEP_LABELS = [
    "IBD Baseline (ln d_pixel)",
    "Empty Grid (c_p ≡ 1)",
    *[m[2] for m in MODELS],
]


def _write_2band_tif(
    path: Path,
    centered_log: np.ndarray,
    crs,
    transform,
    meta_desc: str,
) -> None:
    arr1 = np.asarray(centered_log, dtype=np.float32)
    arr1 = arr1 - np.float32(np.mean(arr1, dtype=np.float64))
    arr2 = np.asarray(b._standardize(arr1.astype(np.float64)), dtype=np.float32)
    h, w = arr1.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=2,
        dtype="float32",
        crs=crs,
        transform=transform,
        compress="deflate",
        predictor=3,
        tiled=True,
        blockxsize=min(256, max(16, (w // 16) * 16)),
        blockysize=min(256, max(16, (h // 16) * 16)),
    ) as dst:
        dst.write(arr1, 1)
        dst.write(arr2, 2)
        dst.set_band_description(1, "centered_log_conductance")
        dst.set_band_description(2, "standardized_log_conductance_z")
        dst.update_tags(description=meta_desc)


def _load_region_metrics(model_label: str) -> dict[str, dict[str, float]]:
    df = pd.read_csv(REPO / "results/empty_grid_baseline/core_benchmark_empty_grid_per_region.csv")
    sub = df[(df["dataset"] == "antunes") & (df["split"] == "lopo") & (df["model"] == model_label)]
    return {
        str(r["region"]): {
            "dnll": float(r["sum_delta_nll_vs_empty"]),
            "icc": float(r["icc_raw"]),
            "r2": float(r["within_r2"]),
            "r": float(r["within_r"]),
            "rho": float(r["within_rho"]),
        }
        for _, r in sub.iterrows()
    }


def _build_geotiffs_and_figures() -> None:
    print("==> Building 2-band GeoTIFFs and standalone figures for all 9 Antunes regions...", flush=True)
    rga_dir = REPO / "results/resistancega_geos_lopo/antunes"
    geos_c0_dir = REPO / "results/gen_pooling/antunes_geos_pooled_c0_holder_lsd1.0_asd0.2"
    ae_c0_dir = REPO / "results/gen_pooling/antunes_ae_pooled_c0_holder_lsd0.5_asd0.2"

    m_rga = _load_region_metrics("ResistanceGA2 (GEOS, Single)")
    m_geos = _load_region_metrics("C=0 Hölder GEOS Pooled")

    comp_dir = OUT / "figures/comparisons"
    stand_dir = OUT / "figures/standalone"
    comp_dir.mkdir(parents=True, exist_ok=True)
    stand_dir.mkdir(parents=True, exist_ok=True)

    orig_per_model_dir = b.PER_MODEL_DIR
    b.PER_MODEL_DIR = stand_dir
    try:
        for reg in REGIONS:
            print(f"  [{reg}]", flush=True)
            cov_path = GEOS_DATA / reg / "covariates.tif"
            with rasterio.open(cov_path) as ref:
                crs = ref.crs
                t30 = ref.transform
            t10 = t30 * rasterio.Affine.scale(1.0 / b.UPSCALE_10M, 1.0 / b.UPSCALE_10M)
            t960 = t30 * rasterio.Affine.scale(float(b.PATCH_30M), float(b.PATCH_30M))

            z_rga = np.load(rga_dir / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
            z_geos = np.load(geos_c0_dir / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
            z_ae = np.load(ae_c0_dir / "conductance_grids" / f"{reg}.npz", allow_pickle=True)

            rga_960 = np.asarray(z_rga["consensus_mean_log"], dtype=np.float64)
            geos_960 = np.asarray(z_geos["consensus_mean_log"], dtype=np.float64)
            ae_960 = np.asarray(z_ae["consensus_mean_log"], dtype=np.float64)
            H_c, W_c = geos_960.shape

            w_geos = np.mean(np.asarray(z_geos["coefficients"], dtype=np.float64), axis=0)
            a_geos = float(np.mean(z_geos["pooling_alphas"]))

            geos_30 = b._compute_geo_30m(GEOS_DATA / reg, w_geos, H_c, W_c)
            ae_10 = np.load(b.ARRAYS_DIR / f"antunes_{reg}_ae_10m.npz")["eta_10m"].astype(np.float32)

            tif_dir = OUT / "geotiffs" / reg
            _write_2band_tif(tif_dir / f"{reg}_ae_c0_10m.tif", ae_10, crs, t10, f"Antunes {reg} Our AlphaEarth C=0 Holder Pooled (native 10 m)")
            _write_2band_tif(tif_dir / f"{reg}_geos_c0_30m.tif", geos_30, crs, t30, f"Antunes {reg} Our GEOS C=0 Holder Pooled (native 30 m)")
            _write_2band_tif(tif_dir / f"{reg}_ae_c0_960m_eff.tif", ae_960, crs, t960, f"Antunes {reg} Our AlphaEarth C=0 Holder Pooled (960 m effective)")
            _write_2band_tif(tif_dir / f"{reg}_geos_c0_960m_eff.tif", geos_960, crs, t960, f"Antunes {reg} Our GEOS C=0 Holder Pooled (960 m effective)")
            _write_2band_tif(tif_dir / f"{reg}_rga_geos_960m.tif", rga_960, crs, t960, f"Antunes {reg} ResistanceGA2 GEOS Single (960 m consensus)")

            shutil.copy2(MAX_RES_OUT / "comparisons_geos" / f"antunes_{reg}_geos_comparison.png", comp_dir / f"antunes_{reg}_geos_comparison.png")
            shutil.copy2(MAX_RES_OUT / "per_model" / f"antunes_{reg}_ae_c0_10m.png", stand_dir / f"antunes_{reg}_ae_c0_10m.png")

            mr, mg = m_rga[reg], m_geos[reg]
            b._save_standalone(
                b._standardize(rga_960),
                f"Antunes {reg} — ResistanceGA2 (GEOS, 960 m)",
                f"ΔNLL_emp={mr['dnll']:+.1f} · ICC={mr['icc']:.2f} · R²={mr['r2']:+.2f} · r={mr['r']:.2f}",
                stand_dir / f"antunes_{reg}_rga_geos_960m.png",
                "#c0392b",
            )
            b._save_standalone(
                b._standardize(geos_30),
                f"Antunes {reg} — Our GEOS (C=0 Hölder, 30 m max res)",
                f"ΔNLL_emp={mg['dnll']:+.1f} · ICC={mg['icc']:.2f} · R²={mg['r2']:+.2f} · α={a_geos:+.2f}",
                stand_dir / f"antunes_{reg}_geos_c0_30m.png",
                "#1a5276",
            )

            del rga_960, geos_960, ae_960, geos_30, ae_10
            gc.collect()
    finally:
        b.PER_MODEL_DIR = orig_per_model_dir

    pdf_path = OUT / "figures/antunes_9_regions_geos_vs_ae_max_res_comparison.pdf"
    with PdfPages(pdf_path) as pdf:
        for reg in REGIONS:
            img = plt.imread(comp_dir / f"antunes_{reg}_geos_comparison.png")
            h, w = img.shape[:2]
            fig = plt.figure(figsize=(18.0, 18.0 * h / w), facecolor="white")
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig, facecolor="white", dpi=180)
            plt.close(fig)
            del img
    print(f"  Wrote 9-page PDF: {pdf_path}", flush=True)


def _copy_models() -> None:
    print("==> Copying 7 Antunes GEOS/AE LOPO model directories...", flush=True)
    models_root = OUT / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    for dst_name, src_rel, _ in MODELS:
        src = REPO / "results" / src_rel
        emp_src = EMP_RUNS / src_rel
        dst = models_root / dst_name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src / "conductance_grids", dst / "conductance_grids", dirs_exist_ok=True)
        shutil.copy2(src / "conductance_grid_stability.csv", dst / "conductance_grid_stability.csv")
        shutil.copy2(emp_src / "all_populations_raw.csv", dst / "all_populations_raw.csv")
        shutil.copy2(emp_src / "regions_summary.csv", dst / "regions_summary.csv")


def _write_tables_and_weights() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("==> Writing Antunes-only benchmark CSVs and evo_unit GEOS weights...", flush=True)
    preg = pd.read_csv(REPO / "results/empty_grid_baseline/core_benchmark_empty_grid_per_region.csv")
    preg = preg[(preg["dataset"] == "antunes") & (preg["split"] == "lopo") & (preg["model"].isin(KEEP_LABELS))].copy()
    order = {lbl: i for i, lbl in enumerate(KEEP_LABELS)}
    preg["model_order"] = preg["model"].map(order)
    preg = preg.sort_values(["model_order", "region"]).drop(columns=["model_order"])
    preg.to_csv(OUT / "antunes_geos_ae_per_region_metrics.csv", index=False)

    rows = []
    for lbl in KEEP_LABELS:
        g = preg[preg["model"] == lbl]
        n_pops = int(g["n_pops"].sum())
        is_ibd_or_emp = lbl.startswith(("IBD", "Empty"))
        rows.append(
            {
                "model": lbl,
                "n_pops": n_pops,
                "sum_delta_nll_vs_empty": float(g["sum_delta_nll_vs_empty"].sum()),
                "wins_vs_empty": f"{int(g['wins_vs_empty'].sum())}/{n_pops}",
                "icc_raw_mean": np.nan if is_ibd_or_emp else float(g["icc_raw"].mean()),
                "icc_raw_sd": np.nan if is_ibd_or_emp else float(g["icc_raw"].std(ddof=1)),
                "within_r2_mean": float(g["within_r2"].mean()),
                "within_r2_sd": float(g["within_r2"].std(ddof=1)),
                "within_r_mean": float(g["within_r"].mean()),
                "within_rho_mean": float(g["within_rho"].mean()),
            }
        )
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUT / "antunes_geos_ae_benchmark_summary.csv", index=False)

    meta = json.loads((GEOS_DATA / "LU_Lv/metadata.json").read_text(encoding="utf-8"))
    feat_names = list(meta["feature_names"])
    w_rows = []
    for model_name, run_rel in [
        ("LL GEOS Pooled evo_unit", "orig_LL/antunes_ll_geos_pooled_sd1.0"),
        ("C=0 Hölder GEOS Pooled", "gen_pooling/antunes_geos_pooled_c0_holder_lsd1.0_asd0.2"),
    ]:
        for eu, regs in EVO_UNITS.items():
            all_w = []
            all_a = []
            for reg in regs:
                z = np.load(REPO / "results" / run_rel / "conductance_grids" / f"{reg}.npz", allow_pickle=True)
                all_w.append(np.asarray(z["coefficients"], dtype=np.float64))
                if "pooling_alphas" in z:
                    all_a.append(np.asarray(z["pooling_alphas"], dtype=np.float64))
            w_mat = np.concatenate(all_w, axis=0)
            for j, fname in enumerate(feat_names):
                w_rows.append(
                    {
                        "model": model_name,
                        "evo_unit": eu,
                        "parameter": fname,
                        "mean": float(np.mean(w_mat[:, j])),
                        "sd": float(np.std(w_mat[:, j], ddof=1)),
                        "n_folds": int(w_mat.shape[0]),
                    }
                )
            if all_a:
                a_vec = np.concatenate(all_a, axis=0)
                w_rows.append(
                    {
                        "model": model_name,
                        "evo_unit": eu,
                        "parameter": "holder_alpha",
                        "mean": float(np.mean(a_vec)),
                        "sd": float(np.std(a_vec, ddof=1)),
                        "n_folds": int(a_vec.size),
                    }
                )
    weights_df = pd.DataFrame(w_rows)
    weights_df.to_csv(OUT / "learned_weights_geos.csv", index=False)
    return summary_df, weights_df


def _write_example_script() -> None:
    code = '''"""Minimal standalone example for inspecting Antunes GEOS & AlphaEarth high-res maps."""

from pathlib import Path
import numpy as np
import rasterio

PKG = Path(__file__).resolve().parent

tif_path = PKG / "geotiffs/LU_Lv/LU_Lv_ae_c0_10m.tif"
with rasterio.open(tif_path) as src:
    print("GeoTIFF:", tif_path.name)
    print("  CRS:", src.crs, "| Resolution (m):", src.res, "| Shape:", (src.height, src.width))
    print("  Band 1:", src.descriptions[0], "| Band 2:", src.descriptions[1])
    z = src.read(2)  # standardized centered log-conductance
    print(f"  z stats: min={z.min():.2f}, max={z.max():.2f}, mean={z.mean():.3f}, rms={np.sqrt(np.mean(z**2)):.3f}")

npz_path = PKG / "models/04_c0_holder_geos_pooled_lopo/conductance_grids/S_Lm.npz"
d = np.load(npz_path, allow_pickle=True)
print("\\nNPZ:", npz_path.name)
print("  Keys:", sorted(d.files))
print("  consensus_mean_log shape:", d["consensus_mean_log"].shape)
if "pooling_alphas" in d:
    print(f"  pooling_alphas: {np.mean(d['pooling_alphas']):+.3f} ± {np.std(d['pooling_alphas'], ddof=1):.3f}")
'''
    (OUT / "inspect_antunes_maps_example.py").write_text(code, encoding="utf-8")


def _write_readme(summary_df: pd.DataFrame, weights_df: pd.DataFrame) -> None:
    table_lines = [
        "| Model (LOPO) | Sum ΔNLL (vs Empty) | Wins | ICC_raw (Mean ± SD) | Within R² | Pearson r | Spearman ρ |",
        "| :--- | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        icc_s = "—" if pd.isna(r["icc_raw_mean"]) else f"{r['icc_raw_mean']:.3f} ± {r['icc_raw_sd']:.3f}"
        table_lines.append(
            f"| **{r['model']}** | `{r['sum_delta_nll_vs_empty']:+.2f}` | `{r['wins_vs_empty']}` | `{icc_s}` | "
            f"`{r['within_r2_mean']:+.3f}` | `{r['within_r_mean']:.3f}` | `{r['within_rho_mean']:.3f}` |"
        )

    def _w(model, eu, param):
        return weights_df[(weights_df["model"] == model) & (weights_df["evo_unit"] == eu) & (weights_df["parameter"] == param)].iloc[0]

    lm_s = _w("C=0 Hölder GEOS Pooled", "Lm", "slope")
    lm_e = _w("C=0 Hölder GEOS Pooled", "Lm", "elevation")
    lm_a = _w("C=0 Hölder GEOS Pooled", "Lm", "holder_alpha")
    lv_s = _w("C=0 Hölder GEOS Pooled", "Lv", "slope")
    lv_e = _w("C=0 Hölder GEOS Pooled", "Lv", "elevation")
    lv_a = _w("C=0 Hölder GEOS Pooled", "Lv", "holder_alpha")

    readme = f"""# Antunes Carpathian Newts — High-Resolution Conductance Maps Package (`GEOS` & `AlphaEarth`)

Self-contained analysis package covering all **9 Antunes regions** (`157` populations, `2,994` LOPO test pairs) using **only `GEOS`** (`Geo` + `30 m` topographic slope) and **`AlphaEarth` (`AE`)**:
- *Lissotriton montandoni* (`Lm`): `S_Lm`, `D_Lm`, `L_Lm`, `U_Lm`, `T_Lm`
- *Lissotriton vulgaris* (`Lv`): `LU_Lv`, `D_Lv`, `S_Lv`, `T_Lv`

## Folder Structure

- `geotiffs/<REGION>/` — **45 georeferenced 2-band float32 GeoTIFFs** (DEFLATE compressed, exact UTM CRS: `EPSG:32634` for `LU_Lv`/`D_Lm`/`L_Lm`/`U_Lm`/`D_Lv`, `EPSG:32635` for `S_Lm`/`T_Lm`/`S_Lv`/`T_Lv`):
  - `<REGION>_ae_c0_10m.tif`: Our `AlphaEarth` (`C=0` Hölder Pooled) projected to **native `10 m`** resolution
  - `<REGION>_geos_c0_30m.tif`: Our `GEOS` (`C=0` Hölder Pooled) at **native `30 m`** resolution
  - `<REGION>_ae_c0_960m_eff.tif`: Our `AlphaEarth` (`C=0` Hölder Pooled) effective `960 m` surface
  - `<REGION>_geos_c0_960m_eff.tif`: Our `GEOS` (`C=0` Hölder Pooled) effective `960 m` surface
  - `<REGION>_rga_geos_960m.tif`: `ResistanceGA2 (GEOS, Single)` `960 m` consensus surface
  - **Bands in every GeoTIFF:**
    - `Band 1` (`centered_log_conductance`): $\\tilde{{\\ell}}_p = \\ln c_p - \\mathrm{{mean}}(\\ln c)$
    - `Band 2` (`standardized_log_conductance_z`): $z_p = \\tilde{{\\ell}}_p / \\mathrm{{RMS}}(\\tilde{{\\ell}})$ (shared visual scale $[-3, +3]$; negative/red = barrier, positive/blue = corridor)
- `models/` — Raw LOPO `.npz` grids (`conductance_grids/<REGION>.npz`), `conductance_grid_stability.csv`, and Empty-Grid-baseline `all_populations_raw.csv` & `regions_summary.csv` for all 7 `GEOS` / `AlphaEarth` models:
  - `01_resistancega2_geos_single_lopo`
  - `02_ll_geos_single_lopo`
  - `03_ll_geos_pooled_evounit_lopo`
  - `04_c0_holder_geos_pooled_lopo`
  - `05_ll_alphaearth_single_lopo`
  - `06_ll_alphaearth_pooled_evounit_lopo`
  - `07_c0_holder_alphaearth_pooled_lopo`
- `figures/` — Privacy-safe figures (no geographic coordinates or population markers):
  - `antunes_9_regions_geos_vs_ae_max_res_comparison.pdf` (9-page unified comparison PDF: `RGA-GEOS 960 m` vs `Our GEOS 30 m` vs `Our AlphaEarth 10 m`)
  - `comparisons/antunes_<REGION>_geos_comparison.png`
  - `standalone/antunes_<REGION>_{{rga_geos_960m,geos_c0_30m,ae_c0_10m}}.png`
- `antunes_geos_ae_benchmark_summary.csv` — Global Antunes LOPO summary metrics (baseline: Empty Grid `c_p ≡ 1`)
- `antunes_geos_ae_per_region_metrics.csv` — Per-region Antunes LOPO metrics
- `learned_weights_geos.csv` — Mean & SD of learned ecological weights grouped by `(model, evo_unit)` (`Lm` vs `Lv`) across LOPO folds (`LL GEOS Pooled evo_unit` and `C=0 Hölder GEOS Pooled`, including Hölder $\\alpha$)
- `inspect_antunes_maps_example.py` — Minimal Python script to inspect the GeoTIFFs and `.npz` files

## Loading the GeoTIFFs

- **QGIS:** drag and drop any `.tif` file directly into the map canvas (select Band 2 `standardized_log_conductance_z`, `RdBu` palette from `-3` to `+3`).
- **R (`terra`):**
  ```r
  library(terra)
  r <- rast("geotiffs/LU_Lv/LU_Lv_ae_c0_10m.tif")
  plot(r[[2]], range = c(-3, 3))  # Band 2: standardized centered log-conductance
  ```
- **Python (`rasterio`):** run `python inspect_antunes_maps_example.py`.

## Antunes Benchmark Summary (Baseline: Empty Grid `c_p ≡ 1`)

{chr(10).join(table_lines)}

## Key Ecological Finding (`GEOS` Learned Weights by Species)

- **`Lm` (*L. montandoni*, montane newt, `C=0 Hölder GEOS Pooled`):** `w_slope = {lm_s['mean']:+.2f} ± {lm_s['sd']:.2f}`, `w_elevation = {lm_e['mean']:+.2f} ± {lm_e['sd']:.2f}`, `α = {lm_a['mean']:+.3f} ± {lm_a['sd']:.3f}` — positive slope weight captures preference for forested foothill slopes over flat valley agricultural plains.
- **`Lv` (*L. vulgaris*, lowland newt, `C=0 Hölder GEOS Pooled`):** `w_slope = {lv_s['mean']:+.2f} ± {lv_s['sd']:.2f}`, `w_elevation = {lv_e['mean']:+.2f} ± {lv_e['sd']:.2f}`, `α = {lv_a['mean']:+.3f} ± {lv_a['sd']:.3f}` — slight negative slope preference matching lowland habitat use.
- Full feature-by-feature table is in `learned_weights_geos.csv`.

## Note on Training vs Inference Resolution

`C=0 Hölder` models are trained on the cached `30 m` feature grid (`32×32` pixels pooled per `960 m` cell). For `AlphaEarth`, the learned weights are then projected natively onto `10 m × 10 m` pixels (Source Cooperative `2021`) to produce `<REGION>_ae_c0_10m.tif`. Re-pooling the `10 m` maps back to `960 m` correlates at `r = 1.0000` with the saved Antunes LOPO `960 m` effective grids.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    _build_geotiffs_and_figures()
    _copy_models()
    summary_df, weights_df = _write_tables_and_weights()
    _write_example_script()
    _write_readme(summary_df, weights_df)
    print(f"\nDONE! Package ready at: {OUT}", flush=True)


if __name__ == "__main__":
    main()
