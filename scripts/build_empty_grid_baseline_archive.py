"""Build a complete, self-contained Empty-Grid-baseline archive across all runs.

Does NOT modify any original files in results/. Writes everything under:
    results/empty_grid_baseline/
        runs/<rel_path>/all_populations_raw.csv
        runs/<rel_path>/regions_summary.csv
        all_experiments_empty_grid_master.csv
        core_benchmark_empty_grid_per_region.csv
        icc_dnll_empty_grid_metrics.csv
        master_benchmark_tables_empty_grid.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_ROOT = RESULTS_DIR / "empty_grid_baseline"
RUNS_OUT = OUT_ROOT / "runs"
RGA_DIR = RESULTS_DIR / "resistancega_lopo"
CGRIDS_DIR = RESULTS_DIR / "orig_LL"
OLD_ICC_CSV = REPO_ROOT / "obsoleted/obsoleted/results/ecological_analysis/icc_dnll_vs_traditional_metrics.csv"


def _r2_r_rho(targets: np.ndarray, preds: np.ndarray) -> tuple[float, float, float]:
    denom = float(np.sum((targets - np.mean(targets)) ** 2))
    r2 = 1.0 - float(np.sum((targets - preds) ** 2)) / denom if denom > 0 else float("nan")
    if targets.size >= 2 and np.std(preds) > 0 and np.std(targets) > 0:
        r = float(np.corrcoef(targets, preds)[0, 1])
        rho = float(spearmanr(targets, preds).statistic)
    else:
        r, rho = float("nan"), float("nan")
    return r2, r, rho


def _stability_for_dir(run_dir: Path) -> tuple[dict[str, float], pd.DataFrame | None]:
    stab_p = run_dir / "conductance_grid_stability.csv"
    if not stab_p.is_file():
        return (
            {
                "v_cons": float("nan"),
                "icc_raw_mean": float("nan"),
                "icc_raw_sd": float("nan"),
                "icc_shape_mean": float("nan"),
            },
            None,
        )
    df = pd.read_csv(stab_p)
    icc_shapes = []
    min_fold_rs = []
    for _, srow in df.iterrows():
        reg = str(srow["region"])
        min_fold_rs.append(float(srow["min_pair_pearson"]) if "min_pair_pearson" in srow else float("nan"))
        npz_path = run_dir / "conductance_grids" / f"{reg}.npz"
        if npz_path.is_file():
            d = np.load(npz_path)
            cl = d["centered_log_conductance"]
            flat = cl.reshape(cl.shape[0], -1)
            sk = np.sqrt(np.mean(flat**2, axis=1, keepdims=True))
            msk = float(np.mean(sk))
            if msk > 1e-12:
                z = flat / np.maximum(sk, 1e-12)
                vf_z = float(np.mean(np.var(z, axis=0, ddof=1)))
                vc_z = float(np.mean(np.mean(z, axis=0) ** 2))
                icc_shapes.append(vc_z / (vc_z + vf_z) if (vc_z + vf_z) > 1e-18 else 0.0)
            else:
                icc_shapes.append(0.0)
        else:
            icc_shapes.append(float("nan"))
    df = df.copy()
    df["icc_shape"] = icc_shapes
    df["min_fold_r"] = min_fold_rs
    return (
        {
            "v_cons": float(df["v_space_consensus"].mean()),
            "icc_raw_mean": float(df["icc"].mean()),
            "icc_raw_sd": float(df["icc"].std(ddof=1)) if len(df) > 1 else 0.0,
            "icc_shape_mean": float(np.nanmean(icc_shapes)),
        },
        df,
    )


def _pair_metrics_for_dir(run_dir: Path, col: str = "pred_model") -> tuple[dict[str, float], pd.DataFrame | None]:
    pp = run_dir / "pair_predictions.csv"
    if not pp.is_file():
        return (
            {
                "within_r2_mean": float("nan"),
                "within_r2_sd": float("nan"),
                "within_r_mean": float("nan"),
                "within_r_sd": float("nan"),
                "within_rho_mean": float("nan"),
                "within_rho_sd": float("nan"),
            },
            None,
        )
    df = pd.read_csv(pp)
    rows = []
    for reg, g in df.groupby("region", sort=True):
        r2_v, r_v, rho_v = _r2_r_rho(
            g["target"].to_numpy(dtype=np.float64),
            g[col].to_numpy(dtype=np.float64),
        )
        rows.append({"region": str(reg), "within_r2": r2_v, "within_r": r_v, "within_rho": rho_v})
    rdf = pd.DataFrame(rows)
    return (
        {
            "within_r2_mean": float(rdf["within_r2"].mean()),
            "within_r2_sd": float(rdf["within_r2"].std(ddof=1)) if len(rdf) > 1 else 0.0,
            "within_r_mean": float(rdf["within_r"].mean()),
            "within_r_sd": float(rdf["within_r"].std(ddof=1)) if len(rdf) > 1 else 0.0,
            "within_rho_mean": float(rdf["within_rho"].mean()),
            "within_rho_sd": float(rdf["within_rho"].std(ddof=1)) if len(rdf) > 1 else 0.0,
        },
        rdf,
    )


def _rga_pair_metrics(dataset: str, rga_dir: Path = RGA_DIR) -> tuple[dict[str, float], pd.DataFrame]:
    recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((rga_dir / "tasks").glob("task_*.json"))
    ]
    sub = [r for r in recs if r["dataset"] == dataset]
    rows = []
    for reg in sorted({r["region"] for r in sub}):
        r_recs = [r for r in sub if r["region"] == reg]
        t = np.concatenate([np.asarray(r["targets_linear"], dtype=np.float64) for r in r_recs])
        p = np.concatenate([np.asarray(r["pred_rga_linear"], dtype=np.float64) for r in r_recs])
        r2_v, r_v, rho_v = _r2_r_rho(t, p)
        rows.append({"region": str(reg), "within_r2": r2_v, "within_r": r_v, "within_rho": rho_v})
    rdf = pd.DataFrame(rows)
    return (
        {
            "within_r2_mean": float(rdf["within_r2"].mean()),
            "within_r2_sd": float(rdf["within_r2"].std(ddof=1)) if len(rdf) > 1 else 0.0,
            "within_r_mean": float(rdf["within_r"].mean()),
            "within_r_sd": float(rdf["within_r"].std(ddof=1)) if len(rdf) > 1 else 0.0,
            "within_rho_mean": float(rdf["within_rho"].mean()),
            "within_rho_sd": float(rdf["within_rho"].std(ddof=1)) if len(rdf) > 1 else 0.0,
        },
        rdf,
    )


def _load_refs() -> dict[tuple[str, str], pd.DataFrame]:
    refs = {}
    for ds, sp in [("wade", "lopo"), ("wade", "5fold"), ("antunes", "lopo"), ("antunes", "5fold")]:
        d = pd.read_csv(CGRIDS_DIR / f"{ds}_empty_grid_{sp}" / "all_populations_raw.csv")
        refs[(ds, sp)] = d[["region", "held_out_pop", "ibd_test_nll", "empty_grid_test_nll"]].rename(
            columns={"ibd_test_nll": "ref_ibd_test_nll", "empty_grid_test_nll": "ref_empty_grid_test_nll"}
        )
    return refs


def _infer_dataset_split(
    rel: str, df: pd.DataFrame, wade_pops: set[str], ant_pops: set[str]
) -> tuple[str, str]:
    pops = set(df["held_out_pop"].astype(str))
    if "dataset" in df.columns and df["dataset"].notna().all():
        ds = str(df["dataset"].iloc[0]).lower()
    elif pops <= wade_pops or "wade" in rel.lower():
        ds = "wade"
    elif pops <= ant_pops or "antunes" in rel.lower():
        ds = "antunes"
    else:
        raise ValueError(f"Cannot infer dataset for {rel}")

    if "split" in df.columns and df["split"].notna().all():
        sp = str(df["split"].iloc[0]).lower()
    elif any(k in rel.lower() for k in ("5fold", "resnet_reg_sweep", "resnet_multispecies_sweep")):
        sp = "5fold"
    elif "fold" in df.columns and df["fold"].nunique() <= 5:
        sp = "5fold"
    else:
        sp = "lopo"
    return ds, sp


def _category(rel: str) -> str:
    return rel.split("/")[0] if "/" in rel else "legacy_single"


def _fmt(v: float, fmt_str: str) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return format(v, fmt_str)


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_OUT.mkdir(parents=True, exist_ok=True)

    refs = _load_refs()
    wade_pops = set(refs[("wade", "lopo")]["held_out_pop"].astype(str))
    ant_pops = set(refs[("antunes", "lopo")]["held_out_pop"].astype(str))

    master_rows = []
    processed = 0

    for raw_p in sorted(RESULTS_DIR.rglob("all_populations_raw.csv")):
        if "lin_IBD" in raw_p.parts or "collaborator" in str(raw_p) or "empty_grid_baseline" in raw_p.parts or "circuit_grid_study" in raw_p.parts or "random_grid" in raw_p.parts or "grid_res_scaling" in raw_p.parts:
            continue
        run_dir = raw_p.parent
        rel = str(run_dir.relative_to(RESULTS_DIR))
        df = pd.read_csv(raw_p)
        ds, sp = _infer_dataset_split(rel, df, wade_pops, ant_pops)
        ref = refs[(ds, sp)]

        # Merge safely without column collisions
        if "region" in df.columns and df["region"].notna().all():
            m = df.merge(ref, on=["region", "held_out_pop"], how="left")
        else:
            if "region" in df.columns:
                df = df.drop(columns=["region"])
            m = df.merge(ref, on="held_out_pop", how="left")

        if m["ref_empty_grid_test_nll"].isna().any():
            raise ValueError(f"Unmatched rows in {rel} ({ds}/{sp})")

        if "model_test_nll" in m.columns:
            model_nll = m["model_test_nll"].to_numpy(dtype=np.float64)
        elif "ll_test_nll" in m.columns:
            model_nll = m["ll_test_nll"].to_numpy(dtype=np.float64)
        else:
            raise ValueError(f"No model NLL column in {rel}")

        emp_nll = m["ref_empty_grid_test_nll"].to_numpy(dtype=np.float64)
        ibd_nll = m["ref_ibd_test_nll"].to_numpy(dtype=np.float64)
        dnll_emp = model_nll - emp_nll
        dnll_ibd = model_nll - ibd_nll

        # Build mirrored Empty-Grid-baseline per-population CSV
        out_df = m.copy()
        if "ibd_test_nll" in out_df.columns:
            out_df["orig_ibd_test_nll"] = out_df["ibd_test_nll"]
        if "delta_nll" in out_df.columns:
            out_df["orig_delta_nll_vs_ibd"] = out_df["delta_nll"]
        out_df["empty_grid_test_nll"] = emp_nll
        out_df["ibd_test_nll"] = ibd_nll
        out_df["model_test_nll"] = model_nll
        out_df["delta_nll_vs_empty"] = dnll_emp
        out_df["delta_nll_vs_ibd"] = dnll_ibd
        out_df["delta_nll"] = dnll_emp  # Primary baseline is now Empty Grid!
        out_df = out_df.drop(columns=["ref_ibd_test_nll", "ref_empty_grid_test_nll"])

        # Per-region aggregation against Empty Grid
        reg_rows = []
        for reg, g in out_df.groupby("region", sort=True):
            d_emp = g["delta_nll_vs_empty"].to_numpy(dtype=np.float64)
            d_ibd = g["delta_nll_vs_ibd"].to_numpy(dtype=np.float64)
            n_p = len(g)
            wins_emp = int((d_emp < 0).sum())
            wins_ibd = int((d_ibd < 0).sum())
            reg_rows.append(
                {
                    "dataset": ds,
                    "split": sp,
                    "run": rel,
                    "region": str(reg),
                    "n_populations": n_p,
                    "sum_empty_grid_nll": float(g["empty_grid_test_nll"].sum()),
                    "sum_ibd_nll": float(g["ibd_test_nll"].sum()),
                    "sum_model_nll": float(g["model_test_nll"].sum()),
                    "sum_delta_nll_vs_empty": float(d_emp.sum()),
                    "mean_delta_nll_vs_empty": float(d_emp.mean()),
                    "sd_delta_nll_vs_empty": float(d_emp.std(ddof=1)) if n_p > 1 else 0.0,
                    "median_delta_nll_vs_empty": float(np.median(d_emp)),
                    "q25_delta_nll_vs_empty": float(np.percentile(d_emp, 25)),
                    "q75_delta_nll_vs_empty": float(np.percentile(d_emp, 75)),
                    "wins_vs_empty": wins_emp,
                    "win_ratio_vs_empty": f"{wins_emp}/{n_p}",
                    "sum_delta_nll_vs_ibd": float(d_ibd.sum()),
                    "wins_vs_ibd": wins_ibd,
                }
            )
        reg_df = pd.DataFrame(reg_rows)

        # Save mirrored run files
        target_dir = RUNS_OUT / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(target_dir / "all_populations_raw.csv", index=False)
        reg_df.to_csv(target_dir / "regions_summary.csv", index=False)

        # Optional stability & within-region metrics
        stab_sum, _ = _stability_for_dir(run_dir)
        if rel.startswith(("resistancega_lopo/", "resistancega_geos_lopo/")):
            pm_sum, _ = _rga_pair_metrics(ds, RESULTS_DIR / rel.split("/", 1)[0])
        else:
            pm_sum, _ = _pair_metrics_for_dir(run_dir, "pred_model")

        n_pop = int(len(out_df))
        wins_emp_tot = int((dnll_emp < 0).sum())
        wins_ibd_tot = int((dnll_ibd < 0).sum())
        model_label = str(df["model"].iloc[0]) if "model" in df.columns and pd.notna(df["model"].iloc[0]) else "unknown"
        features_label = str(df["features"].iloc[0]) if "features" in df.columns and pd.notna(df["features"].iloc[0]) else "geo"
        pooling_label = str(df["pooling"].iloc[0]) if "pooling" in df.columns and pd.notna(df["pooling"].iloc[0]) else "single"

        master_rows.append(
            {
                "run": rel,
                "category": _category(rel),
                "dataset": ds,
                "split": sp,
                "model": model_label,
                "features": features_label,
                "pooling": pooling_label,
                "n_pops": n_pop,
                "sum_delta_nll_vs_empty": float(dnll_emp.sum()),
                "mean_delta_nll_vs_empty": float(dnll_emp.mean()),
                "median_delta_nll_vs_empty": float(np.median(dnll_emp)),
                "wins_vs_empty": wins_emp_tot,
                "win_ratio_vs_empty": f"{wins_emp_tot}/{n_pop}",
                "sum_delta_nll_vs_ibd": float(dnll_ibd.sum()),
                "wins_vs_ibd": wins_ibd_tot,
                **stab_sum,
                **pm_sum,
            }
        )
        processed += 1

    master_df = pd.DataFrame(master_rows).sort_values(
        ["dataset", "split", "category", "sum_delta_nll_vs_empty"]
    )
    master_df.to_csv(OUT_ROOT / "all_experiments_empty_grid_master.csv", index=False)
    print(f"Processed {processed} runs into {OUT_ROOT}")

    # ------------------------------------------------------------------
    # Build core benchmark per-region & Table 1A / 1B (Empty Grid = 0.00)
    # ------------------------------------------------------------------
    core_specs = [
        # Wade LOPO
        ("wade", "lopo", "IBD Baseline (ln d_pixel)", "orig_LL/wade_empty_grid_lopo", True, "orig_LL/wade_empty_grid_lopo", "< 1 min"),
        ("wade", "lopo", "Empty Grid (c_p ≡ 1)", "orig_LL/wade_empty_grid_lopo", False, "orig_LL/wade_empty_grid_lopo", "< 1 min"),
        ("wade", "lopo", "ResistanceGA2 (Geo, Single)", "resistancega_lopo/wade", False, "resistancega_lopo/wade", "47.1 h (753 core-h, Jed)"),
        ("wade", "lopo", "ResistanceGA2 (GEOS, Single)", "resistancega_geos_lopo/wade", False, "resistancega_geos_lopo/wade", "71.3 h (1,140 core-h, Jed)"),
        ("wade", "lopo", "LL Geo Single", "orig_LL/wade_ll_geo_single_sd3.0", False, "orig_LL/wade_ll_geo_single_sd3.0", "—*"),
        ("wade", "lopo", "LL Geo Pooled", "orig_LL/wade_ll_geo_pooled_sd7.0", False, "orig_LL/wade_ll_geo_pooled_sd7.0", "~1.45 h (Izar GPU)*"),
        ("wade", "lopo", "LL AlphaEarth Single", "orig_LL/wade_ll_ae_single_sd2.0", False, "orig_LL/wade_ll_ae_single_sd2.0", "12m 06s (Kuma L40S)*"),
        ("wade", "lopo", "LL AlphaEarth Pooled", "orig_LL/wade_ll_ae_pooled_sd3.0", False, "orig_LL/wade_ll_ae_pooled_sd3.0", "—*"),
        ("wade", "lopo", "C=0 Hölder Geo Pooled", "gen_pooling/wade_geo_pooled_c0_holder_lsd7.0_asd0.2", False, "gen_pooling/wade_geo_pooled_c0_holder_lsd7.0_asd0.2", "4h 31m (Kuma L40S)*"),
        ("wade", "lopo", "C=0 Hölder AE Pooled", "gen_pooling/wade_ae_pooled_c0_holder_lsd3.0_asd0.2", False, "gen_pooling/wade_ae_pooled_c0_holder_lsd3.0_asd0.2", "5h 04m (Kuma L40S)*"),
        ("wade", "lopo", "MicroCNN v2 C=4 Geo Pooled", "Micro-CNN/wade_geo_pooled_c4_stab_lsd7.0_csd0.06_dsd0.08_asd0.2", False, "Micro-CNN/wade_geo_pooled_c4_stab_lsd7.0_csd0.06_dsd0.08_asd0.2", "6h 27m (Kuma L40S)*"),
        ("wade", "lopo", "MicroCNN v2 C=4 AE Pooled", "Micro-CNN/wade_ae_pooled_c4_stab_lsd3.0_csd0.06_dsd0.08_asd0.2", False, "Micro-CNN/wade_ae_pooled_c4_stab_lsd3.0_csd0.06_dsd0.08_asd0.2", "7h 03m (Kuma L40S)*"),
        ("wade", "lopo", "LL GEOS Single", "orig_LL/wade_ll_geos_single_sd3.0", False, "orig_LL/wade_ll_geos_single_sd3.0", "16m 28s (Kuma L40S)*"),
        ("wade", "lopo", "LL GEOS Pooled", "orig_LL/wade_ll_geos_pooled_sd7.0", False, "orig_LL/wade_ll_geos_pooled_sd7.0", "5h 25m (Kuma L40S)*"),
        ("wade", "lopo", "C=0 Hölder GEOS Pooled", "gen_pooling/wade_geos_pooled_c0_holder_lsd7.0_asd0.2", False, "gen_pooling/wade_geos_pooled_c0_holder_lsd7.0_asd0.2", "4h 27m (Kuma L40S)*"),
        # Wade 5-fold
        ("wade", "5fold", "Empty Grid (c_p ≡ 1, 5-fold)", "orig_LL/wade_empty_grid_5fold", False, "orig_LL/wade_empty_grid_5fold", "< 1 min"),
        ("wade", "5fold", "ResNet9 Geo (5-fold)", "ResNet/wade_resnet_geo_rsd0.08_hsd0.015", False, "ResNet/wade_resnet_geo_rsd0.08_hsd0.015", "—*"),
        ("wade", "5fold", "ResNet9 AlphaEarth (5-fold)", "ResNet/wade_resnet_ae_rsd0.02_hsd0.004", False, "ResNet/wade_resnet_ae_rsd0.02_hsd0.004", "—*"),
        # Antunes LOPO
        ("antunes", "lopo", "IBD Baseline (ln d_pixel)", "orig_LL/antunes_empty_grid_lopo", True, "orig_LL/antunes_empty_grid_lopo", "< 1 min"),
        ("antunes", "lopo", "Empty Grid (c_p ≡ 1)", "orig_LL/antunes_empty_grid_lopo", False, "orig_LL/antunes_empty_grid_lopo", "< 1 min"),
        ("antunes", "lopo", "ResistanceGA2 (Geo, Single)", "resistancega_lopo/antunes", False, "resistancega_lopo/antunes", "129.8 h (2,077 core-h, Jed)"),
        ("antunes", "lopo", "ResistanceGA2 (GEOS, Single)", "resistancega_geos_lopo/antunes", False, "resistancega_geos_lopo/antunes", "173.0 h (2,769 core-h, Jed)"),
        ("antunes", "lopo", "LL Geo Single", "orig_LL/antunes_ll_geo_single_sd1.5", False, "orig_LL/antunes_ll_geo_single_sd1.5", "—*"),
        ("antunes", "lopo", "LL Geo Pooled evo_unit", "orig_LL/antunes_ll_geo_pooled_sd1.0", False, "orig_LL/antunes_ll_geo_pooled_sd1.0", "~0.68 h (Izar GPU)*"),
        ("antunes", "lopo", "LL AlphaEarth Single", "orig_LL/antunes_ll_ae_single_sd0.75", False, "orig_LL/antunes_ll_ae_single_sd0.75", "13m 57s (Kuma L40S)*"),
        ("antunes", "lopo", "LL AlphaEarth Pooled evo_unit", "orig_LL/antunes_ll_ae_pooled_sd0.5", False, "orig_LL/antunes_ll_ae_pooled_sd0.5", "~0.68 h (Izar GPU)*"),
        ("antunes", "lopo", "C=0 Hölder Geo Pooled", "gen_pooling/antunes_geo_pooled_c0_holder_lsd1.0_asd0.2", False, "gen_pooling/antunes_geo_pooled_c0_holder_lsd1.0_asd0.2", "1h 34m (Kuma L40S)*"),
        ("antunes", "lopo", "C=0 Hölder AE Pooled", "gen_pooling/antunes_ae_pooled_c0_holder_lsd0.5_asd0.2", False, "gen_pooling/antunes_ae_pooled_c0_holder_lsd0.5_asd0.2", "1h 09m (Kuma L40S)*"),
        ("antunes", "lopo", "MicroCNN v2 C=4 Geo Pooled", "Micro-CNN/antunes_geo_pooled_c4_stab_lsd1.0_csd0.06_dsd0.08_asd0.2", False, "Micro-CNN/antunes_geo_pooled_c4_stab_lsd1.0_csd0.06_dsd0.08_asd0.2", "2h 45m (Kuma L40S)*"),
        ("antunes", "lopo", "MicroCNN v2 C=4 AE Pooled", "Micro-CNN/antunes_ae_pooled_c4_stab_lsd0.5_csd0.06_dsd0.08_asd0.2", False, "Micro-CNN/antunes_ae_pooled_c4_stab_lsd0.5_csd0.06_dsd0.08_asd0.2", "2h 09m (Kuma L40S)*"),
        ("antunes", "lopo", "LL GEOS Single", "orig_LL/antunes_ll_geos_single_sd1.5", False, "orig_LL/antunes_ll_geos_single_sd1.5", "19m 32s (Kuma L40S)*"),
        ("antunes", "lopo", "LL GEOS Pooled evo_unit", "orig_LL/antunes_ll_geos_pooled_sd1.0", False, "orig_LL/antunes_ll_geos_pooled_sd1.0", "1h 26m (Kuma L40S)*"),
        ("antunes", "lopo", "C=0 Hölder GEOS Pooled", "gen_pooling/antunes_geos_pooled_c0_holder_lsd1.0_asd0.2", False, "gen_pooling/antunes_geos_pooled_c0_holder_lsd1.0_asd0.2", "1h 33m (Kuma L40S)*"),
        # Antunes 5-fold
        ("antunes", "5fold", "Empty Grid (c_p ≡ 1, 5-fold)", "orig_LL/antunes_empty_grid_5fold", False, "orig_LL/antunes_empty_grid_5fold", "< 1 min"),
        ("antunes", "5fold", "ResNet9 Geo ms3 (5-fold)", "ResNet/antunes_resnet_geo_ms3_rsd0.04_hsd0.008", False, "ResNet/antunes_resnet_geo_ms3_rsd0.04_hsd0.008", "—*"),
        ("antunes", "5fold", "ResNet9 AlphaEarth ms3 (5-fold)", "ResNet/antunes_resnet_ae_ms3_rsd0.02_hsd0.004", False, "ResNet/antunes_resnet_ae_ms3_rsd0.02_hsd0.004", "—*"),
    ]

    core_summary_rows = []
    core_per_reg_rows = []

    for ds, sp, label, rel, is_ibd, pair_rel, train_time in core_specs:
        raw_df = pd.read_csv(RUNS_OUT / rel / "all_populations_raw.csv")
        ref_emp = refs[(ds, sp)]
        n_pop = len(raw_df)
        if is_ibd:
            dnll_emp = raw_df["ibd_test_nll"].to_numpy(dtype=np.float64) - raw_df["empty_grid_test_nll"].to_numpy(dtype=np.float64)
            dnll_ibd = np.zeros_like(dnll_emp)
            wins_emp = int((dnll_emp < 0).sum())
            pm_sum, pm_df = _pair_metrics_for_dir(RESULTS_DIR / pair_rel, "pred_ibd")
            stab_sum = {"v_cons": float("nan"), "icc_raw_mean": float("nan"), "icc_raw_sd": float("nan"), "icc_shape_mean": float("nan")}
            stab_df = None
            reg_df = raw_df.groupby("region", sort=True).apply(
                lambda g: pd.Series(
                    {
                        "n_populations": len(g),
                        "sum_delta_nll_vs_empty": float((g["ibd_test_nll"] - g["empty_grid_test_nll"]).sum()),
                        "mean_delta_nll_vs_empty": float((g["ibd_test_nll"] - g["empty_grid_test_nll"]).mean()),
                        "wins_vs_empty": int(((g["ibd_test_nll"] - g["empty_grid_test_nll"]) < 0).sum()),
                    }
                ),
                include_groups=False,
            ).reset_index()
        else:
            dnll_emp = raw_df["delta_nll_vs_empty"].to_numpy(dtype=np.float64)
            dnll_ibd = raw_df["delta_nll_vs_ibd"].to_numpy(dtype=np.float64)
            wins_emp = int((dnll_emp < 0).sum())
            reg_df = pd.read_csv(RUNS_OUT / rel / "regions_summary.csv")
            stab_sum, stab_df = _stability_for_dir(RESULTS_DIR / rel)
            if rel.startswith(("resistancega_lopo/", "resistancega_geos_lopo/")):
                pm_sum, pm_df = _rga_pair_metrics(ds, RESULTS_DIR / rel.split("/", 1)[0])
            else:
                pm_sum, pm_df = _pair_metrics_for_dir(RESULTS_DIR / pair_rel, "pred_model")

        for _, rrow in reg_df.iterrows():
            reg = str(rrow["region"])
            icc_v = float(stab_df.loc[stab_df["region"] == reg, "icc"].iloc[0]) if stab_df is not None else float("nan")
            v_v = float(stab_df.loc[stab_df["region"] == reg, "v_space_consensus"].iloc[0]) if stab_df is not None else float("nan")
            mfr_v = float(stab_df.loc[stab_df["region"] == reg, "min_fold_r"].iloc[0]) if stab_df is not None else float("nan")
            pm_r = pm_df[pm_df["region"] == reg].iloc[0] if pm_df is not None else None
            core_per_reg_rows.append(
                {
                    "dataset": ds,
                    "split": sp,
                    "model": label,
                    "region": reg,
                    "n_pops": int(rrow["n_populations"]),
                    "sum_delta_nll_vs_empty": float(rrow["sum_delta_nll_vs_empty"]),
                    "mean_delta_nll_vs_empty": float(rrow["mean_delta_nll_vs_empty"]),
                    "wins_vs_empty": int(rrow["wins_vs_empty"]),
                    "v_cons": v_v,
                    "icc_raw": icc_v,
                    "min_fold_r": mfr_v,
                    "within_r2": float(pm_r["within_r2"]) if pm_r is not None else float("nan"),
                    "within_r": float(pm_r["within_r"]) if pm_r is not None else float("nan"),
                    "within_rho": float(pm_r["within_rho"]) if pm_r is not None else float("nan"),
                }
            )

        core_summary_rows.append(
            {
                "dataset": ds,
                "split": sp,
                "model": label,
                "n_pops": n_pop,
                "sum_delta_nll_vs_empty": float(dnll_emp.sum()),
                "wins_vs_empty": wins_emp,
                "sum_delta_nll_vs_ibd": float(dnll_ibd.sum()),
                **stab_sum,
                **pm_sum,
                "train_time": train_time,
                "is_ibd": is_ibd,
            }
        )

    core_reg_df = pd.DataFrame(core_per_reg_rows)
    core_reg_df.to_csv(OUT_ROOT / "core_benchmark_empty_grid_per_region.csv", index=False)

    # Compute Region Wins (ICC > 0.90) strictly among non-IBD LOPO models + overall
    def _compute_region_wins(ds: str, sp: str, require_negative: bool = False) -> dict[str, int]:
        sub = core_reg_df[(core_reg_df["dataset"] == ds) & (core_reg_df["split"] == sp) & (~core_reg_df["model"].str.startswith("IBD")) & (~core_reg_df["model"].str.startswith("Empty"))]
        counts = {m: 0 for m in sub["model"].unique()}
        for reg, g in sub.groupby("region"):
            cands = g[g["icc_raw"] > 0.90]
            if require_negative:
                cands = cands[cands["sum_delta_nll_vs_empty"] < 0]
            if len(cands) > 0:
                best = cands.sort_values("sum_delta_nll_vs_empty").iloc[0]["model"]
                counts[best] += 1
        return counts

    # ------------------------------------------------------------------
    # Build icc_dnll_empty_grid_metrics.csv (exact 84 rows of Panel A)
    # ------------------------------------------------------------------
    old_icc = pd.read_csv(OLD_ICC_CSV)
    old_icc = old_icc[old_icc["model"] != "LL AE Pooled (σ=7.0)"].copy()
    model_to_rel = {
        ("Wade", "ResistanceGA2"): "resistancega_lopo/wade",
        ("Wade", "LL Geo Single (σ=3.0)"): "orig_LL/wade_ll_geo_single_sd3.0",
        ("Wade", "LL Geo Pooled (σ=7.0)"): "orig_LL/wade_ll_geo_pooled_sd7.0",
        ("Wade", "LL AE Pooled (σ=3.0)"): "orig_LL/wade_ll_ae_pooled_sd3.0",
        ("Wade", "ResNet9 Geo [5-fold]"): "ResNet/wade_resnet_geo_rsd0.08_hsd0.015",
        ("Wade", "ResNet9 AE [5-fold]"): "ResNet/wade_resnet_ae_rsd0.02_hsd0.004",
        ("Antunes", "ResistanceGA2"): "resistancega_lopo/antunes",
        ("Antunes", "LL Geo Single (σ=1.5)"): "orig_LL/antunes_ll_geo_single_sd1.5",
        ("Antunes", "LL Geo Pooled (σ=1.0)"): "orig_LL/antunes_ll_geo_pooled_sd1.0",
        ("Antunes", "LL AE Pooled (σ=0.5)"): "orig_LL/antunes_ll_ae_pooled_sd0.5",
        ("Antunes", "ResNet9 Geo [5-fold]"): "ResNet/antunes_resnet_geo_ms3_rsd0.04_hsd0.008",
        ("Antunes", "ResNet9 AE [5-fold]"): "ResNet/antunes_resnet_ae_ms3_rsd0.02_hsd0.004",
    }
    reg_lookup = {}
    for (_, _), rel in set(model_to_rel.items()):
        rdf = pd.read_csv(RUNS_OUT / rel / "regions_summary.csv")
        for _, rr in rdf.iterrows():
            reg_lookup[(rel, str(rr["region"]))] = (float(rr["sum_delta_nll_vs_empty"]), float(rr["mean_delta_nll_vs_empty"]))

    sum_emp_col, mean_emp_col = [], []
    for _, row in old_icc.iterrows():
        rel = model_to_rel[(str(row["dataset"]), str(row["model"]))]
        s_emp, m_emp = reg_lookup[(rel, str(row["region"]))]
        sum_emp_col.append(s_emp)
        mean_emp_col.append(m_emp)
    old_icc["Sum_dNLL_vs_Empty"] = sum_emp_col
    old_icc["Mean_dNLL_vs_Empty"] = mean_emp_col
    old_icc.to_csv(OUT_ROOT / "icc_dnll_empty_grid_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # Write master_benchmark_tables_empty_grid.md
    # ------------------------------------------------------------------
    core_df = pd.DataFrame(core_summary_rows)
    lines: list[str] = [
        "# ILG-Toolkit — Complete Benchmark Archive (Baseline: Empty Grid `c_p ≡ 1`)",
        "",
        f"> [!NOTE]\n> Generated from all **`{processed}`** completed runs across `results/` (excluding `lin_IBD` and `collaborator_*`).",
        "> Every per-population and per-region table in `results/empty_grid_baseline/runs/` uses **Empty Grid (`c_p ≡ 1`)** as the primary reference (`ΔNLL_vs_Empty = NLL_model − NLL_empty`), while preserving `ΔNLL_vs_IBD` for cross-reference.",
        "> **Why Empty Grid?** On finite 2D domains, even a uniform conductance grid (`c_p ≡ 1`) achieves **`-132.08` NLL (LOPO)** and **`-236.37` NLL (5-fold)** on Antunes purely from 2D circuit boundary geometry. Measuring against Empty Grid isolates the **pure learned landscape effect**.",
        "",
    ]

    for ds, title, n_regs in [
        ("wade", "Table 1A — Wade Wetland Salamanders (*Hemidactylium scutatum*, `5` regions, `68` populations, `884` LOPO test pairs)", 5),
        ("antunes", "Table 1B — Antunes Carpathian Newts (*L. montandoni* & *L. vulgaris*, `9` regions, `157` populations, `2,994` LOPO / `2,755` 5-fold test pairs)", 9),
    ]:
        rw_all = _compute_region_wins(ds, "lopo", require_negative=False)
        rw_pos = _compute_region_wins(ds, "lopo", require_negative=True)
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Model (Split) | Sum ΔNLL (vs Empty) | Wins (vs Empty) | ICC_raw (Mean ± SD) | ICC_shape | Within R² (Mean ± SD) | Pearson r | Spearman ρ | Train Time | Region Wins (ICC > 0.90) |"
        )
        lines.append(
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |"
        )
        sub = core_df[(core_df["dataset"] == ds) & (core_df["split"] == "lopo")]
        for _, r in sub.iterrows():
            m = r["model"]
            n_p = int(r["n_pops"])
            if r["is_ibd"]:
                rw_str = "—"
            elif m.startswith("Empty"):
                rw_str = f"0/{n_regs}"
            elif r["split"] == "5fold":
                rw_str = f"0/{n_regs}"
            else:
                wa = rw_all.get(m, 0)
                wp = rw_pos.get(m, 0)
                rw_str = f"{wa}/{n_regs}" if wa == wp else f"{wa}/{n_regs} ({wp} < 0)"
            icc_str = (
                f"{r['icc_raw_mean']:.4f} ± {r['icc_raw_sd']:.4f}"
                if not np.isnan(r["icc_raw_mean"])
                else "—"
            )
            r2_str = (
                f"{r['within_r2_mean']:+.3f} ± {r['within_r2_sd']:.3f}"
                if not np.isnan(r["within_r2_mean"])
                else "—"
            )
            r_str = (
                f"{r['within_r_mean']:.3f} ± {r['within_r_sd']:.3f}"
                if not np.isnan(r["within_r_mean"])
                else "—"
            )
            rho_str = (
                f"{r['within_rho_mean']:.3f} ± {r['within_rho_sd']:.3f}"
                if not np.isnan(r["within_rho_mean"])
                else "—"
            )
            lines.append(
                f"| **{m}** | `{r['sum_delta_nll_vs_empty']:+.2f}` | `{int(r['wins_vs_empty'])}/{n_p}` | "
                                f"`{icc_str}` | `{_fmt(r['icc_shape_mean'], '.4f')}` | `{r2_str}` | `{r_str}` | `{rho_str}` | `{r['train_time']}` | `{rw_str}` |"
            )
        lines.append("")

        # Per-region Sum dNLL vs Empty (LOPO core models)
        lines.append(f"### Per-Region `Sum ΔNLL (vs Empty Grid)` — {ds.title()} (LOPO)")
        lines.append("")
        lopo_models = [
            "ResistanceGA2 (Geo, Single)",
            "ResistanceGA2 (GEOS, Single)",
            "LL Geo Single",
            "LL Geo Pooled" if ds == "wade" else "LL Geo Pooled evo_unit",
            "LL AlphaEarth Single",
            "LL AlphaEarth Pooled" if ds == "wade" else "LL AlphaEarth Pooled evo_unit",
            "C=0 Hölder Geo Pooled",
            "C=0 Hölder AE Pooled",
            "MicroCNN v2 C=4 Geo Pooled",
            "MicroCNN v2 C=4 AE Pooled",
            "LL GEOS Single",
            "LL GEOS Pooled" if ds == "wade" else "LL GEOS Pooled evo_unit",
            "C=0 Hölder GEOS Pooled",
        ]
        lines.append("| Region (N) | IBD vs Empty | " + " | ".join(lopo_models) + " |")
        lines.append("| :--- | ---: | " + " | ".join(["---:"] * len(lopo_models)) + " |")
        preg_ds = core_reg_df[(core_reg_df["dataset"] == ds) & (core_reg_df["split"] == "lopo")]
        for reg in sorted(preg_ds["region"].unique()):
            g = preg_ds[preg_ds["region"] == reg].set_index("model")
            n_p = int(g["n_pops"].iloc[0])
            ibd_v = float(g.loc["IBD Baseline (ln d_pixel)", "sum_delta_nll_vs_empty"])
            cells = []
            for m in lopo_models:
                val = float(g.loc[m, "sum_delta_nll_vs_empty"])
                icc_v = float(g.loc[m, "icc_raw"])
                flag = "✓" if icc_v > 0.90 else "×"
                cells.append(f"`{val:+.2f}` (`{icc_v:.2f}`{flag})")
            lines.append(f"| **{reg}** (`{n_p}`) | `{ibd_v:+.2f}` | " + " | ".join(cells) + " |")
        lines.append("")

    lines.extend(
        [
            "> **Hardware & Timing Footnote (`*`)**: `ResistanceGA2` ran on Jed (`16` CPU cores/task). "
            "Original `ilg-toolkit` GPU runs (`—*`, `LL Geo Pooled`, `LL AE Pooled`) ran on **Izar** GPUs; "
            "all runs on **Kuma `l40s`** GPUs (`LL AlphaEarth Single` job `5376943`, `C=0 Hölder` / `MicroCNN v2` job `5376928`, `GEOS` job `5382964`) are marked with `*` because they ran on a different GPU model/cluster than the Izar runs. "
            "`C=0 Hölder` and `MicroCNN v2` models train on the cached `30 m` feature grid (`32×32` pixels pooled per `960 m` cell); `AlphaEarth` has a native `10 m` resolution, used directly only for the max-resolution inference maps. "
            "(The completed `5368900` AE Single run had identical `float64` L-BFGS numerical results but fell back to CPU before `jax-cuda12-plugin` was installed.)",
            "",
            "---",
            "",
            "## Secondary Experiment Suites (Top Runs by `Sum ΔNLL vs Empty Grid`)",
            "",
        ]
    )

    for cat in [
        "Micro-CNN",
        "orig_LL",
        "residual_mlp_lopo",
        "reg_sweep_loglinear",
        "reg_sweep_alphaearth",
        "reg_sweep_multi_loglinear",
        "reg_sweep_multi_evounit_loglinear",
        "resnet_reg_sweep",
        "resnet_multispecies_sweep",
    ]:
        sub = master_df[master_df["category"] == cat].sort_values(
            ["dataset", "sum_delta_nll_vs_empty"]
        )
        if sub.empty:
            continue
        lines.append(f"### `{cat}` (`{len(sub)}` runs)")
        lines.append("")
        lines.append(
            "| Run | Dataset | Split | Sum ΔNLL (vs Empty) | Wins (vs Empty) | Sum ΔNLL (vs IBD) | ICC_raw | Within R² | Pearson r |"
        )
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, r in sub.iterrows():
            name = r["run"].split("/", 1)[1]
            lines.append(
                f"| `{name}` | {r['dataset']} | {r['split']} | `{r['sum_delta_nll_vs_empty']:+.2f}` | "
                f"`{r['win_ratio_vs_empty']}` | `{r['sum_delta_nll_vs_ibd']:+.2f}` | "
                f"`{_fmt(r['icc_raw_mean'], '.3f')}` | `{_fmt(r['within_r2_mean'], '+.3f')}` | `{_fmt(r['within_r_mean'], '.3f')}` |"
            )
        lines.append("")

    (OUT_ROOT / "master_benchmark_tables_empty_grid.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Wrote master markdown: {OUT_ROOT / 'master_benchmark_tables_empty_grid.md'}")
    print(f"Wrote master CSV: {OUT_ROOT / 'all_experiments_empty_grid_master.csv'}")
    print(f"Wrote ICC Empty-Grid CSV: {OUT_ROOT / 'icc_dnll_empty_grid_metrics.csv'} ({len(old_icc)} rows)")


if __name__ == "__main__":
    main()
