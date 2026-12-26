"""Compute circuit-theory (Empty Grid) vs learned conductance-grid decomposition across benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CGRIDS_DIR = RESULTS_DIR / "conductance_grids_runs"
PAIR_R2_DIR = RESULTS_DIR / "pair_r2"
RGA_DIR = RESULTS_DIR / "resistancega_lopo"
LOLLIPOP_DIR = RESULTS_DIR / "lollipop_data"


@dataclass(frozen=True)
class ModelSpec:
    dataset: str
    split: str  # "lopo" or "5fold"
    label: str
    nll_dir: Path
    pair_dir: Path | None
    stability_dir: Path | None
    is_rga: bool = False
    is_ibd_only: bool = False


def _r2_r_rho(targets: np.ndarray, preds: np.ndarray) -> tuple[float, float, float]:
    denom = float(np.sum((targets - np.mean(targets)) ** 2))
    r2 = 1.0 - float(np.sum((targets - preds) ** 2)) / denom if denom > 0 else float("nan")
    if targets.size >= 2 and np.std(preds) > 0 and np.std(targets) > 0:
        r = float(np.corrcoef(targets, preds)[0, 1])
        rho = float(spearmanr(targets, preds).statistic)
    else:
        r, rho = float("nan"), float("nan")
    return r2, r, rho


def _within_region_metrics_from_pair_dir(run_dir: Path, col: str) -> tuple[dict[str, float], pd.DataFrame]:
    df = pd.read_csv(run_dir / "pair_predictions.csv")
    rows = []
    for reg, g in df.groupby("region", sort=True):
        r2_v, r_v, rho_v = _r2_r_rho(
            g["target"].to_numpy(dtype=np.float64),
            g[col].to_numpy(dtype=np.float64),
        )
        rows.append({"region": reg, "r2": r2_v, "r": r_v, "rho": rho_v})
    rdf = pd.DataFrame(rows)
    summary = {
        "mean_r2": float(rdf["r2"].mean()),
        "sd_r2": float(rdf["r2"].std(ddof=1)),
        "mean_r": float(rdf["r"].mean()),
        "sd_r": float(rdf["r"].std(ddof=1)),
        "mean_rho": float(rdf["rho"].mean()),
        "sd_rho": float(rdf["rho"].std(ddof=1)),
    }
    return summary, rdf


def _within_region_metrics_rga(dataset: str) -> tuple[dict[str, float], pd.DataFrame]:
    recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((RGA_DIR / "tasks").glob("task_*.json"))
    ]
    sub = [r for r in recs if r["dataset"] == dataset]
    rows = []
    for reg in sorted({r["region"] for r in sub}):
        r_recs = [r for r in sub if r["region"] == reg]
        t = np.concatenate([np.asarray(r["targets_linear"], dtype=np.float64) for r in r_recs])
        p = np.concatenate([np.asarray(r["pred_rga_linear"], dtype=np.float64) for r in r_recs])
        r2_v, r_v, rho_v = _r2_r_rho(t, p)
        rows.append({"region": reg, "r2": r2_v, "r": r_v, "rho": rho_v})
    rdf = pd.DataFrame(rows)
    summary = {
        "mean_r2": float(rdf["r2"].mean()),
        "sd_r2": float(rdf["r2"].std(ddof=1)),
        "mean_r": float(rdf["r"].mean()),
        "sd_r": float(rdf["r"].std(ddof=1)),
        "mean_rho": float(rdf["rho"].mean()),
        "sd_rho": float(rdf["rho"].std(ddof=1)),
    }
    return summary, rdf


def _stability_summary(stability_dir: Path | None) -> dict[str, float]:
    if stability_dir is None or not (stability_dir / "conductance_grid_stability.csv").is_file():
        return {
            "v_cons": float("nan"),
            "icc_raw_mean": float("nan"),
            "icc_raw_sd": float("nan"),
            "icc_shape_mean": float("nan"),
        }
    df = pd.read_csv(stability_dir / "conductance_grid_stability.csv")
    icc_shapes = []
    for reg in df["region"]:
        npz_path = stability_dir / "conductance_grids" / f"{reg}.npz"
        d = np.load(npz_path)
        cl = d["centered_log_conductance"]
        flat = cl.reshape(cl.shape[0], -1)
        sk = np.sqrt(np.mean(flat ** 2, axis=1, keepdims=True))
        msk = float(np.mean(sk))
        if msk > 1e-12:
            z = flat / np.maximum(sk, 1e-12)
            vf_z = float(np.mean(np.var(z, axis=0, ddof=1)))
            vc_z = float(np.mean(np.mean(z, axis=0) ** 2))
            icc_shapes.append(vc_z / (vc_z + vf_z) if (vc_z + vf_z) > 1e-18 else 0.0)
        else:
            icc_shapes.append(0.0)
    return {
        "v_cons": float(df["v_space_consensus"].mean()),
        "icc_raw_mean": float(df["icc"].mean()),
        "icc_raw_sd": float(df["icc"].std(ddof=1)),
        "icc_shape_mean": float(np.mean(icc_shapes)),
    }


def _update_lollipop_csvs() -> None:
    wade_lol = pd.read_csv(LOLLIPOP_DIR / "wade_lollipop_comparison.csv")
    wade_empty = pd.read_csv(CGRIDS_DIR / "wade_empty_grid_lopo" / "all_populations_raw.csv")[
        ["region", "held_out_pop", "ibd_test_nll", "delta_nll"]
    ].rename(columns={"ibd_test_nll": "empty_ibd_check", "delta_nll": "empty_grid_dnll"})
    wade_m = wade_lol.drop(columns=[c for c in ("empty_grid_dnll",) if c in wade_lol.columns]).merge(
        wade_empty, on=["region", "held_out_pop"], how="left", validate="one_to_one"
    )
    assert float(np.max(np.abs(wade_m["ibd_test_nll"] - wade_m["empty_ibd_check"]))) < 1e-6
    wade_m = wade_m.drop(columns=["empty_ibd_check"])
    cols = list(wade_m.columns)
    cols.remove("empty_grid_dnll")
    idx = cols.index("ibd_test_nll") + 1
    cols.insert(idx, "empty_grid_dnll")
    wade_m[cols].to_csv(LOLLIPOP_DIR / "wade_lollipop_comparison.csv", index=False)

    ant_lol = pd.read_csv(LOLLIPOP_DIR / "antunes_lollipop_comparison.csv")
    ant_empty_lopo = pd.read_csv(CGRIDS_DIR / "antunes_empty_grid_lopo" / "all_populations_raw.csv")[
        ["region", "held_out_pop", "ibd_test_nll", "delta_nll"]
    ].rename(columns={"ibd_test_nll": "empty_ibd_check", "delta_nll": "empty_grid_dnll"})
    ant_empty_5f = pd.read_csv(CGRIDS_DIR / "antunes_empty_grid_5fold" / "all_populations_raw.csv")[
        ["region", "held_out_pop", "ibd_test_nll", "delta_nll"]
    ].rename(columns={"ibd_test_nll": "empty5f_ibd_check", "delta_nll": "empty_grid_5fold_dnll"})
    ant_m = (
        ant_lol.drop(
            columns=[c for c in ("empty_grid_dnll", "empty_grid_5fold_dnll") if c in ant_lol.columns]
        )
        .merge(ant_empty_lopo, on=["region", "held_out_pop"], how="left", validate="one_to_one")
        .merge(ant_empty_5f, on=["region", "held_out_pop"], how="left", validate="one_to_one")
    )
    assert float(np.max(np.abs(ant_m["ibd_test_nll"] - ant_m["empty_ibd_check"]))) < 1e-6
    ant_m = ant_m.drop(columns=["empty_ibd_check", "empty5f_ibd_check"])
    cols_a = list(ant_m.columns)
    for col in ("empty_grid_5fold_dnll", "empty_grid_dnll"):
        cols_a.remove(col)
    idx_a = cols_a.index("ibd_test_nll") + 1
    cols_a.insert(idx_a, "empty_grid_dnll")
    cols_a.insert(idx_a + 1, "empty_grid_5fold_dnll")
    ant_m[cols_a].to_csv(LOLLIPOP_DIR / "antunes_lollipop_comparison.csv", index=False)


def main() -> None:
    specs = [
        # Wade LOPO
        ModelSpec("wade", "lopo", "IBD (ln d_pixel)", CGRIDS_DIR / "wade_empty_grid_lopo", CGRIDS_DIR / "wade_empty_grid_lopo", None, is_ibd_only=True),
        ModelSpec("wade", "lopo", "Empty Grid (c=1)", CGRIDS_DIR / "wade_empty_grid_lopo", CGRIDS_DIR / "wade_empty_grid_lopo", CGRIDS_DIR / "wade_empty_grid_lopo"),
        ModelSpec("wade", "lopo", "ResistanceGA2 (Geo, Single)", RGA_DIR / "wade", None, RGA_DIR / "wade", is_rga=True),
        ModelSpec("wade", "lopo", "LL Geo Single (sigma=3.0)", PAIR_R2_DIR / "wade_geo_single_sd3.0", PAIR_R2_DIR / "wade_geo_single_sd3.0", CGRIDS_DIR / "wade_ll_geo_single_sd3.0"),
        ModelSpec("wade", "lopo", "LL Geo Pooled (sigma=3.0)", PAIR_R2_DIR / "wade_geo_pooled_sd3.0", PAIR_R2_DIR / "wade_geo_pooled_sd3.0", None),
        ModelSpec("wade", "lopo", "LL Geo Pooled (sigma=7.0)", PAIR_R2_DIR / "wade_geo_pooled_sd7.0", PAIR_R2_DIR / "wade_geo_pooled_sd7.0", CGRIDS_DIR / "wade_ll_geo_pooled_sd7.0"),
        ModelSpec("wade", "lopo", "LL AE Single (sigma=3.0)", PAIR_R2_DIR / "wade_ae_single_sd3.0", PAIR_R2_DIR / "wade_ae_single_sd3.0", None),
        ModelSpec("wade", "lopo", "LL AE Pooled (sigma=3.0)", PAIR_R2_DIR / "wade_ae_pooled_sd3.0", PAIR_R2_DIR / "wade_ae_pooled_sd3.0", CGRIDS_DIR / "wade_ll_ae_pooled_sd3.0"),
        ModelSpec("wade", "lopo", "LL AE Pooled (sigma=7.0)", PAIR_R2_DIR / "wade_ae_pooled_sd7.0", PAIR_R2_DIR / "wade_ae_pooled_sd7.0", CGRIDS_DIR / "wade_ll_ae_pooled_sd7.0"),
        # Wade 5-fold
        ModelSpec("wade", "5fold", "Empty Grid (c=1, 5f)", CGRIDS_DIR / "wade_empty_grid_5fold", CGRIDS_DIR / "wade_empty_grid_5fold", CGRIDS_DIR / "wade_empty_grid_5fold"),
        ModelSpec("wade", "5fold", "ResNet9 Geo ch16 (0.08, 0.015, 5f)", CGRIDS_DIR / "wade_resnet_geo_rsd0.08_hsd0.015", CGRIDS_DIR / "wade_resnet_geo_rsd0.08_hsd0.015", CGRIDS_DIR / "wade_resnet_geo_rsd0.08_hsd0.015"),
        ModelSpec("wade", "5fold", "ResNet9 AE ch16 (0.02, 0.004, 5f)", CGRIDS_DIR / "wade_resnet_ae_rsd0.02_hsd0.004", CGRIDS_DIR / "wade_resnet_ae_rsd0.02_hsd0.004", CGRIDS_DIR / "wade_resnet_ae_rsd0.02_hsd0.004"),
        # Antunes LOPO
        ModelSpec("antunes", "lopo", "IBD (ln d_pixel)", CGRIDS_DIR / "antunes_empty_grid_lopo", CGRIDS_DIR / "antunes_empty_grid_lopo", None, is_ibd_only=True),
        ModelSpec("antunes", "lopo", "Empty Grid (c=1)", CGRIDS_DIR / "antunes_empty_grid_lopo", CGRIDS_DIR / "antunes_empty_grid_lopo", CGRIDS_DIR / "antunes_empty_grid_lopo"),
        ModelSpec("antunes", "lopo", "ResistanceGA2 (Geo, Single)", RGA_DIR / "antunes", None, RGA_DIR / "antunes", is_rga=True),
        ModelSpec("antunes", "lopo", "LL Geo Single (sigma=1.5)", PAIR_R2_DIR / "antunes_geo_single_sd1.5", PAIR_R2_DIR / "antunes_geo_single_sd1.5", CGRIDS_DIR / "antunes_ll_geo_single_sd1.5"),
        ModelSpec("antunes", "lopo", "LL Geo Pooled evo_unit (sigma=1.0)", PAIR_R2_DIR / "antunes_geo_pooled_sd1.0", PAIR_R2_DIR / "antunes_geo_pooled_sd1.0", CGRIDS_DIR / "antunes_ll_geo_pooled_sd1.0"),
        ModelSpec("antunes", "lopo", "LL AE Single (sigma=1.5)", PAIR_R2_DIR / "antunes_ae_single_sd1.5", PAIR_R2_DIR / "antunes_ae_single_sd1.5", None),
        ModelSpec("antunes", "lopo", "LL AE Pooled evo_unit (sigma=0.5)", PAIR_R2_DIR / "antunes_ae_pooled_sd0.5", PAIR_R2_DIR / "antunes_ae_pooled_sd0.5", CGRIDS_DIR / "antunes_ll_ae_pooled_sd0.5"),
        # Antunes 5-fold
        ModelSpec("antunes", "5fold", "Empty Grid (c=1, 5f)", CGRIDS_DIR / "antunes_empty_grid_5fold", CGRIDS_DIR / "antunes_empty_grid_5fold", CGRIDS_DIR / "antunes_empty_grid_5fold"),
        ModelSpec("antunes", "5fold", "ResNet9 Geo ms3 ch16 (0.04, 0.008, 5f)", CGRIDS_DIR / "antunes_resnet_geo_ms3_rsd0.04_hsd0.008", CGRIDS_DIR / "antunes_resnet_geo_ms3_rsd0.04_hsd0.008", CGRIDS_DIR / "antunes_resnet_geo_ms3_rsd0.04_hsd0.008"),
        ModelSpec("antunes", "5fold", "ResNet9 AE ms3 ch16 (0.02, 0.004, 5f)", CGRIDS_DIR / "antunes_resnet_ae_ms3_rsd0.02_hsd0.004", CGRIDS_DIR / "antunes_resnet_ae_ms3_rsd0.02_hsd0.004", CGRIDS_DIR / "antunes_resnet_ae_ms3_rsd0.02_hsd0.004"),
    ]

    empty_refs = {
        ("wade", "lopo"): pd.read_csv(CGRIDS_DIR / "wade_empty_grid_lopo" / "all_populations_raw.csv"),
        ("wade", "5fold"): pd.read_csv(CGRIDS_DIR / "wade_empty_grid_5fold" / "all_populations_raw.csv"),
        ("antunes", "lopo"): pd.read_csv(CGRIDS_DIR / "antunes_empty_grid_lopo" / "all_populations_raw.csv"),
        ("antunes", "5fold"): pd.read_csv(CGRIDS_DIR / "antunes_empty_grid_5fold" / "all_populations_raw.csv"),
    }

    global_rows = []
    region_rows = []

    for spec in specs:
        empty_df = empty_refs[(spec.dataset, spec.split)][
            ["region", "held_out_pop", "ibd_test_nll", "empty_grid_test_nll", "empty_vs_ibd_delta_nll"]
        ].rename(columns={"ibd_test_nll": "ref_ibd_nll"})

        mod_df = pd.read_csv(spec.nll_dir / "all_populations_raw.csv")
        if spec.is_ibd_only:
            mod_df["model_test_nll"] = mod_df["ibd_test_nll"]
            mod_df["delta_nll"] = 0.0

        merged = mod_df[["region", "held_out_pop", "n_test_pairs", "ibd_test_nll", "model_test_nll", "delta_nll"]].merge(
            empty_df, on=["region", "held_out_pop"], how="inner", validate="one_to_one"
        )
        assert len(merged) == len(empty_df), f"Row count mismatch for {spec.label}: {len(merged)} vs {len(empty_df)}"
        max_ibd_diff = float(np.max(np.abs(merged["ibd_test_nll"] - merged["ref_ibd_nll"])))
        if spec.split == "lopo":
            assert max_ibd_diff < 1e-6, f"LOPO IBD mismatch for {spec.label}: {max_ibd_diff}"

        merged["delta_nll_vs_empty"] = merged["model_test_nll"] - merged["empty_grid_test_nll"]

        if spec.is_rga:
            wr, reg_metrics_df = _within_region_metrics_rga(spec.dataset)
        elif spec.is_ibd_only:
            assert spec.pair_dir is not None
            wr, reg_metrics_df = _within_region_metrics_from_pair_dir(spec.pair_dir, "pred_ibd")
        else:
            assert spec.pair_dir is not None
            wr, reg_metrics_df = _within_region_metrics_from_pair_dir(spec.pair_dir, "pred_model")

        stab = _stability_summary(spec.stability_dir)

        n_pops = len(merged)
        sum_dnll_ibd = float(merged["delta_nll"].sum())
        wins_ibd = int((merged["delta_nll"] < 0).sum())
        sum_dnll_empty = float(merged["delta_nll_vs_empty"].sum())
        wins_empty = int((merged["delta_nll_vs_empty"] < 0).sum())

        global_rows.append({
            "dataset": spec.dataset,
            "split": spec.split,
            "model": spec.label,
            "n_pops": n_pops,
            "max_ibd_nll_diff": max_ibd_diff,
            "sum_dnll_vs_ibd": sum_dnll_ibd,
            "wins_vs_ibd": wins_ibd,
            "sum_dnll_vs_empty": sum_dnll_empty,
            "wins_vs_empty": wins_empty,
            "v_cons": stab["v_cons"],
            "icc_raw_mean": stab["icc_raw_mean"],
            "icc_raw_sd": stab["icc_raw_sd"],
            "icc_shape_mean": stab["icc_shape_mean"],
            "within_r2_mean": wr["mean_r2"],
            "within_r2_sd": wr["sd_r2"],
            "within_r_mean": wr["mean_r"],
            "within_r_sd": wr["sd_r"],
            "within_rho_mean": wr["mean_rho"],
            "within_rho_sd": wr["sd_rho"],
        })

        reg_lookup = reg_metrics_df.set_index("region")
        for reg, g in merged.groupby("region", sort=True):
            rm = reg_lookup.loc[reg]
            region_rows.append({
                "dataset": spec.dataset,
                "split": spec.split,
                "model": spec.label,
                "region": reg,
                "n_pops": len(g),
                "sum_dnll_vs_ibd": float(g["delta_nll"].sum()),
                "wins_vs_ibd": int((g["delta_nll"] < 0).sum()),
                "sum_dnll_vs_empty": float(g["delta_nll_vs_empty"].sum()),
                "wins_vs_empty": int((g["delta_nll_vs_empty"] < 0).sum()),
                "within_r2": float(rm["r2"]),
                "within_r": float(rm["r"]),
                "within_rho": float(rm["rho"]),
            })

    gdf = pd.DataFrame(global_rows)
    rdf = pd.DataFrame(region_rows)
    gdf.to_csv(RESULTS_DIR / "empty_grid_decomposition_summary.csv", index=False)
    rdf.to_csv(RESULTS_DIR / "empty_grid_per_region_summary.csv", index=False)
    _update_lollipop_csvs()

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)
    print("=== GLOBAL DECOMPOSITION SUMMARY ===")
    print(gdf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
