#!/usr/bin/env python3
"""Aggregate MicroCNNConductance LOPO runs vs IBD, Empty Grid, and Log-Linear."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
MCNN_DIR = RESULTS_DIR / "micro_cnn_lopo"
PAIR_R2_DIR = RESULTS_DIR / "pair_r2"
CGRIDS_DIR = RESULTS_DIR / "conductance_grids_runs"


LL_BASELINES = {
    ("wade", "geo", "pooled"): PAIR_R2_DIR / "wade_geo_pooled_sd7.0",
    ("wade", "alphaearth", "pooled"): PAIR_R2_DIR / "wade_ae_pooled_sd3.0",
    ("antunes", "geo", "pooled"): PAIR_R2_DIR / "antunes_geo_pooled_sd1.0",
    ("antunes", "alphaearth", "pooled"): PAIR_R2_DIR / "antunes_ae_pooled_sd0.5",
}


def _r2_r_rho(targets: np.ndarray, preds: np.ndarray) -> tuple[float, float, float]:
    denom = float(np.sum((targets - np.mean(targets)) ** 2))
    r2 = 1.0 - float(np.sum((targets - preds) ** 2)) / denom if denom > 0 else float("nan")
    if targets.size >= 2 and np.std(preds) > 0 and np.std(targets) > 0:
        r = float(np.corrcoef(targets, preds)[0, 1])
        rho = float(spearmanr(targets, preds).statistic)
    else:
        r, rho = float("nan"), float("nan")
    return r2, r, rho


def _stability_summary(run_dir: Path) -> dict[str, float]:
    stab_p = run_dir / "conductance_grid_stability.csv"
    if not stab_p.is_file():
        return {"v_cons": float("nan"), "icc_raw": float("nan")}
    df = pd.read_csv(stab_p)
    return {
        "v_cons": float(df["v_space_consensus"].mean()),
        "icc_raw": float(df["icc"].mean()),
    }


def main() -> None:
    if not MCNN_DIR.is_dir():
        print(f"Directory not found: {MCNN_DIR}")
        return

    empty_refs = {
        "wade": pd.read_csv(CGRIDS_DIR / "wade_empty_grid_lopo" / "all_populations_raw.csv"),
        "antunes": pd.read_csv(CGRIDS_DIR / "antunes_empty_grid_lopo" / "all_populations_raw.csv"),
    }
    ll_refs = {k: pd.read_csv(v / "all_populations_raw.csv") for k, v in LL_BASELINES.items()}

    rows = []
    for run_dir in sorted(MCNN_DIR.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("_"):
            continue
        raw_p = run_dir / "all_populations_raw.csv"
        reg_csvs = sorted(run_dir.glob("lopo_*.csv"))
        if raw_p.is_file():
            df = pd.read_csv(raw_p)
            status = "DONE"
        elif reg_csvs:
            df = pd.concat([pd.read_csv(p) for p in reg_csvs], ignore_index=True)
            status = f"PARTIAL({len(reg_csvs)})"
        else:
            continue

        dataset = str(df["dataset"].iloc[0])
        features = str(df["features"].iloc[0])
        pooling = "pooled" if str(df["pooling"].iloc[0]) == "multi" else "single"
        key = (dataset, features, pooling)

        emp = empty_refs[dataset][
            ["region", "held_out_pop", "ibd_test_nll", "empty_grid_test_nll"]
        ].rename(columns={"ibd_test_nll": "ref_ibd_nll", "empty_grid_test_nll": "ref_empty_nll"})
        ll = ll_refs[key][["region", "held_out_pop", "delta_nll"]].rename(
            columns={"delta_nll": "ll_delta_nll"}
        )
        m = df.merge(emp, on=["region", "held_out_pop"], how="inner").merge(
            ll, on=["region", "held_out_pop"], how="inner"
        )

        sum_dnll_ibd = float(m["delta_nll"].sum())
        sum_dnll_empty = float((m["model_test_nll"] - m["ref_empty_nll"]).sum())
        ll_sum = float(m["ll_delta_nll"].sum())

        pair_p = run_dir / "pair_predictions.csv"
        if pair_p.is_file():
            pdf = pd.read_csv(pair_p)
            r2s, rs, rhos = [], [], []
            for _, g in pdf.groupby("region", sort=True):
                r2_v, r_v, rho_v = _r2_r_rho(
                    g["target"].to_numpy(dtype=np.float64),
                    g["pred_model"].to_numpy(dtype=np.float64),
                )
                r2s.append(r2_v)
                rs.append(r_v)
                rhos.append(rho_v)
            r2_mean, r_mean, rho_mean = float(np.mean(r2s)), float(np.mean(rs)), float(np.mean(rhos))
        else:
            r2_mean = r_mean = rho_mean = float("nan")

        stab = _stability_summary(run_dir)
        rows.append(
            {
                "run": run_dir.name,
                "status": status,
                "n_pops": len(m),
                "c_bot": int(m["microcnn_channels"].iloc[0]),
                "sigma_lin": float(m["coeff_prior_sd"].iloc[0]),
                "sigma_cnn": float(m["microcnn_prior_sd"].iloc[0]),
                "sigma_alpha": float(m["microcnn_alpha_prior_sd"].iloc[0]),
                "sum_dnll_vs_ibd": sum_dnll_ibd,
                "ll_sum_dnll": ll_sum,
                "delta_vs_ll": sum_dnll_ibd - ll_sum,
                "sum_dnll_vs_empty": sum_dnll_empty,
                "wins_vs_ibd": int((m["delta_nll"] < 0).sum()),
                "wins_vs_ll": int((m["delta_nll"] < m["ll_delta_nll"]).sum()),
                "icc_raw": stab["icc_raw"],
                "v_cons": stab["v_cons"],
                "sat_pct": float(m["conductance_sat_pct"].mean()),
                "mean_alpha": float(m["pooling_alpha"].mean()),
                "sd_alpha": float(m["pooling_alpha"].std()),
                "mean_w_lin": float(m["coeff_l2_norm"].mean()),
                "mean_w_bot": float(m["microcnn_bot_l2_norm"].mean()),
                "mean_w_dw": float(m["microcnn_dw_l2_norm"].mean()),
                "mean_v_out": float(m["microcnn_out_l2_norm"].mean()),
                "within_r2": r2_mean,
                "within_r": r_mean,
                "within_rho": rho_mean,
            }
        )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        print("No MicroCNN runs found yet.")
        return
    out_df.to_csv(RESULTS_DIR / "micro_cnn_lopo_summary.csv", index=False)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 260)
    print(out_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
