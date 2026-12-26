"""Aggregate all 24 ResidualMLPConductance LOPO runs vs IBD, Empty Grid, and Log-Linear."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
MLP_DIR = RESULTS_DIR / "residual_mlp_lopo"
PAIR_R2_DIR = RESULTS_DIR / "pair_r2"
CGRIDS_DIR = RESULTS_DIR / "conductance_grids_runs"


LL_BASELINES = {
    ("wade", "geo", "single"): PAIR_R2_DIR / "wade_geo_single_sd3.0",
    ("wade", "geo", "pooled"): PAIR_R2_DIR / "wade_geo_pooled_sd7.0",
    ("wade", "alphaearth", "pooled"): PAIR_R2_DIR / "wade_ae_pooled_sd3.0",
    ("antunes", "geo", "single"): PAIR_R2_DIR / "antunes_geo_single_sd1.5",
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
        return {"v_cons": float("nan"), "icc_raw": float("nan"), "icc_shape": float("nan")}
    df = pd.read_csv(stab_p)
    icc_shapes = []
    for reg in df["region"]:
        d = np.load(run_dir / "conductance_grids" / f"{reg}.npz")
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
        "icc_raw": float(df["icc"].mean()),
        "icc_shape": float(np.mean(icc_shapes)),
    }


def main() -> None:
    if not MLP_DIR.is_dir():
        print(f"Directory not found: {MLP_DIR}")
        return

    empty_refs = {
        "wade": pd.read_csv(CGRIDS_DIR / "wade_empty_grid_lopo" / "all_populations_raw.csv"),
        "antunes": pd.read_csv(CGRIDS_DIR / "antunes_empty_grid_lopo" / "all_populations_raw.csv"),
    }
    ll_refs = {k: pd.read_csv(v / "all_populations_raw.csv") for k, v in LL_BASELINES.items()}

    rows = []
    for run_dir in sorted(MLP_DIR.iterdir()):
        raw_p = run_dir / "all_populations_raw.csv"
        if not raw_p.is_file():
            continue
        df = pd.read_csv(raw_p)
        dataset = str(df["dataset"].iloc[0])
        features = str(df["features"].iloc[0])
        pooling = "pooled" if str(df["pooling"].iloc[0]) == "multi" else "single"
        key = (dataset, features, pooling)

        emp = empty_refs[dataset][["region", "held_out_pop", "ibd_test_nll", "empty_grid_test_nll"]].rename(
            columns={"ibd_test_nll": "ref_ibd_nll", "empty_grid_test_nll": "ref_empty_nll"}
        )
        ll = ll_refs[key][["region", "held_out_pop", "delta_nll"]].rename(
            columns={"delta_nll": "ll_delta_nll"}
        )
        m = df.merge(emp, on=["region", "held_out_pop"], how="inner").merge(
            ll, on=["region", "held_out_pop"], how="inner"
        )
        assert float(np.max(np.abs(m["ibd_test_nll"] - m["ref_ibd_nll"]))) < 1e-6

        sum_dnll_ibd = float(m["delta_nll"].sum())
        sum_dnll_empty = float((m["model_test_nll"] - m["ref_empty_nll"]).sum())
        ll_sum = float(m["ll_delta_nll"].sum())
        delta_vs_ll = sum_dnll_ibd - ll_sum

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
            r2_mean, r2_sd = float(np.mean(r2s)), float(np.std(r2s, ddof=1))
            r_mean, r_sd = float(np.mean(rs)), float(np.std(rs, ddof=1))
            rho_mean = float(np.mean(rhos))
        else:
            r2_mean = r2_sd = r_mean = r_sd = rho_mean = float("nan")

        stab = _stability_summary(run_dir)
        rows.append({
            "run": run_dir.name,
            "dataset": dataset,
            "features": features,
            "pooling": pooling,
            "h": int(m["mlp_hidden_dim"].iloc[0]),
            "sigma_lin": float(m["coeff_prior_sd"].iloc[0]),
            "sigma_mlp": float(m["mlp_prior_sd"].iloc[0]),
            "n_pops": len(m),
            "sum_dnll_vs_ibd": sum_dnll_ibd,
            "sum_dnll_vs_empty": sum_dnll_empty,
            "ll_sum_dnll": ll_sum,
            "delta_vs_ll": delta_vs_ll,
            "wins_vs_ibd": int((m["delta_nll"] < 0).sum()),
            "wins_vs_empty": int(((m["model_test_nll"] - m["ref_empty_nll"]) < 0).sum()),
            "wins_vs_ll": int((m["delta_nll"] < m["ll_delta_nll"]).sum()),
            "v_cons": stab["v_cons"],
            "icc_raw": stab["icc_raw"],
            "icc_shape": stab["icc_shape"],
            "within_r2": r2_mean,
            "within_r2_sd": r2_sd,
            "within_r": r_mean,
            "within_r_sd": r_sd,
            "within_rho": rho_mean,
            "mean_w_lin": float(m["coeff_l2_norm"].mean()),
            "mean_w1": float(m["mlp_w1_l2_norm"].mean()),
            "mean_v2": float(m["mlp_v2_l2_norm"].mean()),
            "converged": int(m["converged"].sum()),
        })

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        print("No completed ResidualMLP runs found yet.")
        return
    out_df = out_df.sort_values(["dataset", "features", "pooling", "h", "sigma_mlp"]).reset_index(drop=True)
    out_df.to_csv(RESULTS_DIR / "residual_mlp_lopo_summary.csv", index=False)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 240)
    print(out_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
