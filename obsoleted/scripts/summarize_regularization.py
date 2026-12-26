"""Aggrega i risultati dello sweep su sigma (RidgePenalty) e produce tabelle e grafici per il report."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent
DIR_PATTERN = re.compile(r"^(?P<dataset>[a-zA-Z0-9_]+)_sd(?P<sigma>[0-9.]+)$")


def _load_run_df(run_dir: Path, dataset_name: str, sigma: float) -> pd.DataFrame | None:
    raw_csv = run_dir / "all_populations_raw.csv"
    if raw_csv.is_file():
        df = pd.read_csv(raw_csv)
    else:
        part_csvs = sorted(p for p in run_dir.glob("lopo_*.csv") if p.is_file())
        if not part_csvs:
            return None
        df = pd.concat([pd.read_csv(p) for p in part_csvs], ignore_index=True)

    if "delta_nll" not in df.columns and "delta_nll (ll - ibd)" in df.columns:
        df["delta_nll"] = df["delta_nll (ll - ibd)"]
    if "dataset" not in df.columns:
        df["dataset"] = dataset_name
    if "coeff_prior_sd" not in df.columns:
        df["coeff_prior_sd"] = sigma
    return df


def _format_df_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def _tex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("%", r"\%")


def _format_df_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    spec = "l" + "r" * (len(cols) - 1)
    header = " & ".join(rf"\textbf{{{_tex_escape(str(c))}}}" for c in cols) + r" \\"
    body = [
        " & ".join(_tex_escape(str(v)) for v in row) + r" \\"
        for row in df.itertuples(index=False, name=None)
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        r"  \small",
        rf"  \begin{{tabular}}{{{spec}}}",
        r"    \toprule",
        f"    {header}",
        r"    \midrule",
        *[f"    {line}" for line in body],
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def _summarize_global(frames: list[tuple[str, float, pd.DataFrame]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    numeric_rows = []
    display_rows = []
    for dataset_name, sigma, df in frames:
        vals = df["delta_nll"].to_numpy(dtype=np.float64)
        n_pops = len(vals)
        wins = int(np.sum(vals < 0.0))
        sum_dnll = float(np.sum(vals))
        mean_dnll = float(np.mean(vals))
        sd_dnll = float(np.std(vals, ddof=1)) if n_pops > 1 else 0.0
        med_dnll = float(np.median(vals))
        mean_l2 = float(df["coeff_l2_norm"].mean()) if "coeff_l2_norm" in df.columns else float("nan")
        max_abs = float(df["coeff_max_abs"].max()) if "coeff_max_abs" in df.columns else float("nan")
        sat_pct = float(df["conductance_sat_pct"].mean()) if "conductance_sat_pct" in df.columns else float("nan")
        conv = int(df["converged"].sum()) if "converged" in df.columns else n_pops

        numeric_rows.append({
            "dataset": dataset_name,
            "sigma": sigma,
            "n_populations": n_pops,
            "sum_delta_nll": sum_dnll,
            "mean_delta_nll": mean_dnll,
            "sd_delta_nll": sd_dnll,
            "median_delta_nll": med_dnll,
            "wins": wins,
            "win_ratio": f"{wins}/{n_pops}",
            "mean_coeff_l2": mean_l2,
            "max_abs_coeff": max_abs,
            "mean_sat_pct": sat_pct,
            "converged": f"{conv}/{n_pops}",
        })
        display_rows.append({
            "Dataset": dataset_name,
            "sigma": f"{sigma:g}",
            "N_pops": n_pops,
            "Sum DeltaNLL": f"{sum_dnll:+.2f}",
            "Mean +/- SD DeltaNLL": f"{mean_dnll:+.2f} +/- {sd_dnll:.2f}",
            "Median DeltaNLL": f"{med_dnll:+.2f}",
            "Wins": f"{wins}/{n_pops}",
            "Mean ||w||_2": f"{mean_l2:.2f}" if np.isfinite(mean_l2) else "-",
            "Max |w|": f"{max_abs:.2f}" if np.isfinite(max_abs) else "-",
            "Sat (%)": f"{sat_pct:.2f}" if np.isfinite(sat_pct) else "-",
            "Converged": f"{conv}/{n_pops}",
        })

    return pd.DataFrame(numeric_rows), pd.DataFrame(display_rows)


def _region_matrix(
    frames: list[tuple[str, float, pd.DataFrame]], dataset_name: str
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    ds_frames = [(sigma, df) for ds, sigma, df in frames if ds == dataset_name]
    if not ds_frames:
        return None
    ds_frames.sort(key=lambda item: item[0])
    all_regions = sorted({r for _, df in ds_frames for r in df["region"].unique()})

    num_rows = []
    disp_rows = []
    for reg in all_regions:
        n_pops = None
        num_row: dict[str, object] = {"region": reg}
        disp_row: dict[str, object] = {"Region": reg}
        for sigma, df in ds_frames:
            sub = df[df["region"] == reg]
            col = f"sigma={sigma:g}"
            if sub.empty:
                num_row[col] = float("nan")
                disp_row[col] = "-"
                continue
            vals = sub["delta_nll"].to_numpy(dtype=np.float64)
            n_pops = len(vals)
            mean_v = float(np.mean(vals))
            med_v = float(np.median(vals))
            wins = int(np.sum(vals < 0.0))
            num_row[col] = mean_v
            disp_row[col] = f"{mean_v:+.2f} ({med_v:+.2f}; {wins}/{n_pops})"
        num_row["n_pops"] = n_pops
        disp_row["N"] = n_pops if n_pops is not None else "-"
        num_rows.append(num_row)
        disp_rows.append(disp_row)

    return pd.DataFrame(num_rows), pd.DataFrame(disp_rows)


def _plot_curves(global_num: pd.DataFrame, out_dir: Path) -> None:
    datasets = list(dict.fromkeys(global_num["dataset"].tolist()))
    if not datasets:
        return
    fig, axes = plt.subplots(2, len(datasets), figsize=(5.5 * len(datasets), 6.2), squeeze=False, sharex="col")
    for idx, ds in enumerate(datasets):
        sub = global_num[global_num["dataset"] == ds].sort_values("sigma")
        sigmas = sub["sigma"].to_numpy(dtype=np.float64)
        ax_top = axes[0][idx]
        ax_top.axhline(0.0, color="#4b5563", linestyle="--", linewidth=1.2, label="IBD (DeltaNLL = 0)")
        ax_top.plot(sigmas, sub["mean_delta_nll"], marker="o", linewidth=2.0, color="#1d4ed8", label="Mean DeltaNLL")
        ax_top.plot(sigmas, sub["median_delta_nll"], marker="s", linewidth=1.8, linestyle="-.", color="#0f766e", label="Median DeltaNLL")
        ax_top.set_xscale("log")
        ax_top.grid(True, which="both", color="#e5e7eb", linewidth=0.7)
        ax_top.set_title(f"{ds} — Log-Linear LOPO vs. sigma (RidgePenalty)", fontweight="bold")
        ax_top.set_ylabel(r"$\Delta$NLL (LL - IBD)")
        ax_top.legend(fontsize=8)

        ax_bot = axes[1][idx]
        ax_bot.plot(sigmas, sub["mean_coeff_l2"], marker="o", linewidth=2.0, color="#b45309", label=r"Mean $\|w\|_2$")
        ax_bot.set_xscale("log")
        ax_bot.grid(True, which="both", color="#e5e7eb", linewidth=0.7)
        ax_bot.set_xlabel(r"Prior SD $\sigma$ (log scale)")
        ax_bot.set_ylabel(r"Mean $\|w\|_2$", color="#b45309")

        if sub["mean_sat_pct"].notna().any():
            ax_sat = ax_bot.twinx()
            ax_sat.plot(sigmas, sub["mean_sat_pct"], marker="^", linestyle=":", linewidth=1.8, color="#dc2626", label="Conductance sat. (%)")
            ax_sat.set_ylabel("Conductance saturation (%)", color="#dc2626")

    fig.tight_layout()
    fig.savefig(out_dir / "regularization_curves.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "regularization_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Log-Linear RidgePenalty sigma sweep results.")
    parser.add_argument(
        "--sweep-dir",
        type=Path,
        default=REPO_ROOT / "results" / "reg_sweep_loglinear",
        help="Directory containing <dataset>_sd<sigma>/ subdirectories.",
    )
    args = parser.parse_args()

    sweep_dir = args.sweep_dir
    if not sweep_dir.is_dir():
        raise FileNotFoundError(f"Sweep directory not found: {sweep_dir}")

    frames: list[tuple[str, float, pd.DataFrame]] = []
    for child in sorted(sweep_dir.iterdir()):
        if not child.is_dir():
            continue
        m = DIR_PATTERN.match(child.name)
        if not m:
            continue
        ds = m.group("dataset")
        sigma = float(m.group("sigma"))
        df = _load_run_df(child, ds, sigma)
        if df is not None and not df.empty:
            frames.append((ds, sigma, df))

    if not frames:
        raise RuntimeError(f"No completed runs found inside {sweep_dir}")

    frames.sort(key=lambda item: (item[0], item[1]))
    out_dir = sweep_dir / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    global_num, global_disp = _summarize_global(frames)
    global_num.to_csv(out_dir / "global_summary.csv", index=False)
    global_md = _format_df_markdown(global_disp)
    (out_dir / "global_summary.md").write_text(global_md + "\n", encoding="utf-8")
    (out_dir / "global_summary.tex").write_text(
        _format_df_latex(
            global_disp,
            r"Log-Linear LOPO performance across prior standard deviations $\sigma$ (\texttt{RidgePenalty}).",
            "tab:reg_global",
        ),
        encoding="utf-8",
    )

    print("\n=== GLOBAL REGULARIZATION SUMMARY ===")
    print(global_md)

    for ds in dict.fromkeys(ds for ds, _, _ in frames):
        res = _region_matrix(frames, ds)
        if res is None:
            continue
        num_df, disp_df = res
        num_df.to_csv(out_dir / f"region_matrix_{ds}.csv", index=False)
        md = _format_df_markdown(disp_df)
        (out_dir / f"region_matrix_{ds}.md").write_text(md + "\n", encoding="utf-8")
        (out_dir / f"region_matrix_{ds}.tex").write_text(
            _format_df_latex(
                disp_df,
                rf"Per-region Mean $\Delta\mathrm{{NLL}}$ (Median; Wins) across $\sigma$ on \texttt{{{_tex_escape(ds)}}}.",
                f"tab:reg_{ds}",
            ),
            encoding="utf-8",
        )
        print(f"\n=== PER-REGION MATRIX ({ds}) [Mean (Median; Wins)] ===")
        print(md)

    _plot_curves(global_num, out_dir)
    print(f"\nSaved CSV, Markdown, LaTeX tables and plots in: {out_dir}")


if __name__ == "__main__":
    main()
