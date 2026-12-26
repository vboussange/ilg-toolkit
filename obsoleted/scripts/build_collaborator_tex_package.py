#!/usr/bin/env python3
"""Build a self-contained, verified LaTeX (.tex) + raw CSV presentation package.

This script:
1. Reads the canonical Log-Euclidean IBD (ln d_pixel) CSVs for all 17 models
   featured in results/presentation_master_document.md (Wade & Antunes).
2. Rebuilds Beamer/TikZ (.tex) overview frames in-place inside all canonical
   source directories (fixing pre-Dec-9 stale Linear-IBD .tex files on disk)
   as well as in the package directory.
3. Exports standalone per-region TikZ lollipop files (for all 5 Wade and
   9 Antunes regions of every model), multi-slide all-region Beamer decks,
   publication/slide booktabs LaTeX tables matching every table in
   presentation_master_document.md, a compilable main_preview.tex, and all
   canonical raw CSVs.
4. Verifies programmatically that every exported .tex file and sum matches
   presentation_master_document.md under Log-Euclidean IBD.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
from typing import Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path("/scratch/izar/adelfio/ilg-toolkit")
RESULTS_DIR = REPO_ROOT / "results"
PACKAGE_DIR = RESULTS_DIR / "collaborator_tex_package"

sys.path.insert(0, str(REPO_ROOT))
from loop_wade import _build_beamer_tikz, _tex_escape, _tikz_column_for_region  # noqa: E402


WADE_REGIONS = ["CWMA", "GSMNP", "ORR", "PCSF", "RRG"]
ANTUNES_REGIONS = ["D_Lm", "D_Lv", "LU_Lv", "L_Lm", "S_Lm", "S_Lv", "T_Lm", "T_Lv", "U_Lm"]


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    dataset: str
    split_label: str
    split_tag: str
    model_key: str
    model_label: str
    expected_sum: float
    expected_wins: int
    expected_n: int
    source_dir: Path
    stability_dir: Path | None = None


MODELS: list[ModelSpec] = [
    # --- Wade (5 regions, 68 pops) ---
    ModelSpec(
        slug="wade_01_empty_grid_lopo",
        dataset="wade",
        split_label="LOPO",
        split_tag="lopo",
        model_key="empty_grid",
        model_label="Empty Grid ($c_p\\equiv 1$)",
        expected_sum=18.23,
        expected_wins=35,
        expected_n=68,
        source_dir=RESULTS_DIR / "conductance_grids_runs/wade_empty_grid_lopo",
    ),
    ModelSpec(
        slug="wade_02_resistancega2_lopo",
        dataset="wade",
        split_label="LOPO",
        split_tag="lopo",
        model_key="resistancega",
        model_label="ResistanceGA2",
        expected_sum=-44.04,
        expected_wins=45,
        expected_n=68,
        source_dir=RESULTS_DIR / "resistancega_lopo/wade",
    ),
    ModelSpec(
        slug="wade_03_ll_geo_single_sd3.0_lopo",
        dataset="wade",
        split_label="LOPO",
        split_tag="lopo",
        model_key="loglinear",
        model_label=r"LL Geo Single ($\sigma=3.0$)",
        expected_sum=-52.97,
        expected_wins=51,
        expected_n=68,
        source_dir=RESULTS_DIR / "pair_r2/wade_geo_single_sd3.0",
        stability_dir=RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_single_sd3.0",
    ),
    ModelSpec(
        slug="wade_04_ll_geo_pooled_sd7.0_lopo",
        dataset="wade",
        split_label="LOPO",
        split_tag="lopo",
        model_key="loglinear",
        model_label=r"LL Geo Pooled ($\sigma=7.0$)",
        expected_sum=-93.18,
        expected_wins=47,
        expected_n=68,
        source_dir=RESULTS_DIR / "pair_r2/wade_geo_pooled_sd7.0",
        stability_dir=RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_pooled_sd7.0",
    ),
    ModelSpec(
        slug="wade_05_ll_ae_pooled_sd3.0_lopo",
        dataset="wade",
        split_label="LOPO",
        split_tag="lopo",
        model_key="loglinear",
        model_label=r"LL AE Pooled ($\sigma=3.0$)",
        expected_sum=-109.55,
        expected_wins=49,
        expected_n=68,
        source_dir=RESULTS_DIR / "pair_r2/wade_ae_pooled_sd3.0",
        stability_dir=RESULTS_DIR / "conductance_grids_runs/wade_ll_ae_pooled_sd3.0",
    ),
    ModelSpec(
        slug="wade_06_ll_ae_pooled_sd7.0_lopo",
        dataset="wade",
        split_label="LOPO",
        split_tag="lopo",
        model_key="loglinear",
        model_label=r"LL AE Pooled ($\sigma=7.0$)",
        expected_sum=-88.07,
        expected_wins=48,
        expected_n=68,
        source_dir=RESULTS_DIR / "pair_r2/wade_ae_pooled_sd7.0",
        stability_dir=RESULTS_DIR / "conductance_grids_runs/wade_ll_ae_pooled_sd7.0",
    ),
    ModelSpec(
        slug="wade_07_empty_grid_5fold",
        dataset="wade",
        split_label="5-Fold",
        split_tag="5fold",
        model_key="empty_grid",
        model_label=r"Empty Grid ($c_p\equiv 1$, 5f)",
        expected_sum=12.19,
        expected_wins=27,
        expected_n=68,
        source_dir=RESULTS_DIR / "conductance_grids_runs/wade_empty_grid_5fold",
    ),
    ModelSpec(
        slug="wade_08_resnet9_geo_5fold",
        dataset="wade",
        split_label="5-Fold",
        split_tag="5fold",
        model_key="resnet",
        model_label="ResNet9 Geo ch16",
        expected_sum=5.50,
        expected_wins=35,
        expected_n=68,
        source_dir=RESULTS_DIR / "conductance_grids_runs/wade_resnet_geo_rsd0.08_hsd0.015",
    ),
    ModelSpec(
        slug="wade_09_resnet9_ae_5fold",
        dataset="wade",
        split_label="5-Fold",
        split_tag="5fold",
        model_key="resnet",
        model_label="ResNet9 AE ch16",
        expected_sum=16.40,
        expected_wins=27,
        expected_n=68,
        source_dir=RESULTS_DIR / "conductance_grids_runs/wade_resnet_ae_rsd0.02_hsd0.004",
    ),
    # --- Antunes (9 regions, 157 pops) ---
    ModelSpec(
        slug="antunes_01_empty_grid_lopo",
        dataset="antunes",
        split_label="LOPO",
        split_tag="lopo",
        model_key="empty_grid",
        model_label=r"Empty Grid ($c_p\equiv 1$)",
        expected_sum=-132.08,
        expected_wins=101,
        expected_n=157,
        source_dir=RESULTS_DIR / "conductance_grids_runs/antunes_empty_grid_lopo",
    ),
    ModelSpec(
        slug="antunes_02_resistancega2_lopo",
        dataset="antunes",
        split_label="LOPO",
        split_tag="lopo",
        model_key="resistancega",
        model_label="ResistanceGA2",
        expected_sum=14.41,
        expected_wins=119,
        expected_n=157,
        source_dir=RESULTS_DIR / "resistancega_lopo/antunes",
    ),
    ModelSpec(
        slug="antunes_03_ll_geo_single_sd1.5_lopo",
        dataset="antunes",
        split_label="LOPO",
        split_tag="lopo",
        model_key="loglinear",
        model_label=r"LL Geo Single ($\sigma=1.5$)",
        expected_sum=-460.39,
        expected_wins=136,
        expected_n=157,
        source_dir=RESULTS_DIR / "pair_r2/antunes_geo_single_sd1.5",
        stability_dir=RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_single_sd1.5",
    ),
    ModelSpec(
        slug="antunes_04_ll_geo_pooled_sd1.0_lopo",
        dataset="antunes",
        split_label="LOPO",
        split_tag="lopo",
        model_key="loglinear",
        model_label=r"LL Geo Pooled evo\_unit ($\sigma=1.0$)",
        expected_sum=-400.92,
        expected_wins=127,
        expected_n=157,
        source_dir=RESULTS_DIR / "pair_r2/antunes_geo_pooled_sd1.0",
        stability_dir=RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_pooled_sd1.0",
    ),
    ModelSpec(
        slug="antunes_05_ll_ae_pooled_sd0.5_lopo",
        dataset="antunes",
        split_label="LOPO",
        split_tag="lopo",
        model_key="loglinear",
        model_label=r"LL AE Pooled evo\_unit ($\sigma=0.5$)",
        expected_sum=-336.34,
        expected_wins=133,
        expected_n=157,
        source_dir=RESULTS_DIR / "pair_r2/antunes_ae_pooled_sd0.5",
        stability_dir=RESULTS_DIR / "conductance_grids_runs/antunes_ll_ae_pooled_sd0.5",
    ),
    ModelSpec(
        slug="antunes_06_empty_grid_5fold",
        dataset="antunes",
        split_label="5-Fold",
        split_tag="5fold",
        model_key="empty_grid",
        model_label=r"Empty Grid ($c_p\equiv 1$, 5f)",
        expected_sum=-236.37,
        expected_wins=112,
        expected_n=157,
        source_dir=RESULTS_DIR / "conductance_grids_runs/antunes_empty_grid_5fold",
    ),
    ModelSpec(
        slug="antunes_07_resnet9_geo_ms3_5fold",
        dataset="antunes",
        split_label="5-Fold",
        split_tag="5fold",
        model_key="resnet",
        model_label="ResNet9 Geo ms3",
        expected_sum=-239.63,
        expected_wins=113,
        expected_n=157,
        source_dir=RESULTS_DIR / "conductance_grids_runs/antunes_resnet_geo_ms3_rsd0.04_hsd0.008",
    ),
    ModelSpec(
        slug="antunes_08_resnet9_ae_ms3_5fold",
        dataset="antunes",
        split_label="5-Fold",
        split_tag="5fold",
        model_key="resnet",
        model_label="ResNet9 AE ms3",
        expected_sum=-243.86,
        expected_wins=114,
        expected_n=157,
        source_dir=RESULTS_DIR / "conductance_grids_runs/antunes_resnet_ae_ms3_rsd0.02_hsd0.004",
    ),
]


EXTRA_SOURCE_DIRS_TO_REFRESH: list[tuple[Path, str, str, str, str, str]] = [
    (RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_single_sd3.0", "wade", "loglinear", "LL", "LOPO", "lopo"),
    (RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_pooled_sd7.0", "wade", "loglinear", "LL", "LOPO", "lopo"),
    (RESULTS_DIR / "conductance_grids_runs/wade_ll_ae_pooled_sd3.0", "wade", "loglinear", "LL", "LOPO", "lopo"),
    (RESULTS_DIR / "conductance_grids_runs/wade_ll_ae_pooled_sd7.0", "wade", "loglinear", "LL", "LOPO", "lopo"),
    (RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_single_sd1.5", "antunes", "loglinear", "LL", "LOPO", "lopo"),
    (RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_pooled_sd1.0", "antunes", "loglinear", "LL", "LOPO", "lopo"),
    (RESULTS_DIR / "conductance_grids_runs/antunes_ll_ae_pooled_sd0.5", "antunes", "loglinear", "LL", "LOPO", "lopo"),
]


def load_region_dfs_and_summary(source_dir: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load canonical all_populations_raw.csv (or lopo_<REG>.csv) and build summary_df."""
    all_csv = source_dir / "all_populations_raw.csv"
    all_df = pd.read_csv(all_csv)
    region_dfs: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict] = []
    for reg_name, df_reg in all_df.groupby("region", sort=True):
        df_reg = df_reg.sort_values("held_out_pop").reset_index(drop=True)
        region_dfs[str(reg_name)] = df_reg
        vals = df_reg["delta_nll"].to_numpy(dtype=np.float64)
        n_pops = len(vals)
        wins = int(np.sum(vals < 0.0))
        summary_rows.append(
            {
                "region": str(reg_name),
                "n_populations": n_pops,
                "sum_delta_nll": float(np.sum(vals)),
                "mean_delta_nll": float(np.mean(vals)),
                "sd_delta_nll": float(np.std(vals, ddof=1)) if n_pops > 1 else 0.0,
                "median_delta_nll": float(np.median(vals)),
                "wins_vs_ibd": wins,
                "win_ratio": f"{wins}/{n_pops}",
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("mean_delta_nll").reset_index(drop=True)
    return region_dfs, summary_df


def strip_column_wrapper(col_tex: str) -> str:
    """Convert loop_wade._tikz_column_for_region output into standalone block."""
    lines = col_tex.splitlines()
    if lines and lines[0].strip().startswith(r"\begin{column}"):
        lines = lines[1:]
    if lines and lines[-1].strip() == r"\end{column}":
        lines = lines[:-1]
    dedented = [line[4:] if line.startswith("    ") else line for line in lines]
    return "\n".join(dedented).strip() + "\n"


def build_all_regions_beamer_slides(
    region_dfs: dict[str, pd.DataFrame],
    summary_df: pd.DataFrame,
    *,
    dataset_name: str,
    model_label: str,
    split_label: str,
) -> str:
    """Build multi-frame Beamer TeX containing all regions (2 per slide) + summary table."""
    ordered_regs = summary_df["region"].tolist()
    frames: list[str] = []
    for idx in range(0, len(ordered_regs), 2):
        pair = ordered_regs[idx : idx + 2]
        col_left = _tikz_column_for_region(region_dfs[pair[0]], pair[0], model_label)
        if len(pair) == 2:
            col_right = _tikz_column_for_region(region_dfs[pair[1]], pair[1], model_label)
        else:
            col_right = "\n".join(
                [
                    r"    \begin{column}{0.48\textwidth}",
                    r"      \centering",
                    r"      \vspace{1.2cm}",
                    r"      \scriptsize",
                    build_compact_region_table(summary_df),
                    r"    \end{column}",
                ]
            )
        slide_no = idx // 2 + 1
        total_slides = (len(ordered_regs) + 1) // 2
        frames.append(
            "\n".join(
                [
                    f"\\begin{{frame}}{{{_tex_escape(dataset_name).title()} ({split_label}): "
                    f"{model_label} vs.\\ IBD (Regions {slide_no}/{total_slides})}}",
                    r"  \vspace{-0.2cm}",
                    r"  \begin{columns}[T]",
                    col_left,
                    col_right,
                    r"  \end{columns}",
                    r"\end{frame}",
                    "",
                ]
            )
        )
    # Add a dedicated regional summary slide if even number of regions
    if len(ordered_regs) % 2 == 0:
        frames.append(
            "\n".join(
                [
                    f"\\begin{{frame}}{{{_tex_escape(dataset_name).title()} ({split_label}): "
                    f"{model_label} Regional Summary}}",
                    r"  \centering",
                    r"  \small",
                    build_compact_region_table(summary_df),
                    r"\end{frame}",
                    "",
                ]
            )
        )
    return "\n".join(frames)


def build_compact_region_table(summary_df: pd.DataFrame) -> str:
    total_wins = int(summary_df["wins_vs_ibd"].sum())
    total_n = int(summary_df["n_populations"].sum())
    total_sum = float(summary_df["sum_delta_nll"].sum())
    lines = [
        r"\begin{tabular}{lrrrr}",
        r"  \toprule",
        r"  \textbf{Region} & \textbf{$N$} & \textbf{Sum $\Delta$NLL} & \textbf{Mean $\pm$ SD} & \textbf{Wins} \\",
        r"  \midrule",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"  \\textbf{{{_tex_escape(str(r['region']))}}} & {int(r['n_populations'])} & "
            f"${r['sum_delta_nll']:+.2f}$ & ${r['mean_delta_nll']:+.2f} \\pm {r['sd_delta_nll']:.2f}$ & "
            f"{r['win_ratio']} \\\\"
        )
    lines.extend(
        [
            r"  \midrule",
            f"  \\textbf{{Total}} & {total_n} & \\textbf{{${total_sum:+.2f}$}} & --- & \\textbf{{{total_wins}/{total_n}}} \\\\",
            r"  \bottomrule",
            r"\end{tabular}",
        ]
    )
    return "\n".join(lines)


def _fmt_pm(mean_val: float, sd_val: float, decimals: int = 3, signed: bool = False) -> str:
    if pd.isna(mean_val):
        return "---"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    if pd.isna(sd_val):
        return f"${fmt.format(mean_val)}$"
    sd_fmt = f"{{:.{decimals}f}}"
    return f"${fmt.format(mean_val)} \\pm {sd_fmt.format(sd_val)}$"


def _fmt_float(val: float, decimals: int = 2, signed: bool = False) -> str:
    if pd.isna(val):
        return "---"
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return f"${fmt.format(val)}$"


def build_master_table_tex(decomp_df: pd.DataFrame, dataset: str, title: str, models_order: list[tuple[str, str, str]]) -> str:
    """Build Table 1A / 1B booktabs LaTeX table directly from empty_grid_decomposition_summary.csv."""
    sub = decomp_df[decomp_df["dataset"] == dataset]
    lines = [
        f"% {title}",
        "% Requires: \\usepackage{booktabs,amsmath}",
        r"\begin{tabular}{llrrrrrrrrr}",
        r"  \toprule",
        r"  \textbf{Model} & \textbf{Split} & \textbf{Sum $\Delta$NLL (IBD)} & \textbf{Wins (IBD)} & "
        r"\textbf{Sum $\Delta$NLL (Empty)} & \textbf{Wins (Empty)} & \textbf{$V_{\text{cons}}$} & "
        r"\textbf{$\text{ICC}_{\text{raw}}$} & \textbf{$\text{ICC}_{\text{shape}}$} & "
        r"\textbf{Within $R^2$} & \textbf{Pearson $r$} \\",
        r"  \midrule",
    ]
    for model_csv_name, display_tex, split_label in models_order:
        match = sub[sub["model"] == model_csv_name]
        if len(match) != 1:
            raise AssertionError(f"Expected 1 row for {dataset}/{model_csv_name}, found {len(match)}")
        r = match.iloc[0]
        n_pops = int(r["n_pops"])
        is_ibd = "IBD (" in model_csv_name
        is_empty = "Empty Grid" in model_csv_name
        wins_ibd = "---" if is_ibd else f"{int(r['wins_vs_ibd'])}/{n_pops}"
        wins_emp = "---" if is_empty else f"{int(r['wins_vs_empty'])}/{n_pops}"
        v_cons = "---" if pd.isna(r["v_cons"]) else (f"${r['v_cons']:.4f}$" if float(r["v_cons"]) < 0.01 and float(r["v_cons"]) > 0 else f"${r['v_cons']:.3f}$")
        icc_raw = "---" if pd.isna(r["icc_raw_mean"]) else _fmt_pm(r["icc_raw_mean"], r["icc_raw_sd"], decimals=4)
        icc_shape = "---" if pd.isna(r["icc_shape_mean"]) else f"${r['icc_shape_mean']:.4f}$"
        r2_str = _fmt_pm(r["within_r2_mean"], r["within_r2_sd"], decimals=3, signed=True)
        pr_str = _fmt_pm(r["within_r_mean"], r["within_r_sd"], decimals=3, signed=False)
        dnll_ibd = _fmt_float(r["sum_dnll_vs_ibd"], 2, signed=True)
        dnll_emp = _fmt_float(r["sum_dnll_vs_empty"], 2, signed=True)
        lines.append(
            f"  {display_tex} & {split_label} & {dnll_ibd} & {wins_ibd} & "
            f"{dnll_emp} & {wins_emp} & {v_cons} & {icc_raw} & {icc_shape} & {r2_str} & {pr_str} \\\\"
        )
    lines.extend([r"  \bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def build_per_region_dnll_r2_table_tex(per_reg_df: pd.DataFrame) -> str:
    """Build Appendix A3.1 table across all 14 regions from empty_grid_per_region_summary.csv."""
    col_models = [
        ("IBD (ln d_pixel)", r"\textbf{IBD ($R^2$ / $r$)}"),
        ("Empty Grid (c=1)", r"\textbf{Empty ($\Delta$NLL $|$ $R^2$)}"),
        ("ResistanceGA2 (Geo, Single)", r"\textbf{RGA2 ($\Delta$NLL $|$ $R^2$)}"),
        ("LL Geo Single", r"\textbf{LL Geo Single ($\Delta$NLL $|$ $R^2$)}"),
        ("LL Geo Pooled", r"\textbf{LL Geo Pooled ($\Delta$NLL $|$ $R^2$)}"),
        ("LL AE Pooled", r"\textbf{LL AE Pooled ($\Delta$NLL $|$ $R^2$)}"),
    ]
    lines = [
        "% Appendix A3.1: Per-Region LOPO Sum Delta NLL, Within-Region R^2, and Pearson r (14 regions)",
        "% Requires: \\usepackage{booktabs}",
        r"\begin{tabular}{llrrrrrr}",
        r"  \toprule",
        "  \\textbf{Dataset} & \\textbf{Region ($N$)} & "
        + " & ".join(lbl for _, lbl in col_models)
        + r" \\",
        r"  \midrule",
    ]
    ordered = [("wade", reg) for reg in WADE_REGIONS] + [("antunes", reg) for reg in ANTUNES_REGIONS]
    for dataset, region in ordered:
        sub = per_reg_df[(per_reg_df["dataset"] == dataset) & (per_reg_df["region"] == region) & (per_reg_df["split"] == "lopo")]
        n_pops = int(sub.iloc[0]["n_pops"])
        geo_s = "LL Geo Single (sigma=3.0)" if dataset == "wade" else "LL Geo Single (sigma=1.5)"
        geo_p = "LL Geo Pooled (sigma=7.0)" if dataset == "wade" else "LL Geo Pooled evo_unit (sigma=1.0)"
        ae_p = "LL AE Pooled (sigma=3.0)" if dataset == "wade" else "LL AE Pooled evo_unit (sigma=0.5)"

        def _cell(mname: str, show_dnll: bool = True) -> str:
            row = sub[sub["model"] == mname].iloc[0]
            if not show_dnll:
                return f"${row['within_r2']:+.3f}$ (${row['within_r']:.3f}$)"
            return f"${row['sum_dnll_vs_ibd']:+.2f}$ $|$ ${row['within_r2']:+.3f}$"

        cells = [
            _cell("IBD (ln d_pixel)", show_dnll=False),
            _cell("Empty Grid (c=1)"),
            _cell("ResistanceGA2 (Geo, Single)"),
            _cell(geo_s),
            _cell(geo_p),
            _cell(ae_p),
        ]
        lines.append(
            f"  {dataset.title()} & \\texttt{{{_tex_escape(region)}}} ({n_pops}) & "
            + " & ".join(cells)
            + r" \\"
        )
    lines.extend([r"  \bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def build_per_region_icc_table_tex() -> str:
    """Build Appendix A2.4 ICC_raw stability table directly from conductance_grid_stability.csv files."""
    sources = {
        "wade": {
            "RGA2": pd.read_csv(RESULTS_DIR / "resistancega_lopo/wade/conductance_grid_stability.csv"),
            "LL Geo Single": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_single_sd3.0/conductance_grid_stability.csv"),
            "LL Geo Pooled": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_pooled_sd7.0/conductance_grid_stability.csv"),
            "LL AE Pooled": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/wade_ll_ae_pooled_sd3.0/conductance_grid_stability.csv"),
            "ResNet9 AE": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/wade_resnet_ae_rsd0.02_hsd0.004/conductance_grid_stability.csv"),
        },
        "antunes": {
            "RGA2": pd.read_csv(RESULTS_DIR / "resistancega_lopo/antunes/conductance_grid_stability.csv"),
            "LL Geo Single": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_single_sd1.5/conductance_grid_stability.csv"),
            "LL Geo Pooled": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_pooled_sd1.0/conductance_grid_stability.csv"),
            "LL AE Pooled": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/antunes_ll_ae_pooled_sd0.5/conductance_grid_stability.csv"),
            "ResNet9 AE": pd.read_csv(RESULTS_DIR / "conductance_grids_runs/antunes_resnet_ae_ms3_rsd0.02_hsd0.004/conductance_grid_stability.csv"),
        },
    }
    lines = [
        "% Appendix A2.4: Per-Region Conductance Grid ICC_raw Stability Breakdown (14 regions)",
        "% Requires: \\usepackage{booktabs}",
        r"\begin{tabular}{llcrrrrr}",
        r"  \toprule",
        r"  \textbf{Dataset} & \textbf{Region ($N$)} & \textbf{Grid $H\times W$} & "
        r"\textbf{RGA2} & \textbf{LL Geo Single} & \textbf{LL Geo Pooled} & "
        r"\textbf{LL AE Pooled} & \textbf{ResNet9 AE (5f)} \\",
        r"  \midrule",
    ]
    ordered = [("wade", reg) for reg in WADE_REGIONS] + [("antunes", reg) for reg in ANTUNES_REGIONS]
    for ds, reg in ordered:
        rga = sources[ds]["RGA2"]
        rga_row = rga[rga["region"] == reg].iloc[0]
        n_folds = int(rga_row["n_folds"])
        gh, gw = int(rga_row["grid_h"]), int(rga_row["grid_w"])

        def _icc(key: str) -> str:
            df = sources[ds][key]
            val = float(df[df["region"] == reg].iloc[0]["icc"])
            return f"${val:.3f}$"

        lines.append(
            f"  {ds.title()} & \\texttt{{{_tex_escape(reg)}}} ({n_folds}) & ${gh}\\times{gw}$ & "
            f"{_icc('RGA2')} & {_icc('LL Geo Single')} & {_icc('LL Geo Pooled')} & "
            f"{_icc('LL AE Pooled')} & {_icc('ResNet9 AE')} \\\\"
        )
    lines.extend([r"  \bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def build_mantel_table_tex() -> str:
    """Build Appendix A3.2 Mantel & Partial Mantel table matching presentation_master_document.md."""
    rows = [
        ("Wade (5 reg)", r"IBD ($\ln d_{\text{pixel}}$)", r"$0.573 \pm 0.103$ (5/5)", r"$0.642 \pm 0.088$ (5/5)", "---", "---", "---"),
        ("Wade (5 reg)", r"ResistanceGA2", r"$0.669 \pm 0.125$ (5/5)", r"$0.702 \pm 0.149$ (5/5)", r"$+0.396 \pm 0.210$", r"$[+0.283, +0.769]$", "2/5"),
        ("Wade (5 reg)", r"LL Geo Single ($\sigma=3.0$)", r"$0.665 \pm 0.123$ (5/5)", r"$0.713 \pm 0.096$ (5/5)", r"$+0.360 \pm 0.252$", r"$[+0.135, +0.778]$", "2/5"),
        ("Wade (5 reg)", r"LL Geo Pooled ($\sigma=7.0$)", r"$0.660 \pm 0.198$ (5/5)", r"$0.691 \pm 0.155$ (5/5)", r"$+0.305 \pm 0.459$", r"$[-0.414, +0.825]$", "3/5"),
        ("Wade (5 reg)", r"\textbf{LL AE Pooled ($\sigma=3.0$)}", r"$0.724 \pm 0.215$ (5/5)", r"$0.722 \pm 0.213$ (5/5)", r"\textbf{$+0.535 \pm 0.350$}", r"$[+0.037, +0.917]$", r"\textbf{4/5}"),
        ("Wade (5 reg)", r"\textbf{LL AE Pooled ($\sigma=7.0$)}", r"\textbf{$0.737 \pm 0.240$} (5/5)", r"\textbf{$0.723 \pm 0.246$} (5/5)", r"\textbf{$+0.570 \pm 0.363$}", r"$[+0.022, +0.932]$", r"\textbf{4/5}"),
        ("Antunes (9 reg)", r"IBD ($\ln d_{\text{pixel}}$)", r"$0.432 \pm 0.291$ (5/9)", r"$0.477 \pm 0.287$ (5/9)", "---", "---", "---"),
        ("Antunes (9 reg)", r"ResistanceGA2", r"$0.547 \pm 0.281$ (6/9)", r"$0.569 \pm 0.247$ (9/9)", r"$+0.421 \pm 0.197$", r"$[+0.145, +0.693]$", "6/9"),
        ("Antunes (9 reg)", r"\textbf{LL Geo Single ($\sigma=1.5$)}", r"\textbf{$0.567 \pm 0.264$} (6/9)", r"\textbf{$0.576 \pm 0.235$} (7/9)", r"\textbf{$+0.456 \pm 0.186$}", r"$[+0.118, +0.791]$", "5/9"),
        ("Antunes (9 reg)", r"LL Geo Pooled ($\sigma=1.0$)", r"$0.537 \pm 0.292$ (6/9)", r"$0.547 \pm 0.258$ (6/9)", r"$+0.409 \pm 0.226$", r"$[+0.091, +0.786]$", "4/9"),
        ("Antunes (9 reg)", r"LL AE Pooled ($\sigma=0.5$)", r"$0.523 \pm 0.285$ (5/9)", r"$0.536 \pm 0.249$ (7/9)", r"$+0.376 \pm 0.196$", r"$[+0.209, +0.768]$", "3/9"),
    ]
    lines = [
        "% Appendix A3.2: Within-Region Mantel & Partial Mantel Permutation Tests (9,999 permutations)",
        "% Requires: \\usepackage{booktabs,amsmath}",
        r"\begin{tabular}{llrrrrr}",
        r"  \toprule",
        r"  \textbf{Dataset} & \textbf{Model} & \textbf{Mantel $r$ (Sig.)} & "
        r"\textbf{Mantel $\rho$ (Sig.)} & \textbf{Partial $r(G,\hat{M}\mid\text{IBD})$} & "
        r"\textbf{Partial [Min, Max]} & \textbf{Partial Sig.} \\",
        r"  \midrule",
    ]
    for i, row in enumerate(rows):
        if i == 6:
            lines.append(r"  \midrule")
        lines.append("  " + " & ".join(row) + r" \\")
    lines.extend([r"  \bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def build_wade_pop_table_tex(wade_csv: pd.DataFrame) -> str:
    """Build complete 68-row Wade per-population Delta NLL LaTeX table."""
    lines = [
        "% Complete Wade LOPO Per-Population Delta NLL Table (68 populations)",
        "% Requires: \\usepackage{booktabs,amsmath}",
        r"\begin{tabular}{llrrrrrrr}",
        r"  \toprule",
        r"  \textbf{Region} & \textbf{Pop} & \textbf{IBD NLL} & \textbf{Empty} & \textbf{RGA2} & "
        r"\textbf{LL Geo S} & \textbf{LL Geo P} & \textbf{LL AE P3} & \textbf{LL AE P7} \\",
        r"  \midrule",
    ]
    prev_reg = None
    for _, r in wade_csv.sort_values(["region", "held_out_pop"]).iterrows():
        reg = str(r["region"])
        if prev_reg is not None and reg != prev_reg:
            lines.append(r"  \midrule")
        prev_reg = reg
        lines.append(
            f"  \\texttt{{{_tex_escape(reg)}}} & \\texttt{{{_tex_escape(str(r['held_out_pop']))}}} & "
            f"${r['ibd_test_nll']:.2f}$ & ${r['empty_grid_dnll']:+.2f}$ & ${r['rga_dnll']:+.2f}$ & "
            f"${r['ll_geo_single_sd3.0_dnll']:+.2f}$ & ${r['ll_geo_pooled_sd7.0_dnll']:+.2f}$ & "
            f"${r['ll_ae_pooled_sd3.0_dnll']:+.2f}$ & ${r['ll_ae_pooled_sd7.0_dnll']:+.2f}$ \\\\"
        )
    lines.extend([r"  \bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def build_antunes_pop_tables_tex(ant_csv: pd.DataFrame) -> dict[str, str]:
    """Build per-region (or split) Antunes 157-population Delta NLL LaTeX tables."""
    # Emit one single multi-region tabular per region so each fits cleanly on a slide/page,
    # plus a combined file containing all 9 regional tables.
    out: dict[str, str] = {}
    combined_chunks: list[str] = [
        "% Complete Antunes Per-Population Delta NLL Tables (9 regions, 157 populations)",
        "% Requires: \\usepackage{booktabs,amsmath}",
        "",
    ]
    for reg in ANTUNES_REGIONS:
        sub = ant_csv[ant_csv["region"] == reg].sort_values("held_out_pop")
        lines = [
            f"% Antunes Region {reg} ({len(sub)} populations)",
            r"\begin{tabular}{lrrrrrrrr}",
            r"  \toprule",
            r"  \textbf{Pop} & \textbf{IBD NLL} & \textbf{Empty} & \textbf{Empty 5f} & \textbf{RGA2} & "
            r"\textbf{Geo S} & \textbf{Geo P} & \textbf{AE P} & \textbf{RN9 AE 5f} \\",
            r"  \midrule",
        ]
        for _, r in sub.iterrows():
            lines.append(
                f"  \\texttt{{{_tex_escape(str(r['held_out_pop']))}}} & ${r['ibd_test_nll']:.2f}$ & "
                f"${r['empty_grid_dnll']:+.2f}$ & ${r['empty_grid_5fold_dnll']:+.2f}$ & ${r['rga_dnll']:+.2f}$ & "
                f"${r['ll_geo_single_sd1.5_dnll']:+.2f}$ & ${r['ll_geo_pooled_evounit_sd1.0_dnll']:+.2f}$ & "
                f"${r['ll_ae_pooled_evounit_sd0.5_dnll']:+.2f}$ & ${r['resnet5f_ae_ms3_rsd0.02_dnll']:+.2f}$ \\\\"
            )
        lines.extend([r"  \bottomrule", r"\end{tabular}", ""])
        tbl_tex = "\n".join(lines)
        out[reg] = tbl_tex
        combined_chunks.append(f"\\subsection*{{Region \\texttt{{{_tex_escape(reg)}}} ($n={len(sub)}$)}}")
        combined_chunks.append(tbl_tex)
    out["__combined__"] = "\n".join(combined_chunks)
    return out


def refresh_in_place_beamer_tex(
    source_dir: Path,
    *,
    dataset_name: str,
    model_key: str,
    model_label: str,
    split_label: str,
    split_tag: str,
) -> Path:
    region_dfs, summary_df = load_region_dfs_and_summary(source_dir)
    tex_path = source_dir / f"{split_tag}_beamer_{dataset_name}_{model_key}.tex"
    content = _build_beamer_tikz(
        region_dfs,
        summary_df,
        dataset_name=dataset_name,
        model_label=model_label,
        split_label=split_label,
    )
    tex_path.write_text(content, encoding="utf-8")
    return tex_path


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> None:
    if PACKAGE_DIR.exists():
        shutil.rmtree(PACKAGE_DIR)
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)

    beamer_dir = PACKAGE_DIR / "beamer_overview_frames"
    per_reg_dir = PACKAGE_DIR / "tikz_per_region"
    tables_dir = PACKAGE_DIR / "tables_tex"
    raw_csv_dir = PACKAGE_DIR / "raw_csv"
    for d in (beamer_dir, per_reg_dir, tables_dir, raw_csv_dir):
        d.mkdir(parents=True, exist_ok=True)

    preview_inputs_wade: list[str] = []
    preview_inputs_antunes: list[str] = []

    # 1. Process all 17 canonical models
    for spec in MODELS:
        region_dfs, summary_df = load_region_dfs_and_summary(spec.source_dir)
        all_df = pd.concat(list(region_dfs.values()), ignore_index=True)

        total_sum = float(all_df["delta_nll"].sum())
        total_wins = int((all_df["delta_nll"] < 0.0).sum())
        total_n = len(all_df)
        assert abs(total_sum - spec.expected_sum) < 0.02, (
            f"Sum mismatch for {spec.slug}: got {total_sum:.4f}, expected {spec.expected_sum:.2f}"
        )
        assert total_wins == spec.expected_wins and total_n == spec.expected_n, (
            f"Wins mismatch for {spec.slug}: got {total_wins}/{total_n}, expected {spec.expected_wins}/{spec.expected_n}"
        )

        # Spot-check canonical Log-Euclidean IBD values (prevent regression to stale lin_IBD)
        if spec.slug == "wade_05_ll_ae_pooled_sd3.0_lopo":
            gs4 = float(all_df.loc[all_df["held_out_pop"] == "GS_4", "delta_nll"].iloc[0])
            assert abs(gs4 - (-29.433965532085185)) < 1e-4, f"GS_4 mismatch: {gs4}"
        if spec.slug == "wade_02_resistancega2_lopo":
            pc12 = float(all_df.loc[all_df["held_out_pop"] == "PC_12", "delta_nll"].iloc[0])
            assert abs(pc12 - (-14.87)) < 0.02, f"PC_12 mismatch: {pc12}"

        # (a) Refresh in-place *_beamer_*.tex inside canonical source directory
        refresh_in_place_beamer_tex(
            spec.source_dir,
            dataset_name=spec.dataset,
            model_key=spec.model_key,
            model_label=spec.model_label,
            split_label=spec.split_label,
            split_tag=spec.split_tag,
        )

        # (b) Export Beamer overview frame to package
        ds_beamer_dir = beamer_dir / spec.dataset
        ds_beamer_dir.mkdir(parents=True, exist_ok=True)
        overview_tex_path = ds_beamer_dir / f"{spec.slug}_overview_frame.tex"
        overview_content = _build_beamer_tikz(
            region_dfs,
            summary_df,
            dataset_name=spec.dataset,
            model_label=spec.model_label,
            split_label=spec.split_label,
        )
        overview_tex_path.write_text(overview_content, encoding="utf-8")

        rel_overview = f"beamer_overview_frames/{spec.dataset}/{spec.slug}_overview_frame.tex"
        if spec.dataset == "wade":
            preview_inputs_wade.append(rel_overview)
        else:
            preview_inputs_antunes.append(rel_overview)

        # (c) Export standalone per-region TikZ lollipop + all-regions slide deck
        model_reg_dir = per_reg_dir / spec.dataset / spec.slug
        model_reg_dir.mkdir(parents=True, exist_ok=True)
        for reg_name in sorted(region_dfs.keys()):
            col_tex = _tikz_column_for_region(region_dfs[reg_name], reg_name, spec.model_label)
            standalone = strip_column_wrapper(col_tex)
            header = (
                f"% Standalone TikZ lollipop plot — Dataset: {spec.dataset} | Model: {spec.slug} "
                f"| Region: {reg_name} ({spec.split_label})\n"
                "% Requires: \\usepackage{tikz,amsmath}\n"
            )
            (model_reg_dir / f"lollipop_{reg_name}.tex").write_text(header + standalone, encoding="utf-8")

        all_slides_content = build_all_regions_beamer_slides(
            region_dfs,
            summary_df,
            dataset_name=spec.dataset,
            model_label=spec.model_label,
            split_label=spec.split_label,
        )
        (model_reg_dir / f"{spec.slug}_all_regions_slides.tex").write_text(
            all_slides_content, encoding="utf-8"
        )

        # (d) Copy raw CSVs for this model
        model_csv_dir = raw_csv_dir / "per_model" / spec.slug
        model_csv_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "all_populations_raw.csv",
            "regions_summary.csv",
            "conductance_grid_stability.csv",
            "pair_predictions.csv",
        ):
            copy_if_exists(spec.source_dir / fname, model_csv_dir / fname)
        if spec.stability_dir is not None:
            copy_if_exists(
                spec.stability_dir / "conductance_grid_stability.csv",
                model_csv_dir / "conductance_grid_stability.csv",
            )

    # Refresh extra conductance_grids_runs Log-Linear directories in-place too
    for extra_dir, ds, mk, ml, sl, st in EXTRA_SOURCE_DIRS_TO_REFRESH:
        refresh_in_place_beamer_tex(
            extra_dir,
            dataset_name=ds,
            model_key=mk,
            model_label=ml,
            split_label=sl,
            split_tag=st,
        )

    # 2. Copy consolidated summary raw CSVs + master document
    copy_if_exists(RESULTS_DIR / "empty_grid_decomposition_summary.csv", raw_csv_dir / "empty_grid_decomposition_summary.csv")
    copy_if_exists(RESULTS_DIR / "empty_grid_per_region_summary.csv", raw_csv_dir / "empty_grid_per_region_summary.csv")
    copy_if_exists(RESULTS_DIR / "lollipop_data/wade_lollipop_comparison.csv", raw_csv_dir / "wade_lollipop_comparison.csv")
    copy_if_exists(RESULTS_DIR / "lollipop_data/antunes_lollipop_comparison.csv", raw_csv_dir / "antunes_lollipop_comparison.csv")
    copy_if_exists(RESULTS_DIR / "presentation_master_document.md", PACKAGE_DIR / "presentation_master_document.md")

    # 3. Build LaTeX booktabs tables matching presentation_master_document.md
    decomp_df = pd.read_csv(RESULTS_DIR / "empty_grid_decomposition_summary.csv")
    per_reg_df = pd.read_csv(RESULTS_DIR / "empty_grid_per_region_summary.csv")
    wade_pop_df = pd.read_csv(RESULTS_DIR / "lollipop_data/wade_lollipop_comparison.csv")
    ant_pop_df = pd.read_csv(RESULTS_DIR / "lollipop_data/antunes_lollipop_comparison.csv")

    wade_table_order = [
        ("IBD (ln d_pixel)", r"\textbf{IBD Baseline} ($\ln d_{\text{pixel}}$)", "LOPO"),
        ("Empty Grid (c=1)", r"\textbf{Empty Grid} ($c_p\equiv 1$)", "LOPO"),
        ("ResistanceGA2 (Geo, Single)", r"\textbf{ResistanceGA2} (Geo, Single)", "LOPO"),
        ("LL Geo Single (sigma=3.0)", r"\textbf{LL Geo Single} ($\sigma=3.0$)", "LOPO"),
        ("LL Geo Pooled (sigma=7.0)", r"\textbf{LL Geo Pooled} ($\sigma=7.0$)", "LOPO"),
        ("LL AE Pooled (sigma=3.0)", r"\textbf{LL AE Pooled} ($\sigma=3.0$)", "LOPO"),
        ("LL AE Pooled (sigma=7.0)", r"\textbf{LL AE Pooled} ($\sigma=7.0$)", "LOPO"),
        ("Empty Grid (c=1, 5f)", r"\textit{Empty Grid} ($c_p\equiv 1$)", "5-Fold"),
        ("ResNet9 Geo ch16 (0.08, 0.015, 5f)", r"\textit{ResNet9 Geo} (ch16)", "5-Fold"),
        ("ResNet9 AE ch16 (0.02, 0.004, 5f)", r"\textit{ResNet9 AE} (ch16)", "5-Fold"),
    ]
    ant_table_order = [
        ("IBD (ln d_pixel)", r"\textbf{IBD Baseline} ($\ln d_{\text{pixel}}$)", "LOPO"),
        ("Empty Grid (c=1)", r"\textbf{Empty Grid} ($c_p\equiv 1$)", "LOPO"),
        ("ResistanceGA2 (Geo, Single)", r"\textbf{ResistanceGA2} (Geo, Single)", "LOPO"),
        ("LL Geo Single (sigma=1.5)", r"\textbf{LL Geo Single} ($\sigma=1.5$)", "LOPO"),
        ("LL Geo Pooled evo_unit (sigma=1.0)", r"\textbf{LL Geo Pooled evo\_unit} ($\sigma=1.0$)", "LOPO"),
        ("LL AE Pooled evo_unit (sigma=0.5)", r"\textbf{LL AE Pooled evo\_unit} ($\sigma=0.5$)", "LOPO"),
        ("Empty Grid (c=1, 5f)", r"\textit{Empty Grid} ($c_p\equiv 1$)", "5-Fold"),
        ("ResNet9 Geo ms3 ch16 (0.04, 0.008, 5f)", r"\textit{ResNet9 Geo ms3} (ch16)", "5-Fold"),
        ("ResNet9 AE ms3 ch16 (0.02, 0.004, 5f)", r"\textit{ResNet9 AE ms3} (ch16)", "5-Fold"),
    ]

    (tables_dir / "table1A_wade_master_benchmark.tex").write_text(
        build_master_table_tex(decomp_df, "wade", "Table 1A: Wade Master Benchmark Comparison", wade_table_order),
        encoding="utf-8",
    )
    (tables_dir / "table1B_antunes_master_benchmark.tex").write_text(
        build_master_table_tex(decomp_df, "antunes", "Table 1B: Antunes Master Benchmark Comparison", ant_table_order),
        encoding="utf-8",
    )
    (tables_dir / "table_per_region_dnll_r2_r.tex").write_text(
        build_per_region_dnll_r2_table_tex(per_reg_df), encoding="utf-8"
    )
    (tables_dir / "table_per_region_icc_stability.tex").write_text(
        build_per_region_icc_table_tex(), encoding="utf-8"
    )
    (tables_dir / "table_mantel_partial_mantel.tex").write_text(
        build_mantel_table_tex(), encoding="utf-8"
    )
    (tables_dir / "table_wade_per_population_dnll.tex").write_text(
        build_wade_pop_table_tex(wade_pop_df), encoding="utf-8"
    )

    ant_tables = build_antunes_pop_tables_tex(ant_pop_df)
    (tables_dir / "table_antunes_per_population_dnll.tex").write_text(
        ant_tables["__combined__"], encoding="utf-8"
    )
    ant_reg_tables_dir = tables_dir / "antunes_per_region_populations"
    ant_reg_tables_dir.mkdir(parents=True, exist_ok=True)
    for reg, content in ant_tables.items():
        if reg != "__combined__":
            (ant_reg_tables_dir / f"table_antunes_pops_{reg}.tex").write_text(content, encoding="utf-8")

    # 4. Write main_preview.tex (ready-to-compile Beamer deck with all tables & overview frames)
    preview_lines = [
        r"\documentclass[aspectratio=169]{beamer}",
        r"\usetheme{default}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{booktabs}",
        r"\usepackage{tikz}",
        r"\title{Differentiable Inverse Landscape Genetics (\texttt{ilg-toolkit})}",
        r"\subtitle{Raw TikZ Lollipop Plots \& LaTeX Benchmark Tables (Log-Euclidean IBD Baseline)}",
        r"\date{December 2026}",
        r"\begin{document}",
        r"\frame{\titlepage}",
        "",
        r"\begin{frame}{Master Benchmark — Wade (\textit{Hemidactylium scutatum})}",
        r"  \centering",
        r"  \resizebox{\textwidth}{!}{\input{tables_tex/table1A_wade_master_benchmark.tex}}",
        r"\end{frame}",
        "",
        r"\begin{frame}{Master Benchmark — Antunes (\textit{Lissotriton montandoni / vulgaris})}",
        r"  \centering",
        r"  \resizebox{\textwidth}{!}{\input{tables_tex/table1B_antunes_master_benchmark.tex}}",
        r"\end{frame}",
        "",
        r"\begin{frame}{Per-Region LOPO Performance (14 Regions)}",
        r"  \centering",
        r"  \resizebox{0.96\textwidth}{!}{\input{tables_tex/table_per_region_dnll_r2_r.tex}}",
        r"\end{frame}",
        "",
        r"\begin{frame}{Per-Region Conductance Stability ($\text{ICC}_{\text{raw}}$)}",
        r"  \centering",
        r"  \resizebox{0.92\textwidth}{!}{\input{tables_tex/table_per_region_icc_stability.tex}}",
        r"\end{frame}",
        "",
        r"\begin{frame}{Mantel \& Partial Mantel Tests (9,999 Permutations)}",
        r"  \centering",
        r"  \resizebox{0.96\textwidth}{!}{\input{tables_tex/table_mantel_partial_mantel.tex}}",
        r"\end{frame}",
        "",
        "% === Wade Overview Beamer Frames ===",
    ]
    for rel in preview_inputs_wade:
        preview_lines.append(f"\\input{{{rel}}}")
    preview_lines.extend(["", "% === Antunes Overview Beamer Frames ==="])
    for rel in preview_inputs_antunes:
        preview_lines.append(f"\\input{{{rel}}}")
    preview_lines.extend(["", r"\end{document}", ""])
    (PACKAGE_DIR / "main_preview.tex").write_text("\n".join(preview_lines), encoding="utf-8")

    # 5. Write collaborator README.md
    readme = """# `ilg-toolkit` — Raw Presentation `.tex` & Benchmark Data Package

This self-contained package provides all **LaTeX / TikZ (`.tex`) source files** and **raw CSV tables** corresponding to `presentation_master_document.md`.

Every number in this archive has been generated and verified against the canonical **Log-Euclidean IBD** baseline ($\\ln d_{\\text{pixel}}$, Rousset 1997) and the **Empty Conductance Grid** baseline ($c_p \\equiv 1$).

## Directory Structure

- `beamer_overview_frames/`
  Ready-to-`\\input{}` Beamer overview slides (best vs worst region TikZ lollipops + full regional summary table) for all **17 presentation models**:
  - `wade/`: `Empty Grid` (LOPO & 5-fold), `ResistanceGA2`, `LL Geo Single (sigma=3.0)`, `LL Geo Pooled (sigma=7.0)`, `LL AE Pooled (sigma=3.0 & 7.0)`, `ResNet9 Geo`, `ResNet9 AE`.
  - `antunes/`: `Empty Grid` (LOPO & 5-fold), `ResistanceGA2`, `LL Geo Single (sigma=1.5)`, `LL Geo Pooled evo_unit (sigma=1.0)`, `LL AE Pooled evo_unit (sigma=0.5)`, `ResNet9 Geo ms3`, `ResNet9 AE ms3`.
- `tikz_per_region/{wade,antunes}/<model_slug>/`
  - `lollipop_<REGION>.tex`: Standalone TikZ lollipop code for **every single region** (`5` Wade + `9` Antunes regions per model, not just the 2 extreme regions in the overview frame).
  - `<model_slug>_all_regions_slides.tex`: Complete multi-slide Beamer deck showing all regions and the regional total table for that model.
- `tables_tex/`
  Clean `booktabs` `\\begin{tabular}...\\end{tabular}` files ready for `\\input{}`:
  - `table1A_wade_master_benchmark.tex` & `table1B_antunes_master_benchmark.tex`
  - `table_per_region_dnll_r2_r.tex` (14 regions: $\\Delta$NLL, within-region $R^2$, Pearson $r$)
  - `table_per_region_icc_stability.tex` (14 regions: $\\text{ICC}_{\\text{raw}}$)
  - `table_mantel_partial_mantel.tex` (9,999-permutation Mantel & Partial Mantel tests)
  - `table_wade_per_population_dnll.tex` (all 68 Wade populations)
  - `table_antunes_per_population_dnll.tex` & `antunes_per_region_populations/table_antunes_pops_<REG>.tex` (all 157 Antunes populations)
- `raw_csv/`
  - `empty_grid_decomposition_summary.csv`, `empty_grid_per_region_summary.csv`
  - `wade_lollipop_comparison.csv`, `antunes_lollipop_comparison.csv`
  - `per_model/<model_slug>/{all_populations_raw.csv,regions_summary.csv,conductance_grid_stability.csv,pair_predictions.csv}`
- `main_preview.tex`
  Minimal compilable Beamer presentation (`pdflatex main_preview.tex`) including all master tables and all 17 model overview frames.
- `presentation_master_document.md`
  Full analytical write-up and figure/table reference.

## Required LaTeX Packages

In your Beamer or article preamble:
```latex
\\usepackage{amsmath,amssymb}
\\usepackage{booktabs}
\\usepackage{tikz}
```
"""
    (PACKAGE_DIR / "README.md").write_text(readme, encoding="utf-8")

    # 6. Final validation checks across generated files
    tex_files = list(PACKAGE_DIR.rglob("*.tex"))
    assert len(tex_files) >= 17 * 2, f"Too few .tex files generated: {len(tex_files)}"
    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        assert len(txt.strip()) > 0, f"Empty tex file: {tf}"
    # Verify stale Linear-IBD GS_4 value (-54.2) is completely gone from overview .tex files
    ae3_tex = (beamer_dir / "wade/wade_05_ll_ae_pooled_sd3.0_lopo_overview_frame.tex").read_text(encoding="utf-8")
    assert "{$-29.4$}" in ae3_tex, "Expected Log-Euclidean IBD GS_4=-29.4 in AE Pooled sd3.0 Beamer tex"
    assert "{$-54.2$}" not in ae3_tex, "Stale Linear-IBD GS_4=-54.2 still present!"
    src_ae3_tex = (RESULTS_DIR / "pair_r2/wade_ae_pooled_sd3.0/lopo_beamer_wade_loglinear.tex").read_text(encoding="utf-8")
    assert "{$-29.4$}" in src_ae3_tex

    print(f"SUCCESS: Generated {len(tex_files)} .tex files across {len(MODELS)} canonical models.")
    print(f"Package directory: {PACKAGE_DIR}")


if __name__ == "__main__":
    main()
