#!/usr/bin/env python3
"""Package raw .npz conductance grids + stability CSVs for collaborator sharing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

REPO_ROOT = Path("/scratch/izar/adelfio/ilg-toolkit")
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = RESULTS_DIR / "collaborator_conductance_grids"

WADE_REGIONS = ["CWMA", "GSMNP", "ORR", "PCSF", "RRG"]
ANTUNES_REGIONS = ["D_Lm", "D_Lv", "LU_Lv", "L_Lm", "S_Lm", "S_Lv", "T_Lm", "T_Lv", "U_Lm"]


@dataclass(frozen=True)
class GridPackageSpec:
    dataset: str
    folder_name: str
    source_dir: Path
    description: str


SPECS: list[GridPackageSpec] = [
    # --- Wade (5 regions each -> 45 .npz) ---
    GridPackageSpec(
        "wade",
        "01_resistancega2_geo_single_lopo",
        RESULTS_DIR / "resistancega_lopo/wade",
        "ResistanceGA2 (Geo 3-band, Single-region, LOPO)",
    ),
    GridPackageSpec(
        "wade",
        "02_ll_geo_single_sd3.0_lopo",
        RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_single_sd3.0",
        "Log-Linear Geo Single (sigma=3.0, LOPO)",
    ),
    GridPackageSpec(
        "wade",
        "03_ll_geo_pooled_sd7.0_lopo",
        RESULTS_DIR / "conductance_grids_runs/wade_ll_geo_pooled_sd7.0",
        "Log-Linear Geo Pooled (sigma=7.0, LOPO)",
    ),
    GridPackageSpec(
        "wade",
        "04_ll_alphaearth_pooled_sd3.0_lopo",
        RESULTS_DIR / "conductance_grids_runs/wade_ll_ae_pooled_sd3.0",
        "Log-Linear AlphaEarth Pooled (sigma=3.0, LOPO)",
    ),
    GridPackageSpec(
        "wade",
        "05_ll_alphaearth_pooled_sd7.0_lopo",
        RESULTS_DIR / "conductance_grids_runs/wade_ll_ae_pooled_sd7.0",
        "Log-Linear AlphaEarth Pooled (sigma=7.0, LOPO)",
    ),
    GridPackageSpec(
        "wade",
        "06_resnet9_geo_ch16_5fold",
        RESULTS_DIR / "conductance_grids_runs/wade_resnet_geo_rsd0.08_hsd0.015",
        "ResNet9 Geo ch16 (rsd=0.08, hsd=0.015, 5-Fold)",
    ),
    GridPackageSpec(
        "wade",
        "07_resnet9_alphaearth_ch16_5fold",
        RESULTS_DIR / "conductance_grids_runs/wade_resnet_ae_rsd0.02_hsd0.004",
        "ResNet9 AlphaEarth ch16 (rsd=0.02, hsd=0.004, 5-Fold)",
    ),
    GridPackageSpec(
        "wade",
        "08_empty_grid_lopo",
        RESULTS_DIR / "conductance_grids_runs/wade_empty_grid_lopo",
        "Empty Conductance Grid baseline (c_p == 1, LOPO)",
    ),
    GridPackageSpec(
        "wade",
        "09_empty_grid_5fold",
        RESULTS_DIR / "conductance_grids_runs/wade_empty_grid_5fold",
        "Empty Conductance Grid baseline (c_p == 1, 5-Fold)",
    ),
    # --- Antunes (9 regions each -> 72 .npz) ---
    GridPackageSpec(
        "antunes",
        "01_resistancega2_geo_single_lopo",
        RESULTS_DIR / "resistancega_lopo/antunes",
        "ResistanceGA2 (Geo 3-band, Single-region, LOPO)",
    ),
    GridPackageSpec(
        "antunes",
        "02_ll_geo_single_sd1.5_lopo",
        RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_single_sd1.5",
        "Log-Linear Geo Single (sigma=1.5, LOPO)",
    ),
    GridPackageSpec(
        "antunes",
        "03_ll_geo_pooled_evounit_sd1.0_lopo",
        RESULTS_DIR / "conductance_grids_runs/antunes_ll_geo_pooled_sd1.0",
        "Log-Linear Geo Pooled by evo_unit (sigma=1.0, LOPO)",
    ),
    GridPackageSpec(
        "antunes",
        "04_ll_alphaearth_pooled_evounit_sd0.5_lopo",
        RESULTS_DIR / "conductance_grids_runs/antunes_ll_ae_pooled_sd0.5",
        "Log-Linear AlphaEarth Pooled by evo_unit (sigma=0.5, LOPO)",
    ),
    GridPackageSpec(
        "antunes",
        "05_resnet9_geo_ms3_ch16_5fold",
        RESULTS_DIR / "conductance_grids_runs/antunes_resnet_geo_ms3_rsd0.04_hsd0.008",
        "ResNet9 Geo ms3 ch16 (rsd=0.04, hsd=0.008, 5-Fold)",
    ),
    GridPackageSpec(
        "antunes",
        "06_resnet9_alphaearth_ms3_ch16_5fold",
        RESULTS_DIR / "conductance_grids_runs/antunes_resnet_ae_ms3_rsd0.02_hsd0.004",
        "ResNet9 AlphaEarth ms3 ch16 (rsd=0.02, hsd=0.004, 5-Fold)",
    ),
    GridPackageSpec(
        "antunes",
        "07_empty_grid_lopo",
        RESULTS_DIR / "conductance_grids_runs/antunes_empty_grid_lopo",
        "Empty Conductance Grid baseline (c_p == 1, LOPO)",
    ),
    GridPackageSpec(
        "antunes",
        "08_empty_grid_5fold",
        RESULTS_DIR / "conductance_grids_runs/antunes_empty_grid_5fold",
        "Empty Conductance Grid baseline (c_p == 1, 5-Fold)",
    ),
]


EXAMPLE_SCRIPT = '''#!/usr/bin/env python3
"""Minimal example showing how to inspect and plot any conductance grid .npz."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def inspect_npz(npz_path: Path, plot_out: Path | None = None) -> None:
    data = np.load(npz_path, allow_pickle=True)
    print(f"File: {npz_path}")
    for key in data.files:
        arr = data[key]
        print(f"  {key:28s} shape={str(arr.shape):16s} dtype={arr.dtype}")

    consensus_log = data["consensus_mean_log"]  # shape (H, W)
    sd_log = data["consensus_sd_log"]  # shape (H, W)
    fold_centered_log = data["centered_log_conductance"]  # shape (K_folds, H, W)
    site_coords = data["site_patch_coords"]  # shape (N_pops, 2) -> (row, col)
    pops = data["sampling_unit_ids"]

    print(
        f"\\nConsensus centered log-conductance: min={consensus_log.min():+.3f}, "
        f"max={consensus_log.max():+.3f}, std={consensus_log.std():.3f}"
    )
    print(f"Number of folds: {fold_centered_log.shape[0]} | Populations: {len(pops)}")

    if plot_out is not None:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        im0 = axes[0].imshow(consensus_log, cmap="RdBu")
        axes[0].scatter(site_coords[:, 1], site_coords[:, 0], c="black", s=22, zorder=5)
        for idx, pid in enumerate(pops):
            axes[0].annotate(str(pid), (site_coords[idx, 1], site_coords[idx, 0]), fontsize=7)
        axes[0].set_title("Consensus centered log-conductance")
        fig.colorbar(im0, ax=axes[0], shrink=0.8)

        im1 = axes[1].imshow(sd_log, cmap="viridis")
        axes[1].set_title("Inter-fold SD (centered log-conductance)")
        fig.colorbar(im1, ax=axes[1], shrink=0.8)

        fig.tight_layout()
        fig.savefig(plot_out, dpi=200)
        plt.close(fig)
        print(f"Saved figure to: {plot_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect an ilg-toolkit conductance grid .npz")
    parser.add_argument(
        "npz_path",
        nargs="?",
        default=str(
            Path(__file__).parent
            / "wade/04_ll_alphaearth_pooled_sd3.0_lopo/conductance_grids/PCSF.npz"
        ),
        help="Path to <REGION>.npz file",
    )
    parser.add_argument("--plot-out", default=None, help="Optional output .png path")
    args = parser.parse_args()
    inspect_npz(Path(args.npz_path), Path(args.plot_out) if args.plot_out else None)


if __name__ == "__main__":
    main()
'''


README_TEXT = """# `ilg-toolkit` — Raw Conductance Grids (`.npz`) & Stability Metrics

This folder contains all **raw conductance grid `.npz` files** and **per-region stability CSVs** for the **17 benchmark models** presented in `presentation_master_document.md` (`9` models on **Wade**, `8` models on **Antunes** — `117` `.npz` files total).

## Folder Structure

- `wade/<model_dir>/` (`5` regions per model: `CWMA`, `GSMNP`, `ORR`, `PCSF`, `RRG`)
- `antunes/<model_dir>/` (`9` regions per model: `D_Lm`, `D_Lv`, `LU_Lv`, `L_Lm`, `S_Lm`, `S_Lv`, `T_Lm`, `T_Lv`, `U_Lm`)
  Inside every `<model_dir>/`:
  - `conductance_grids/<REGION>.npz`: raw per-fold & consensus conductance grids (`32x32`-pixel patches, `960 m x 960 m`)
  - `conductance_grid_stability.csv`: per-region `V_cons`, `V_fold`, `ICC_raw`, pairwise fold Pearson/Spearman correlations
- `conductance_grid_stability_all_models.csv`: combined stability CSV across all 17 models
- `empty_grid_decomposition_summary.csv`: global predictive + stability summary (`Sum ΔNLL` vs Log-Euclidean IBD and vs Empty Grid, `V_cons`, `ICC_raw`, `ICC_shape`, within-region `R²`, `r`, `ρ`)
- `presentation_master_document.md`: full presentation analytical document
- `load_conductance_grids_example.py`: minimal standalone Python script (NumPy + optional Matplotlib) to inspect and plot any `.npz`

## Keys Inside Each `<REGION>.npz`

Every `<REGION>.npz` contains:
- `conductance_grids` `(K_folds, H, W)`: raw predicted cell conductance $c^{(k)}_p > 0$ per CV fold (`resistance_grids` also included for `ResistanceGA2`)
- `centered_log_conductance` `(K_folds, H, W)`: spatially centered log-conductance
  $$\\tilde{\\ell}^{(k)}_p = \\ln c^{(k)}_p - \\frac{1}{|P_g|} \\sum_{q \\in P_g} \\ln c^{(k)}_q$$
  removing the arbitrary global multiplicative scale constant per fold
- `consensus_mean_log` `(H, W)`: cross-fold mean $\\bar{\\ell}_p = \\frac{1}{K_g} \\sum_k \\tilde{\\ell}^{(k)}_p$ (shown in the presentation maps)
- `consensus_sd_log` `(H, W)`: point-wise cross-fold standard deviation of $\\tilde{\\ell}^{(k)}_p$
- `row_coords` `(H,)`, `col_coords` `(W,)`: projected raster cell center coordinates (CRS of the processed dataset)
- `site_patch_coords` `(N_pops, 2)`, `sampling_unit_ids` `(N_pops,)`: `(row_idx, col_idx)` patch coordinates and population IDs
- `folds` `(K_folds,)`, `held_out_pops`: fold index and held-out population ID(s)
- `feature_names`, `patch_size` (`32`), `species`
- `coefficients` `(K_folds, n_features)`, `intercepts` `(K_folds,)`: included for `Log-Linear` models

## Quick Start

```bash
python load_conductance_grids_example.py \\
  wade/04_ll_alphaearth_pooled_sd3.0_lopo/conductance_grids/PCSF.npz \\
  --plot-out pcsf_consensus.png
```
"""


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stability_frames: list[pd.DataFrame] = []
    total_npz = 0

    for spec in SPECS:
        expected_regs = WADE_REGIONS if spec.dataset == "wade" else ANTUNES_REGIONS
        model_out = OUT_DIR / spec.dataset / spec.folder_name
        grids_out = model_out / "conductance_grids"
        grids_out.mkdir(parents=True, exist_ok=True)

        for reg in expected_regs:
            src_npz = spec.source_dir / "conductance_grids" / f"{reg}.npz"
            assert src_npz.is_file(), f"Missing .npz: {src_npz}"
            dst_npz = grids_out / f"{reg}.npz"
            shutil.copy2(src_npz, dst_npz)

            # Verify readability with np.load
            with np.load(dst_npz, allow_pickle=True) as z:
                assert "consensus_mean_log" in z.files, f"Missing consensus_mean_log in {dst_npz}"
                assert "centered_log_conductance" in z.files, f"Missing centered_log_conductance in {dst_npz}"
                assert "conductance_grids" in z.files, f"Missing conductance_grids in {dst_npz}"
            total_npz += 1

        src_stab = spec.source_dir / "conductance_grid_stability.csv"
        assert src_stab.is_file(), f"Missing stability CSV: {src_stab}"
        shutil.copy2(src_stab, model_out / "conductance_grid_stability.csv")
        stab_df = pd.read_csv(src_stab)
        stab_df.insert(0, "package_model", f"{spec.dataset}/{spec.folder_name}")
        stab_df.insert(1, "description", spec.description)
        stability_frames.append(stab_df)

    expected_total = 9 * len(WADE_REGIONS) + 8 * len(ANTUNES_REGIONS)
    assert total_npz == expected_total, f"Expected {expected_total} .npz files, got {total_npz}"

    all_stab = pd.concat(stability_frames, ignore_index=True)
    all_stab.to_csv(OUT_DIR / "conductance_grid_stability_all_models.csv", index=False)

    shutil.copy2(
        RESULTS_DIR / "empty_grid_decomposition_summary.csv",
        OUT_DIR / "empty_grid_decomposition_summary.csv",
    )
    shutil.copy2(
        RESULTS_DIR / "presentation_master_document.md",
        OUT_DIR / "presentation_master_document.md",
    )
    example_path = OUT_DIR / "load_conductance_grids_example.py"
    example_path.write_text(EXAMPLE_SCRIPT, encoding="utf-8")
    (OUT_DIR / "README.md").write_text(README_TEXT, encoding="utf-8")

    print(f"SUCCESS: Verified and packaged {total_npz} .npz conductance grids across {len(SPECS)} models.")
    print(f"Output directory: {OUT_DIR}")


if __name__ == "__main__":
    main()
