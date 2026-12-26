"""Build the GEOS dataset (Geo + 30 m topographic slope in degrees / normalized [0, 1])
for all 14 regions (5 Wade + 9 Antunes).

Outputs for each region under data/{wade2025,antunes}/processed_geos/{region}/:
    covariates.tif   (4-band float32: worldcover, elevation, road_density, slope_deg)
    features.npy     (H, W, 15 float32: 14 Geo channels + min-max normalized slope)
    metadata.json    (Geo metadata + slope stats)
    populations.csv  (copied verbatim from processed/{region}/populations.csv)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import rasterio


REPO_ROOT = Path(__file__).resolve().parent.parent

DATASETS = [
    ("wade", REPO_ROOT / "data/wade2025/processed", REPO_ROOT / "data/wade2025/processed_geos",
     ("CWMA", "GSMNP", "ORR", "PCSF", "RRG")),
    ("antunes", REPO_ROOT / "data/antunes/processed", REPO_ROOT / "data/antunes/processed_geos",
     ("D_Lm", "D_Lv", "LU_Lv", "L_Lm", "S_Lm", "S_Lv", "T_Lm", "T_Lv", "U_Lm")),
]


def horn_slope_degrees(elev: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Compute topographic slope in degrees using Horn's 3x3 gradient kernel (edge-padded)."""
    z = np.asarray(elev, dtype=np.float64)
    p = np.pad(z, ((1, 1), (1, 1)), mode="edge")
    # Neighbors:
    # a b c
    # d e f
    # g h i
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, f = p[1:-1, :-2], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]

    dz_dx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * dx)
    dz_dy = ((g + 2.0 * h + i) - (a + 2.0 * b + c)) / (8.0 * dy)
    slope_rad = np.arctan(np.hypot(dz_dx, dz_dy))
    return np.degrees(slope_rad).astype(np.float32)


def main() -> None:
    print(f"{'ds':7s} {'region':6s} {'shape':14s} {'res_m':>6s} | {'min':>5s} {'mean':>5s} {'p95':>5s} {'max':>5s} deg | {'std_norm':>8s}")
    print("-" * 82)
    for ds_name, src_root, dst_root, regions in DATASETS:
        for reg in regions:
            src_dir = src_root / reg
            dst_dir = dst_root / reg
            dst_dir.mkdir(parents=True, exist_ok=True)

            cov_src = src_dir / "covariates.tif"
            with rasterio.open(cov_src) as src:
                cov_data = src.read()  # (3, H, W)
                profile = src.profile.copy()
                dx = abs(float(src.res[0]))
                dy = abs(float(src.res[1]))
                descriptions = src.descriptions or ("worldcover", "elevation", "road_density")

            if cov_data.shape[0] != 3:
                raise ValueError(f"{cov_src}: expected 3 bands, got {cov_data.shape[0]}")
            elev = cov_data[1].astype(np.float64)
            if not np.all(np.isfinite(elev)):
                raise ValueError(f"{cov_src}: non-finite values in elevation!")

            slope_deg = horn_slope_degrees(elev, dx=dx, dy=dy)
            if not np.all(np.isfinite(slope_deg)):
                raise ValueError(f"{cov_src}: non-finite values in computed slope!")

            s_min = float(np.min(slope_deg))
            s_max = float(np.max(slope_deg))
            denom = max(s_max - s_min, 1e-12)
            slope_norm = ((slope_deg - s_min) / denom).astype(np.float32)

            # 1) Write 4-band covariates.tif (worldcover, elevation, road_density, slope [deg])
            cov_out = np.concatenate(
                [cov_data.astype(np.float32), slope_deg[None, :, :]], axis=0
            )
            profile.update(count=4, dtype="float32", compress="deflate")
            with rasterio.open(dst_dir / "covariates.tif", "w", **profile) as dst:
                dst.write(cov_out)
                dst.descriptions = (*descriptions, "slope")

            # 2) Write (H, W, 15) features.npy (14 Geo + min-max normalized slope)
            geo_feats = np.load(src_dir / "features.npy").astype(np.float32)
            if geo_feats.shape[:2] != slope_norm.shape:
                raise ValueError(
                    f"{ds_name}/{reg}: shape mismatch geo_feats={geo_feats.shape[:2]} vs slope={slope_norm.shape}"
                )
            if not np.all(np.isfinite(geo_feats)):
                raise ValueError(f"{ds_name}/{reg}: non-finite values in geo features.npy!")
            geos_feats = np.concatenate([geo_feats, slope_norm[:, :, None]], axis=-1)
            np.save(dst_dir / "features.npy", geos_feats)

            # 3) Write metadata.json
            meta = json.loads((src_dir / "metadata.json").read_text(encoding="utf-8"))
            meta["feature_names"] = [*meta["feature_names"], "slope"]
            meta["shape"] = list(geos_feats.shape)
            meta["feature_source"] = "geos"
            meta["slope_units_raw"] = "degrees"
            meta["slope_method"] = "horn_3x3_edge_padded"
            meta["slope_resolution_m"] = float(dx)
            meta["slope_min_deg"] = s_min
            meta["slope_max_deg"] = s_max
            (dst_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            # 4) Copy populations.csv verbatim
            shutil.copy2(src_dir / "populations.csv", dst_dir / "populations.csv")

            print(
                f"{ds_name:7s} {reg:6s} {str(geos_feats.shape):14s} {dx:6.1f} | "
                f"{s_min:5.2f} {float(np.mean(slope_deg)):5.2f} {float(np.percentile(slope_deg, 95)):5.2f} {s_max:5.2f} deg | "
                f"{float(np.std(slope_norm)):8.4f}"
            )
    print("\nGEOS dataset build complete (14/14 regions, 0 NaN/Inf).")


if __name__ == "__main__":
    main()
