"""Build deterministic 960 m block-reshuffled null-control datasets.

Applies the EXACT SAME deterministic permutation of 960 m (32x32 pixel) cells
to every modality for each region (14 regions total: 5 Wade + 9 Antunes):
  1. data/{wade2025,antunes}/processed_geos_shuf960/{reg}/         (15 channels)
  2. data/{wade2025,antunes}/processed_alphaearth_shuf960/{reg}/   (64 channels)
  3. results/random_grid/resistancega_geos_shuf960_lopo/surfaces/{ds}/{reg}/surface.tif (4 bands)

Preserves exact marginal distributions and within-960 m block statistics while
destroying spatial/ecological alignment. Permutations saved under:
  results/random_grid/null_shuf960/permutations/{ds}_{reg}_perm.npz
"""

from __future__ import annotations

import gc
import shutil
from pathlib import Path

import numpy as np
import rasterio

REPO = Path(__file__).resolve().parent.parent
PATCH = 32
DATASETS = {
    "wade": (REPO / "data/wade2025", ("CWMA", "GSMNP", "ORR", "PCSF", "RRG")),
    "antunes": (
        REPO / "data/antunes",
        ("D_Lm", "D_Lv", "L_Lm", "LU_Lv", "S_Lm", "S_Lv", "T_Lm", "T_Lv", "U_Lm"),
    ),
}
PERM_DIR = REPO / "results/random_grid/null_shuf960/permutations"
RGA_SRC = REPO / "results/resistancega_geos_lopo/surfaces"
RGA_DST = REPO / "results/random_grid/resistancega_geos_shuf960_lopo/surfaces"


def _shuffle_features(src_dir: Path, dst_dir: Path, perm: np.ndarray, H_c: int, W_c: int) -> float:
    """Shuffle 32x32 blocks of features.npy using perm; return max abs corr of block means."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    arr = np.load(src_dir / "features.npy")
    H, W, C = arr.shape
    assert H == H_c * PATCH and W == W_c * PATCH, f"Shape mismatch {arr.shape} vs ({H_c},{W_c})"
    assert perm.shape == (H_c * W_c,)

    orig_mean = arr.mean(axis=(0, 1), dtype=np.float64)
    orig_std = arr.std(axis=(0, 1), dtype=np.float64)

    blocks = arr.reshape(H_c, PATCH, W_c, PATCH, C).transpose(0, 2, 1, 3, 4).reshape(H_c * W_c, PATCH, PATCH, C)
    bm_orig = blocks.mean(axis=(1, 2), dtype=np.float64)
    shuf_blocks = blocks[perm]
    bm_shuf = shuf_blocks.mean(axis=(1, 2), dtype=np.float64)
    shuf = shuf_blocks.reshape(H_c, W_c, PATCH, PATCH, C).transpose(0, 2, 1, 3, 4).reshape(H, W, C)

    shuf_mean = shuf.mean(axis=(0, 1), dtype=np.float64)
    shuf_std = shuf.std(axis=(0, 1), dtype=np.float64)
    assert np.allclose(orig_mean, shuf_mean, atol=1e-5, rtol=1e-5), f"Mean mismatch in {src_dir}"
    assert np.allclose(orig_std, shuf_std, atol=1e-5, rtol=1e-5), f"Std mismatch in {src_dir}"

    corrs = []
    for c in range(C):
        if np.std(bm_orig[:, c]) > 1e-12:
            corrs.append(abs(float(np.corrcoef(bm_orig[:, c], bm_shuf[:, c])[0, 1])))
    max_r = max(corrs) if corrs else 0.0

    np.save(dst_dir / "features.npy", shuf)
    for fname in ("metadata.json", "populations.csv"):
        if (src_dir / fname).is_file():
            shutil.copy2(src_dir / fname, dst_dir / fname)

    del arr, blocks, shuf_blocks, shuf
    gc.collect()
    return max_r


def _shuffle_rga_surface(src_tif: Path, dst_tif: Path, perm: np.ndarray, H_c: int, W_c: int) -> None:
    dst_tif.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_tif) as src:
        arr = src.read()
        profile = src.profile.copy()
    B, H, W = arr.shape
    assert H == H_c and W == W_c, f"Surface shape mismatch {arr.shape} vs ({H_c},{W_c})"
    assert np.isfinite(arr).all(), f"Non-finite in {src_tif}"
    shuf = arr.reshape(B, H_c * W_c)[:, perm].reshape(B, H_c, W_c)
    for b in range(B):
        assert np.allclose(arr[b].mean(), shuf[b].mean(), atol=1e-5, rtol=1e-5)
        assert np.allclose(arr[b].std(), shuf[b].std(), atol=1e-5, rtol=1e-5)
    with rasterio.open(dst_tif, "w", **profile) as dst:
        dst.write(shuf)


def main() -> None:
    PERM_DIR.mkdir(parents=True, exist_ok=True)
    idx = 0
    for ds, (data_root, regions) in DATASETS.items():
        for reg in regions:
            seed = 42000 + idx
            idx += 1
            geos_src = data_root / "processed_geos" / reg
            ae_src = data_root / "processed_alphaearth" / reg
            geos_dst = data_root / "processed_geos_shuf960" / reg
            ae_dst = data_root / "processed_alphaearth_shuf960" / reg

            f_probe = np.load(geos_src / "features.npy", mmap_mode="r")
            H_c, W_c = f_probe.shape[0] // PATCH, f_probe.shape[1] // PATCH
            n_cells = H_c * W_c

            rng = np.random.default_rng(seed)
            perm = rng.permutation(n_cells).astype(np.int64)
            np.savez_compressed(PERM_DIR / f"{ds}_{reg}_perm.npz", perm=perm, seed=seed, H_c=H_c, W_c=W_c)

            r_geos = _shuffle_features(geos_src, geos_dst, perm, H_c, W_c)
            r_ae = _shuffle_features(ae_src, ae_dst, perm, H_c, W_c)
            _shuffle_rga_surface(
                RGA_SRC / ds / reg / "surface.tif",
                RGA_DST / ds / reg / "surface.tif",
                perm,
                H_c,
                W_c,
            )
            assert r_geos < 0.15 and r_ae < 0.15, f"Unexpectedly high residual corr on {ds}/{reg}: geos={r_geos:.3f}, ae={r_ae:.3f}"
            print(
                f"OK {ds:7s}/{reg:6s} | grid={H_c}x{W_c} ({n_cells:4d} cells) | seed={seed} | "
                f"max|r|_geos={r_geos:.3f} | max|r|_ae={r_ae:.3f}",
                flush=True,
            )
    print("\nALL 14 REGIONS SHUFFLED & VERIFIED!")


if __name__ == "__main__":
    main()
