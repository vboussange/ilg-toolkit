"""Stability and consistency metrics (ICC) for conductance surfaces and metric embeddings."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def compute_conductance_stability(
    conductance_grids: np.ndarray,
    *,
    floor: float = 1e-12,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    r"""Computes spatial Intraclass Correlation (ICC) across folds/runs of conductance maps.

    Evaluates the centered log-conductance surfaces :math:`\tilde{\eta}_{k,p} =
    \log c_{k,p} - \overline{\log c}_k` and decomposes total variance into
    between-cell consensus variance (``v_space_consensus``) and within-cell
    across-fold variance (``v_fold``):

    .. math::
        \mathrm{ICC} = \frac{v_{\text{space}}}{v_{\text{space}} + v_{\text{fold}}}.

    Args:
        conductance_grids: Array of positive conductance surfaces with shape
            ``(k_folds, height, width)``.
        floor: Positive lower clip before taking ``log``.

    Returns:
        Tuple ``(metrics, centered_log_c, consensus_mean, consensus_sd)`` where
        ``metrics`` contains ``icc``, ``v_fold``, ``sd_fold_rms``,
        ``v_space_consensus``, ``v_space_mean_fold``, ``mean_pair_pearson``,
        ``min_pair_pearson``, ``mean_pair_spearman``, and ``min_pair_spearman``.
    """
    grids = np.asarray(conductance_grids, dtype=np.float64)
    if grids.ndim != 3:
        raise ValueError(f"Expected (k_folds, height, width) array, got shape {grids.shape}")
    k_folds, h, w = grids.shape
    log_c = np.log(np.clip(grids, floor, None))
    centered = log_c - log_c.mean(axis=(1, 2), keepdims=True)
    consensus_mean = centered.mean(axis=0)
    consensus_sd = (
        centered.std(axis=0, ddof=1) if k_folds > 1 else np.zeros((h, w), dtype=np.float64)
    )

    v_fold = float(np.mean(np.var(centered, axis=0, ddof=1))) if k_folds > 1 else 0.0
    sd_fold_rms = float(np.sqrt(max(v_fold, 0.0)))
    v_space_mean_fold = float(np.mean(np.var(centered, axis=(1, 2))))
    v_space_consensus = float(np.var(consensus_mean))

    denom = v_space_consensus + v_fold
    icc = float(v_space_consensus / denom) if denom > 1e-18 else 0.0

    flat = centered.reshape(k_folds, -1)
    norms = np.linalg.norm(flat, axis=1)
    is_flat = norms < 1e-12
    work = np.zeros_like(flat)
    non_flat = ~is_flat
    if non_flat.any():
        work[non_flat] = flat[non_flat] / norms[non_flat, None]
    corr_mat = np.clip(work @ work.T, -1.0, 1.0)

    if k_folds < 2:
        mean_r = min_r = mean_rho = min_rho = 1.0
    else:
        iu, ju = np.triu_indices(k_folds, k=1)
        pair_r = corr_mat[iu, ju].copy()
        flat_u, flat_v = is_flat[iu], is_flat[ju]
        pair_r[flat_u & flat_v] = 1.0
        pair_r[flat_u ^ flat_v] = 0.0
        mean_r = float(np.mean(pair_r))
        min_r = float(np.min(pair_r))

        pair_rho = []
        for i, j in zip(iu, ju, strict=True):
            if is_flat[i] and is_flat[j]:
                pair_rho.append(1.0)
            elif is_flat[i] or is_flat[j]:
                pair_rho.append(0.0)
            else:
                rho = spearmanr(flat[i], flat[j])[0]
                pair_rho.append(0.0 if not np.isfinite(rho) else float(rho))
        mean_rho = float(np.mean(pair_rho))
        min_rho = float(np.min(pair_rho))

    metrics = {
        "n_folds": float(k_folds),
        "grid_h": float(h),
        "grid_w": float(w),
        "n_cells": float(h * w),
        "v_fold": v_fold,
        "sd_fold_rms": sd_fold_rms,
        "v_space_consensus": v_space_consensus,
        "v_space_mean_fold": v_space_mean_fold,
        "icc": icc,
        "mean_pair_pearson": mean_r,
        "min_pair_pearson": min_r,
        "mean_pair_spearman": mean_rho,
        "min_pair_spearman": min_rho,
    }
    return metrics, centered, consensus_mean, consensus_sd


def compute_embedding_stability(
    embedding_grids: np.ndarray,
    *,
    n_procrustes_iters: int = 8,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Computes Procrustes-aligned ICC for D-dimensional metric embedding grids.

    Aligns each fold's centered embedding grid ``(height * width, dim)`` to the
    running consensus via orthogonal Procrustes :math:`O(D)` before computing
    global ``icc`` and local 4-neighbor metric-distance stability ``icc_local_metric``.

    Args:
        embedding_grids: Array of shape ``(k_folds, height, width, dim)``.
        n_procrustes_iters: Number of iterative Procrustes refinement steps.

    Returns:
        Tuple ``(metrics, consensus_embedding, sd_embedding)``.
    """
    emb = np.asarray(embedding_grids, dtype=np.float64)
    if emb.ndim != 4:
        raise ValueError(f"Expected (k_folds, H, W, D) array, got shape {emb.shape}")
    k_folds, h, w, dim = emb.shape
    flat = emb.reshape(k_folds, h * w, dim)
    centered = flat - flat.mean(axis=1, keepdims=True)
    aligned = centered.copy()

    if k_folds > 1:
        ref = aligned[0].copy()
        for _ in range(n_procrustes_iters):
            new_aligned = np.empty_like(centered)
            for k in range(k_folds):
                cov = centered[k].T @ ref
                u, _, vt = np.linalg.svd(cov, full_matrices=False)
                rot = u @ vt
                new_aligned[k] = centered[k] @ rot
            aligned = new_aligned
            ref = aligned.mean(axis=0)

    consensus = aligned.mean(axis=0)
    sd = aligned.std(axis=0, ddof=1) if k_folds > 1 else np.zeros((h * w, dim), dtype=np.float64)

    v_fold = float(np.mean(np.sum(np.var(aligned, axis=0, ddof=1), axis=1))) if k_folds > 1 else 0.0
    v_space = float(np.mean(np.sum(np.square(consensus), axis=1)))
    denom = v_space + v_fold
    icc = float(v_space / denom) if denom > 1e-18 else 0.0

    # Rotation-invariant local 4-neighbor squared Euclidean edge metric stability
    grid_e = centered.reshape(k_folds, h, w, dim)
    dh = np.sum(np.square(grid_e[:, :, 1:, :] - grid_e[:, :, :-1, :]), axis=-1).reshape(k_folds, -1)
    dv = np.sum(np.square(grid_e[:, 1:, :, :] - grid_e[:, :-1, :, :]), axis=-1).reshape(k_folds, -1)
    edges = np.concatenate([dh, dv], axis=1)
    e_var_fold = float(np.mean(np.var(edges, axis=0, ddof=1))) if k_folds > 1 else 0.0
    e_var_space = float(np.var(edges.mean(axis=0)))
    e_denom = e_var_space + e_var_fold
    icc_local = float(e_var_space / e_denom) if e_denom > 1e-18 else 0.0

    metrics = {
        "n_folds": float(k_folds),
        "grid_h": float(h),
        "grid_w": float(w),
        "dim": float(dim),
        "v_fold": v_fold,
        "v_space_consensus": v_space,
        "icc": icc,
        "icc_local_metric": icc_local,
    }
    return metrics, consensus.reshape(h, w, dim), sd.reshape(h, w, dim)
