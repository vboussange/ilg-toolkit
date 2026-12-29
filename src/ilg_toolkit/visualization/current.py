"""Cumulative current density solver (1 A patch-distributed) with bilinear Galerkin GMG-PCG."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import map_coordinates


def holder_pool_conductance(c: np.ndarray, factor: int, alpha: float) -> np.ndarray:
    """Pools a 2D positive conductance surface by ``factor x factor`` via Hölder power mean."""
    h, w = c.shape
    if h % factor != 0 or w % factor != 0:
        raise ValueError(f"Shape {(h, w)} must be divisible by factor={factor}")
    blk = (
        np.asarray(c, dtype=np.float64)
        .reshape(h // factor, factor, w // factor, factor)
        .transpose(0, 2, 1, 3)
    )
    if abs(alpha) < 1e-3:
        return np.exp(np.log(blk).mean(axis=(2, 3)))
    return np.power(np.mean(np.power(blk, alpha), axis=(2, 3)), 1.0 / alpha)


def build_rook_laplacian(c: np.ndarray) -> sp.csr_matrix:
    """Builds the 4-neighbor (Rook) graph Laplacian with edge weights ``0.5 * (c_u + c_v)``."""
    h, w = c.shape
    n = h * w
    idx = np.arange(n, dtype=np.int32).reshape(h, w)
    u_h, v_h = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    w_h = 0.5 * (c[:, :-1] + c[:, 1:]).ravel()
    u_v, v_v = idx[:-1, :].ravel(), idx[1:, :].ravel()
    w_v = 0.5 * (c[:-1, :] + c[1:, :]).ravel()
    u = np.concatenate([u_h, u_v])
    v = np.concatenate([v_h, v_v])
    weights = np.concatenate([w_h, w_v])
    rows = np.concatenate([u, v, u, v])
    cols = np.concatenate([v, u, u, v])
    vals = np.concatenate([-weights, -weights, weights, weights])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def _make_bilinear_prolongation(h: int, w: int) -> sp.csr_matrix:
    hc, wc = h // 2, w // 2
    ur = np.clip(0.5 * np.arange(h, dtype=np.float64) - 0.25, 0.0, hc - 1.0)
    uc = np.clip(0.5 * np.arange(w, dtype=np.float64) - 0.25, 0.0, wc - 1.0)
    r0 = np.floor(ur).astype(np.int32)
    r1 = np.minimum(r0 + 1, hc - 1)
    wr = ur - r0
    c0 = np.floor(uc).astype(np.int32)
    c1 = np.minimum(c0 + 1, wc - 1)
    wc_f = uc - c0
    rr0, cc0 = np.meshgrid(r0, c0, indexing="ij")
    rr1, cc1 = np.meshgrid(r1, c1, indexing="ij")
    wwr, wwc = np.meshgrid(wr, wc_f, indexing="ij")
    fi = np.arange(h * w, dtype=np.int32)
    rows = np.concatenate([fi, fi, fi, fi])
    cols = np.concatenate(
        [
            (rr0 * wc + cc0).ravel(),
            (rr0 * wc + cc1).ravel(),
            (rr1 * wc + cc0).ravel(),
            (rr1 * wc + cc1).ravel(),
        ]
    )
    vals = np.concatenate(
        [
            ((1.0 - wwr) * (1.0 - wwc)).ravel(),
            ((1.0 - wwr) * wwc).ravel(),
            (wwr * (1.0 - wwc)).ravel(),
            (wwr * wwc).ravel(),
        ]
    )
    return sp.csr_matrix((vals, (rows, cols)), shape=(h * w, hc * wc), dtype=np.float64)


class _GalerkinGMG:
    """Thread-safe Galerkin Geometric Multigrid V-cycle preconditioner (bilinear prolongation)."""

    def __init__(
        self, matrix: sp.csr_matrix, h: int, w: int, n_levels: int, omega: float = 0.72, nu: int = 2
    ):
        self.omega = omega
        self.nu = nu
        self.levels = []
        cur_a, cur_h, cur_w = matrix.tocsr(), h, w
        for _ in range(n_levels):
            if cur_h % 2 != 0 or cur_w % 2 != 0 or min(cur_h, cur_w) < 8:
                break
            diag = cur_a.diagonal()
            inv_d = np.where(diag > 0.0, 1.0 / diag, 0.0)
            p_mat = _make_bilinear_prolongation(cur_h, cur_w)
            r_mat = p_mat.T.tocsr()
            self.levels.append((cur_a, inv_d, p_mat, r_mat))
            cur_a = (r_mat @ cur_a @ p_mat).tocsr()
            cur_h //= 2
            cur_w //= 2
        self.coarse_lu = spla.splu(cur_a.tocsc())
        self._lock = threading.Lock()

    def _vcycle(self, lvl: int, b: np.ndarray) -> np.ndarray:
        if lvl == len(self.levels):
            with self._lock:
                return self.coarse_lu.solve(b)
        a_mat, inv_d, p_mat, r_mat = self.levels[lvl]
        x = np.zeros_like(b)
        for _ in range(self.nu):
            x = x + self.omega * inv_d * (b - a_mat @ x)
        rc = r_mat @ (b - a_mat @ x)
        x = x + p_mat @ self._vcycle(lvl + 1, rc)
        for _ in range(self.nu):
            x = x + self.omega * inv_d * (b - a_mat @ x)
        return x

    def as_preconditioner(self) -> spla.LinearOperator:
        n = self.levels[0][0].shape[0]
        return spla.LinearOperator((n, n), matvec=lambda r: self._vcycle(0, r), dtype=np.float64)


def _accumulate_pairwise_current(
    c: np.ndarray,
    potentials: dict[tuple[int, int], np.ndarray],
    pop_coords: list[tuple[int, int]],
    patch_size: int,
    dx_km: float,
    patch_offset: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, int]:
    h, w = c.shape
    w_h = 0.5 * (c[:, :-1] + c[:, 1:])
    w_v = 0.5 * (c[:-1, :] + c[1:, :])
    inj_map: dict[tuple[int, int], np.ndarray] = {}
    for rc in set(pop_coords):
        arr = np.zeros((h, w), dtype=np.float64)
        rr, cc = rc[0] - patch_offset[0], rc[1] - patch_offset[1]
        r0, r1 = rr * patch_size, (rr + 1) * patch_size
        c0, c1 = cc * patch_size, (cc + 1) * patch_size
        if 0 <= r0 and r1 <= h and 0 <= c0 and c1 <= w:
            arr[r0:r1, c0:c1] = 1.0 / (patch_size * patch_size)
        inj_map[rc] = arr

    i_cum = np.zeros((h, w), dtype=np.float64)
    n_pairs = 0
    for a in range(len(pop_coords)):
        for b in range(a + 1, len(pop_coords)):
            ua, ub = pop_coords[a], pop_coords[b]
            if ua == ub:
                continue
            n_pairs += 1
            v = potentials[ua] - potentials[ub]
            ih = np.abs(w_h * (v[:, :-1] - v[:, 1:]))
            iv = np.abs(w_v * (v[:-1, :] - v[1:, :]))
            node_sum = np.zeros((h, w), dtype=np.float64)
            node_sum[:, :-1] += ih
            node_sum[:, 1:] += ih
            node_sum[:-1, :] += iv
            node_sum[1:, :] += iv
            node_sum += np.abs(inj_map[ua] - inj_map[ub])
            i_cum += 0.5 * node_sum
    return i_cum / dx_km, n_pairs


def compute_cumulative_current_density(
    conductance: np.ndarray,
    patch_coords: Sequence[tuple[int, int]],
    *,
    patch_size: int,
    pixel_size_m: float,
    rtol: float = 1e-6,
    maxiter: int = 200,
    workers: int = 4,
    direct_threshold: int = 25000,
) -> tuple[np.ndarray, dict[tuple[int, int], np.ndarray], int]:
    """Solves 1 A patch-distributed pairwise cumulative current density ``J_cum [A/km]``.

    Uses exact sparse LU for small grids (``H * W <= direct_threshold``) and
    bilinear Galerkin GMG-PCG (thread-safe across unique population patches) for
    large high-resolution grids.

    Args:
        conductance: Positive 2D conductance array ``(H, W)``.
        patch_coords: Coarse-grid ``(row, col)`` patch indices of each population.
        patch_size: Fine pixels per side of one injection patch.
        pixel_size_m: Side length of one pixel in meters (e.g. ``960.0``, ``30.0``, ``10.0``).
        rtol: Conjugate gradient relative tolerance.
        maxiter: Maximum CG iterations per patch solve.
        workers: Number of parallel threads for unique-patch CG solves.
        direct_threshold: Use direct ``splu`` when ``H * W <= direct_threshold``.

    Returns:
        Tuple ``(j_cum, potentials, n_pairs)`` where ``j_cum`` has shape ``(H, W)``
        in ``A/km`` and ``potentials`` maps each unique patch coord to its grounded
        potential grid (reusable as Dirichlet BCs for nested finer zooms).
    """
    c = np.asarray(conductance, dtype=np.float64)
    h, w = c.shape
    pop_coords = [(int(r), int(col)) for r, col in patch_coords]
    unique_rcs = sorted(set(pop_coords))

    lap = build_rook_laplacian(c)
    mask = np.ones(h * w, dtype=np.float64)
    mask[0] = 0.0
    d_mat = sp.diags(mask, format="csr")
    a_mat = (
        d_mat @ lap @ d_mat + sp.csr_matrix(([1.0], ([0], [0])), shape=lap.shape, dtype=np.float64)
    ).tocsr()

    pots: dict[tuple[int, int], np.ndarray] = {}
    if h * w <= direct_threshold:
        lu = spla.splu(a_mat.tocsc())
        for rc in unique_rcs:
            b = np.zeros((h, w), dtype=np.float64)
            b[
                rc[0] * patch_size : (rc[0] + 1) * patch_size,
                rc[1] * patch_size : (rc[1] + 1) * patch_size,
            ] = 1.0 / (patch_size * patch_size)
            b_vec = b.ravel()
            b_vec[0] = 0.0
            pots[rc] = lu.solve(b_vec).reshape(h, w)
    else:
        gmg = _GalerkinGMG(a_mat, h, w, n_levels=5)

        def _solve_one(rc: tuple[int, int]):
            b = np.zeros((h, w), dtype=np.float64)
            b[
                rc[0] * patch_size : (rc[0] + 1) * patch_size,
                rc[1] * patch_size : (rc[1] + 1) * patch_size,
            ] = 1.0 / (patch_size * patch_size)
            b_vec = b.ravel()
            b_vec[0] = 0.0
            v, info = spla.cg(
                a_mat, b_vec, rtol=rtol, atol=0.0, maxiter=maxiter, M=gmg.as_preconditioner()
            )
            rel = float(np.linalg.norm(a_mat @ v - b_vec) / max(np.linalg.norm(b_vec), 1e-12))
            if info != 0 or rel > max(rtol * 2.0, 2e-6):
                raise RuntimeError(f"GMG-PCG failed on patch {rc}: info={info}, rel={rel:.2e}")
            return rc, v.reshape(h, w)

        n_proc = max(1, min(len(unique_rcs), workers))
        if n_proc == 1:
            results = [_solve_one(rc) for rc in unique_rcs]
        else:
            with ThreadPoolExecutor(max_workers=n_proc) as ex:
                results = list(ex.map(_solve_one, unique_rcs))
        pots = dict(results)

    j_cum, n_pairs = _accumulate_pairwise_current(
        c, pots, pop_coords, patch_size, pixel_size_m / 1000.0
    )
    return j_cum, pots, n_pairs


def compute_nested_current_zoom(
    fine_conductance: np.ndarray,
    coarse_potentials: dict[tuple[int, int], np.ndarray],
    patch_coords: Sequence[tuple[int, int]],
    *,
    zoom_r0: int,
    zoom_c0: int,
    zoom_win: int,
    coarse_patch_size: int = 32,
    fine_factor: int = 3,
    fine_pixel_size_m: float = 10.0,
    rtol: float = 1e-6,
    maxiter: int = 200,
    workers: int = 4,
) -> np.ndarray:
    """Computes an exact nested fine-resolution zoom using interpolated coarse Dirichlet BCs."""
    fine_patch = coarse_patch_size * fine_factor
    r0_c_px, c0_c_px = zoom_r0 * coarse_patch_size, zoom_c0 * coarse_patch_size
    r0_f, r1_f = zoom_r0 * fine_patch, (zoom_r0 + zoom_win) * fine_patch
    c0_f, c1_f = zoom_c0 * fine_patch, (zoom_c0 + zoom_win) * fine_patch
    c_win = np.asarray(fine_conductance[r0_f:r1_f, c0_f:c1_f], dtype=np.float64)
    h, w = c_win.shape

    pop_coords = [(int(r), int(col)) for r, col in patch_coords]
    unique_rcs = sorted(set(pop_coords))

    lap = build_rook_laplacian(c_win)
    bmask = np.zeros((h, w), dtype=bool)
    bmask[0, :] = True
    bmask[-1, :] = True
    bmask[:, 0] = True
    bmask[:, -1] = True
    bmask_flat = bmask.ravel()
    d_int = sp.diags((~bmask_flat).astype(np.float64), format="csr")
    a_dir = (d_int @ lap @ d_int + sp.diags(bmask_flat.astype(np.float64), format="csr")).tocsr()
    gmg = _GalerkinGMG(a_dir, h, w, n_levels=6)

    def _border_bc(v_coarse: np.ndarray) -> np.ndarray:
        rr = np.clip(
            r0_c_px + (np.arange(h, dtype=np.float64) - 0.5 * (fine_factor - 1)) / fine_factor,
            0.0,
            v_coarse.shape[0] - 1.0,
        )
        cc = np.clip(
            c0_c_px + (np.arange(w, dtype=np.float64) - 0.5 * (fine_factor - 1)) / fine_factor,
            0.0,
            v_coarse.shape[1] - 1.0,
        )
        bc = np.zeros((h, w), dtype=np.float64)
        bc[0, :] = map_coordinates(v_coarse, [np.full(w, rr[0]), cc], order=1, mode="nearest")
        bc[-1, :] = map_coordinates(v_coarse, [np.full(w, rr[-1]), cc], order=1, mode="nearest")
        bc[:, 0] = map_coordinates(v_coarse, [rr, np.full(h, cc[0])], order=1, mode="nearest")
        bc[:, -1] = map_coordinates(v_coarse, [rr, np.full(h, cc[-1])], order=1, mode="nearest")
        return bc

    def _solve_one(rc: tuple[int, int]):
        bc_vec = np.where(bmask_flat, _border_bc(coarse_potentials[rc]).ravel(), 0.0)
        b_int = np.zeros((h, w), dtype=np.float64)
        if (zoom_r0 < rc[0] < zoom_r0 + zoom_win - 1) and (
            zoom_c0 < rc[1] < zoom_c0 + zoom_win - 1
        ):
            rr = (rc[0] - zoom_r0) * fine_patch
            cc = (rc[1] - zoom_c0) * fine_patch
            b_int[rr : rr + fine_patch, cc : cc + fine_patch] = 1.0 / (fine_patch * fine_patch)
        rhs = np.where(bmask_flat, bc_vec, b_int.ravel() - (lap @ bc_vec))
        v, info = spla.cg(
            a_dir, rhs, x0=bc_vec, rtol=rtol, atol=0.0, maxiter=maxiter, M=gmg.as_preconditioner()
        )
        rel = float(np.linalg.norm(a_dir @ v - rhs) / max(np.linalg.norm(rhs), 1e-12))
        if info != 0 or rel > max(rtol * 2.0, 2e-6):
            raise RuntimeError(f"Nested zoom GMG-PCG failed on {rc}: info={info}, rel={rel:.2e}")
        return rc, v.reshape(h, w)

    n_proc = max(1, min(len(unique_rcs), workers))
    if n_proc == 1:
        results = [_solve_one(rc) for rc in unique_rcs]
    else:
        with ThreadPoolExecutor(max_workers=n_proc) as ex:
            results = list(ex.map(_solve_one, unique_rcs))
    pots_fine = dict(results)
    j_cum, _ = _accumulate_pairwise_current(
        c_win,
        pots_fine,
        pop_coords,
        fine_patch,
        fine_pixel_size_m / 1000.0,
        patch_offset=(zoom_r0, zoom_c0),
    )
    return j_cum
