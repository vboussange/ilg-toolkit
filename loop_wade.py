"""Leave-One-Population-Out (LOPO) benchmark for ilg-toolkit across datasets and models.

Supports:
- Datasets: `wade`, `antunes`, or any custom dataset registered in `DATASET_REGISTRY`
  (or passed via `--processed-dir` and `--fst-dir`).
- Models: `loglinear` (`LogLinearConductance`), `resnet` (`ResNet9Conductance`),
  `unet` (`UNetEmbeddingDistance`).
- Pooling modes: `single` (each region fit independently) or `multi` (complete pooling
  across all regions of the same species while holding out one population in the target region).
- Outputs:
  - Raw per-region CSVs (`lopo_{region}.csv`), combined tidy CSV (`all_populations_raw.csv`),
    and region summary CSV (`regions_summary.csv`).
  - Lollipop plots (`.pdf` and `.png`) matching the presentation style (per-region and overview).
  - Ready-to-use Beamer/TikZ slide (`lopo_beamer_{dataset}_{model}.tex`).
"""

from __future__ import annotations

import argparse
import csv
import gc
import inspect
import json
import math
import random
import warnings
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import final

import coordax as cx
import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import pandas as pd
from scipy.stats import rankdata

warnings.filterwarnings("ignore", message="Sampling units share a vertex")

# IMPORTANTE: abilitare float64 prima di usare ilg_toolkit
jax.config.update("jax_enable_x64", True)

from ilg_toolkit import (
    LandscapeGeneticsModel,
    MLPELoss,
    PairwiseObservations,
    RegionBatch,
    RidgePenalty,
    TargetSpec,
    TrainingConfig,
    fit_calibration_head,
    train,
)
from ilg_toolkit.mlpe.fit import _raw_from_log_variances
from ilg_toolkit.mlpe.likelihood import (
    _apply_saturation_link,
    _mlpe_ml_negative_log_likelihood,
)
from ilg_toolkit.models import (
    AbstractDistanceModel,
    IBDModel,
    LogLinearConductance,
    MicroCNNConductance,
    ResidualMLPConductance,
    ResNet9Conductance,
    UNetEmbeddingDistance,
    UniformConductance,
    initialize_uniform_conductance,
)

try:
    from ilg_toolkit import ResistanceSolverConfig
except ImportError:
    ResistanceSolverConfig = None  # Nuova API di ilg-toolkit: usa `solver=` direttamente

REPO_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DatasetSpec:
    """Paths and default region list for a benchmark dataset."""

    name: str
    processed_dirs: tuple[Path, ...]
    fst_dirs: tuple[Path, ...]
    folds_paths: tuple[Path, ...] = ()
    regions: tuple[str, ...] | None = None
    alphaearth_dirs: tuple[Path, ...] = ()
    geos_dirs: tuple[Path, ...] = ()

    def resolve_processed_dir(self, features: str = "geo") -> Path:
        if features == "alphaearth":
            candidates = self.alphaearth_dirs
        elif features == "geos":
            candidates = self.geos_dirs
        else:
            candidates = self.processed_dirs
        for p in candidates:
            if p.is_dir():
                return p
        if features == "alphaearth":
            raise FileNotFoundError(
                f"AlphaEarth processed directory for dataset {self.name!r} not found in: {candidates}. "
                f"Run: uv run --no-sync python prepare_alphaearth.py --dataset {self.name}"
            )
        if features == "geos":
            raise FileNotFoundError(
                f"GEOS processed directory for dataset {self.name!r} not found in: {candidates}. "
                f"Run: .venv/bin/python scripts/build_geos_dataset.py"
            )
        raise FileNotFoundError(
            f"Processed directory for dataset {self.name!r} not found in: {candidates}"
        )

    def resolve_fst_dir(self) -> Path:
        for p in self.fst_dirs:
            if p.is_dir():
                return p
        raise FileNotFoundError(
            f"FST directory for dataset {self.name!r} not found in: {self.fst_dirs}"
        )

    def resolve_folds_path(self) -> Path | None:
        for p in self.folds_paths:
            if p.is_file():
                return p
        return None


# Registrazione dei dataset (aggiungi qui nuovi dataset in futuro)
DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "wade": DatasetSpec(
        name="wade",
        processed_dirs=(
            REPO_ROOT / "data/wade2025/processed",
            Path("/scratch/izar/adelfio/DeepILG/outputs/benchmark/processed"),
        ),
        fst_dirs=(
            REPO_ROOT / "data/wade2025/fst",
            Path("/scratch/izar/adelfio/DeepILG/data/wade2025/fst"),
        ),
        folds_paths=(
            REPO_ROOT / "data/wade2025/folds.csv",
            Path("/scratch/izar/adelfio/DeepILG/data/wade2025/folds.csv"),
        ),
        regions=("CWMA", "GSMNP", "ORR", "PCSF", "RRG"),
        alphaearth_dirs=(REPO_ROOT / "data/wade2025/processed_alphaearth",),
        geos_dirs=(REPO_ROOT / "data/wade2025/processed_geos",),
    ),
    "antunes": DatasetSpec(
        name="antunes",
        processed_dirs=(REPO_ROOT / "data/antunes/processed",),
        fst_dirs=(REPO_ROOT / "data/antunes/fst",),
        folds_paths=(REPO_ROOT / "data/antunes/folds.csv",),
        # Escludiamo le 3 regioni con <= 4 popolazioni nel CSV (R2R3_Lv=2, R3_Lm=3, R1_Lv=4 -> solo 3 coppie di train)
        regions=(
            "D_Lm",
            "L_Lm",
            "S_Lm",
            "T_Lm",
            "U_Lm",
            "D_Lv",
            "LU_Lv",
            "S_Lv",
            "T_Lv",
        ),
        alphaearth_dirs=(REPO_ROOT / "data/antunes/processed_alphaearth",),
        geos_dirs=(REPO_ROOT / "data/antunes/processed_geos",),
    ),
}


def load_region(
    region_name: str,
    processed_dir: Path,
    fst_csv_path: Path,
) -> tuple[RegionBatch, PairwiseObservations, dict]:
    """Carica una regione dal formato processato (`features.npy`, `populations.csv`, `metadata.json`)."""
    reg_dir = processed_dir / region_name
    features_arr = np.load(reg_dir / "features.npy").astype(np.float64)
    metadata = json.loads((reg_dir / "metadata.json").read_text(encoding="utf-8"))
    feature_names = tuple(metadata["feature_names"])

    with (reg_dir / "populations.csv").open(newline="", encoding="utf-8") as f:
        pop_rows = {row["population_id"]: row for row in csv.DictReader(f)}

    fst_df = pd.read_csv(fst_csv_path, index_col=0)
    pop_ids = tuple(fst_df.index.astype(str))
    grid_positions = np.array(
        [[int(pop_rows[pid]["pixel_row"]), int(pop_rows[pid]["pixel_column"])] for pid in pop_ids],
        dtype=np.int32,
    )

    features_field = cx.field(
        features_arr,
        "row",
        "column",
        cx.LabeledAxis("feature", np.array(feature_names)),
    )
    region = RegionBatch(
        name=region_name,
        features=features_field,
        sampling_unit_ids=pop_ids,
        grid_positions=grid_positions,
    )

    fst_vals = np.clip(fst_df.to_numpy(dtype=np.float64), 0.0, None)
    np.fill_diagonal(fst_vals, 0.0)
    observations = PairwiseObservations(
        sampling_unit_ids=pop_ids,
        values=fst_vals,
        target=TargetSpec("pairwise Fst", units="proportion", transform="odds"),
    )
    return region, observations, metadata


def load_fold_table(
    folds_path: Path | None,
    loaded: dict[str, tuple[RegionBatch, PairwiseObservations, dict]],
    *,
    n_folds: int = 5,
    seed: int = 17,
) -> dict[tuple[str, int], dict[str, set[str]]]:
    """Carica la tabella ``(region, fold) -> {train, validation, test}`` o la genera in memoria."""
    table: dict[tuple[str, int], dict[str, set[str]]] = defaultdict(
        lambda: {"train": set(), "validation": set(), "test": set()}
    )
    if folds_path is not None and folds_path.is_file():
        with folds_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                reg = row["region"].strip()
                if reg not in loaded:
                    continue
                fold = int(row["fold"])
                part = row["partition"].strip().lower()
                pop = row["population_id"].strip()
                if part not in ("train", "validation", "test"):
                    raise ValueError(f"{folds_path}: partition non valida {part!r}")
                table[(reg, fold)][part].add(pop)
        for reg_name, (region, _, _) in loaded.items():
            expected = set(region.sampling_unit_ids)
            for fold in range(n_folds):
                parts = table[(reg_name, fold)]
                assigned = parts["train"] | parts["validation"] | parts["test"]
                if assigned != expected:
                    raise ValueError(
                        f"{folds_path}: assegnazione incompleta per ({reg_name}, fold={fold})"
                    )
        return dict(table)

    rng = random.Random(seed)
    for reg_name, (region, _, _) in loaded.items():
        pops = sorted(region.sampling_unit_ids)
        shuffled = list(pops)
        rng.shuffle(shuffled)
        q, rem = divmod(len(shuffled), n_folds)
        chunks: list[list[str]] = []
        start = 0
        for fold in range(n_folds):
            end = start + q + (1 if fold < rem else 0)
            chunks.append(shuffled[start:end])
            start = end
        for fold in range(n_folds):
            test_set = set(chunks[fold])
            val_set = set(chunks[(fold + 1) % n_folds])
            train_set = set(pops) - test_set - val_set
            table[(reg_name, fold)] = {
                "train": train_set,
                "validation": val_set,
                "test": test_set,
            }
    return dict(table)


def split_pairs_for_fold(
    obs: PairwiseObservations,
    parts: dict[str, set[str]],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Restituisce `(train_pairs, val_pairs, test_pairs)` secondo la convenzione DeepILG."""
    train_set = parts["train"]
    val_set = parts["validation"]
    test_set = parts["test"]
    train_pairs: list[tuple[str, str]] = []
    val_pairs: list[tuple[str, str]] = []
    test_pairs: list[tuple[str, str]] = []
    for pair in obs.observed_pairs:
        a, b = pair
        if a in test_set or b in test_set:
            test_pairs.append(pair)
        elif a in val_set or b in val_set:
            val_pairs.append(pair)
        elif a in train_set and b in train_set:
            train_pairs.append(pair)
    return train_pairs, val_pairs, test_pairs


def _with_species_label(
    region: RegionBatch,
    obs: PairwiseObservations,
    sp_name: str,
) -> tuple[RegionBatch, PairwiseObservations]:
    """Restituisce copia di `region` e `obs` marcata con il nome specie/unità `sp_name`."""
    labeled_region = RegionBatch(
        name=region.name,
        features=region.features,
        sampling_unit_ids=region.sampling_unit_ids,
        grid_positions=region.grid_positions,
        species=(sp_name,) * len(region.sampling_unit_ids),
        individual_based=region.individual_based,
    )
    labeled_obs = PairwiseObservations(
        sampling_unit_ids=obs.sampling_unit_ids,
        values=obs.values,
        target=obs.target,
        species=sp_name,
    )
    return labeled_region, labeled_obs


def evaluate_test_nll(
    model: LandscapeGeneticsModel,
    region: RegionBatch,
    test_obs: PairwiseObservations,
) -> tuple[float, float]:
    """Restituisce `(total_test_nll, mean_test_nll_per_pair)` usando la calibrazione di training."""
    sp = test_obs.species
    cal = model.calibration_head.for_region(region.name, species=sp)
    if (
        model.distance_model.species is not None
        and sp is not None
        and len(model.distance_model.species) > 1
    ):
        distances = model.distance_model.predict(region, {sp: test_obs.observed_pairs})[sp].values
    else:
        distances = model.distance_model.predict(region, test_obs.observed_pairs).values
    if cal.saturation_rate is not None:
        distances = _apply_saturation_link(
            distances,
            cal.saturation_rate,
            scale=cal.saturation_scale,
            kind=cal.saturation_kind,
        )

    (left, right), raw_targets = test_obs.aligned_pairs(region)
    targets = test_obs.target.forward(raw_targets)
    raw_variances = _raw_from_log_variances(
        jnp.log(jnp.array([cal.unit_variance, cal.residual_variance]))
    )

    total_nll = float(
        _mlpe_ml_negative_log_likelihood(
            distances=distances,
            targets=targets,
            left=left,
            right=right,
            n_populations=len(region.sampling_unit_ids),
            fixed_effects=jnp.array([cal.intercept, cal.slope]),
            raw_variances=raw_variances,
            distance_center=cal.distance_center,
            distance_scale=cal.distance_scale,
            min_distance_scale=cal.loss.min_distance_scale,
            variance_floor=0.0,
            jitter=cal.loss.jitter,
        )
    )
    return total_nll, total_nll / len(targets)


# Predizioni lineari a coppia (target vs predizione MLPE a effetti fissi) per R^2 / r / RMSE.
PAIR_PREDICTION_ROWS: list[dict] = []


def evaluate_test_predictions(
    model: LandscapeGeneticsModel,
    region: RegionBatch,
    test_obs: PairwiseObservations,
) -> tuple[np.ndarray, np.ndarray]:
    """Restituisce `(targets_linear, preds_linear)` con la stessa calibrazione di `evaluate_test_nll`.

    `preds_linear = intercept + slope * (d - distance_center) / distance_scale`, identica alla
    definizione usata per ResistanceGA2 in `run_rga_lopo_task.py`.
    """
    sp = test_obs.species
    cal = model.calibration_head.for_region(region.name, species=sp)
    if (
        model.distance_model.species is not None
        and sp is not None
        and len(model.distance_model.species) > 1
    ):
        distances = model.distance_model.predict(region, {sp: test_obs.observed_pairs})[sp].values
    else:
        distances = model.distance_model.predict(region, test_obs.observed_pairs).values
    if cal.saturation_rate is not None:
        distances = _apply_saturation_link(
            distances,
            cal.saturation_rate,
            scale=cal.saturation_scale,
            kind=cal.saturation_kind,
        )
    _, raw_targets = test_obs.aligned_pairs(region)
    targets = np.asarray(test_obs.target.forward(raw_targets), dtype=np.float64)
    d = np.asarray(distances, dtype=np.float64)
    preds = cal.intercept + cal.slope * (d - cal.distance_center) / cal.distance_scale
    return targets, np.asarray(preds, dtype=np.float64)


def _record_pair_predictions(
    *,
    tag: dict,
    ibd_model: LandscapeGeneticsModel,
    ibd_region: RegionBatch,
    ibd_test_obs: PairwiseObservations,
    model: LandscapeGeneticsModel,
    model_region: RegionBatch,
    model_test_obs: PairwiseObservations,
    empty_model: LandscapeGeneticsModel | None = None,
    empty_region: RegionBatch | None = None,
    empty_test_obs: PairwiseObservations | None = None,
) -> None:
    t_ibd, p_ibd = evaluate_test_predictions(ibd_model, ibd_region, ibd_test_obs)
    t_mod, p_mod = evaluate_test_predictions(model, model_region, model_test_obs)
    assert t_ibd.shape == t_mod.shape, "IBD e modello hanno un numero diverso di coppie test"
    p_empty = None
    if empty_model is not None and empty_region is not None and empty_test_obs is not None:
        t_empty, p_empty = evaluate_test_predictions(empty_model, empty_region, empty_test_obs)
        assert t_empty.shape == t_mod.shape, "EmptyGrid e modello hanno un numero diverso di coppie test"
    for k in range(t_mod.size):
        row = {
            **tag,
            "pair_idx": k,
            "target": float(t_mod[k]),
            "pred_ibd": float(p_ibd[k]),
            "pred_model": float(p_mod[k]),
        }
        if p_empty is not None:
            row["pred_empty_grid"] = float(p_empty[k])
        PAIR_PREDICTION_ROWS.append(row)


@final
class _CachedPairwiseDistanceModel(AbstractDistanceModel):
    """Cached pairwise distance matrix model (e.g. for constant empty-grid effective resistances)."""

    distance_matrix: jax.Array
    species: tuple[str, ...] | None = eqx.field(static=True, default=None)
    patch_size: int = eqx.field(static=True, default=32)

    def backbone(self, features: jax.Array) -> jax.Array:
        rows, columns = features.shape[0] // self.patch_size, features.shape[1] // self.patch_size
        return jnp.zeros((rows, columns, 0), dtype=jnp.float64)

    def ecological_distances(
        self,
        latent: jax.Array,
        pairs: tuple[jax.Array, tuple[jax.Array, jax.Array]],
        species_index: int | jax.Array,
    ) -> jax.Array:
        del latent, species_index
        _, (left, right) = pairs
        return self.distance_matrix[left, right]


_EMPTY_GRID_CACHE: dict[
    tuple[str, tuple[int, int], int, str],
    tuple[UniformConductance, _CachedPairwiseDistanceModel, RegionBatch],
] = {}


def _get_cached_empty_grid_baseline(
    raw_region: RegionBatch,
    patch_size: int,
    solver_name: str,
) -> tuple[UniformConductance, _CachedPairwiseDistanceModel, RegionBatch]:
    """Computes once per region the uniform-grid (c_p == 1) resistance matrix and cached model."""
    spatial_shape = (int(raw_region.features.shape[0]), int(raw_region.features.shape[1]))
    cache_key = (raw_region.name, spatial_shape, int(patch_size), str(solver_name))
    cached = _EMPTY_GRID_CACHE.get(cache_key)
    if cached is not None:
        return cached

    empty_cond = UniformConductance(
        patch_size=patch_size,
        grounded=False,
        **_make_solver_kwarg(UniformConductance, solver_name),
    )
    row_axis = raw_region.features.axes.get("row", "row")
    col_axis = raw_region.features.axes.get("column", "column")
    slim_features = cx.field(
        np.zeros((spatial_shape[0], spatial_shape[1], 1), dtype=np.float64),
        row_axis,
        col_axis,
        cx.LabeledAxis("feature", np.array(raw_region.feature_names[:1])),
    )
    slim_region = RegionBatch(
        name=raw_region.name,
        features=slim_features,
        sampling_unit_ids=raw_region.sampling_unit_ids,
        grid_positions=raw_region.grid_positions,
        individual_based=raw_region.individual_based,
    )
    mat = np.nan_to_num(
        np.asarray(empty_cond.predict(slim_region).as_matrix(), dtype=np.float64),
        nan=0.0,
    )
    cached_dist = _CachedPairwiseDistanceModel(
        distance_matrix=jnp.asarray(mat, dtype=jnp.float64),
        patch_size=patch_size,
    )
    result = (empty_cond, cached_dist, slim_region)
    _EMPTY_GRID_CACHE[cache_key] = result
    return result


# Griglie di conduttanza 2D per fold (per analisi stabilità intra-CV e plot ecologici).
CONDUCTANCE_GRID_STORE: dict[str, list[dict]] = defaultdict(list)


def _record_conductance_grid(
    *,
    region_name: str,
    split: str,
    fold: int,
    held_out_pop: str,
    species: str | None,
    eval_region: RegionBatch,
    fitted_dist,
) -> None:
    """Estrae e memorizza la griglia di conduttanza 2D predetta nel fold corrente."""
    if not hasattr(fitted_dist, "conductance_surface"):
        return
    model_species = getattr(fitted_dist, "species", None)
    sp_arg = species if (model_species is not None and species in model_species) else None
    surface_field = fitted_dist.conductance_surface(eval_region, species=sp_arg)
    surface = np.asarray(surface_field.data, dtype=np.float64)

    sp_idx = (
        model_species.index(sp_arg)
        if (model_species is not None and sp_arg is not None)
        else 0
    )
    coefficients = None
    intercept = None
    if hasattr(fitted_dist, "coefficients") and hasattr(fitted_dist, "intercepts"):
        coefficients = np.asarray(fitted_dist.coefficients[sp_idx], dtype=np.float64)
        intercept = float(np.asarray(fitted_dist.intercepts[sp_idx]))
    mlp_w1_norm = (
        float(np.linalg.norm(np.asarray(fitted_dist.hidden_weight, dtype=np.float64)))
        if isinstance(fitted_dist, ResidualMLPConductance)
        else None
    )
    mlp_v2_norm = (
        float(np.linalg.norm(np.asarray(fitted_dist.output_weight[sp_idx], dtype=np.float64)))
        if isinstance(fitted_dist, ResidualMLPConductance)
        else None
    )
    microcnn_alpha = (
        float(np.asarray(fitted_dist.pooling_alpha(sp_idx)))
        if isinstance(fitted_dist, MicroCNNConductance)
        else None
    )
    microcnn_out_norm = (
        float(np.linalg.norm(np.asarray(fitted_dist.output_weight[sp_idx], dtype=np.float64)))
        if isinstance(fitted_dist, MicroCNNConductance)
        else None
    )
    _is_holder_mlp = (
        isinstance(fitted_dist, MicroCNNConductance)
        and (not fitted_dist.use_spatial_conv)
        and fitted_dist.hidden_channels > 0
    )
    mlp_bot_w = (
        np.asarray(
            fitted_dist._normalized_bottleneck()
            * (fitted_dist.spatial_gain * math.sqrt(fitted_dist.in_channels)),
            dtype=np.float64,
        )
        if _is_holder_mlp
        else None
    )
    mlp_bot_b = (
        np.asarray(fitted_dist.bottleneck_bias, dtype=np.float64)
        if _is_holder_mlp
        else None
    )
    mlp_out_w = (
        np.asarray(fitted_dist.output_weight[sp_idx], dtype=np.float64)
        if _is_holder_mlp
        else None
    )

    patch_size = int(getattr(fitted_dist, "patch_size", 1) or 1)
    grid_positions = np.asarray(eval_region.grid_positions, dtype=np.int32)
    site_patch_coords = grid_positions // patch_size
    row_axis = surface_field.axes.get("row")
    col_axis = surface_field.axes.get("column")
    row_coords = (
        np.asarray(row_axis.ticks, dtype=np.float64)
        if hasattr(row_axis, "ticks")
        else np.arange(surface.shape[0], dtype=np.float64)
    )
    col_coords = (
        np.asarray(col_axis.ticks, dtype=np.float64)
        if hasattr(col_axis, "ticks")
        else np.arange(surface.shape[1], dtype=np.float64)
    )

    CONDUCTANCE_GRID_STORE[region_name].append(
        {
            "split": split,
            "fold": int(fold),
            "held_out_pop": held_out_pop,
            "species": sp_arg if sp_arg is not None else species,
            "surface": surface,
            "coefficients": coefficients,
            "intercept": intercept,
            "mlp_w1_norm": mlp_w1_norm,
            "mlp_v2_norm": mlp_v2_norm,
            "microcnn_alpha": microcnn_alpha,
            "microcnn_out_norm": microcnn_out_norm,
            "mlp_bot_w": mlp_bot_w,
            "mlp_bot_b": mlp_bot_b,
            "mlp_out_w": mlp_out_w,
            "patch_size": patch_size,
            "grid_positions": grid_positions,
            "site_patch_coords": site_patch_coords,
            "sampling_unit_ids": tuple(eval_region.sampling_unit_ids),
            "row_coords": row_coords,
            "col_coords": col_coords,
            "feature_names": tuple(eval_region.feature_names),
        }
    )


def _pairwise_corr_summary(centered_rows: np.ndarray, *, use_spearman: bool = False) -> tuple[float, float]:
    """Calcola media e minimo della correlazione a coppie tra fold gestendo mappe piatte senza NaN."""
    k_folds = centered_rows.shape[0]
    if k_folds < 2:
        return 1.0, 1.0
    norms = np.linalg.norm(centered_rows, axis=1)
    is_flat = norms < 1e-12
    work = np.zeros_like(centered_rows, dtype=np.float64)
    if use_spearman:
        if (~is_flat).any():
            ranks = np.apply_along_axis(rankdata, 1, centered_rows[~is_flat])
            ranks_c = ranks - ranks.mean(axis=1, keepdims=True)
            r_norms = np.linalg.norm(ranks_c, axis=1)
            non_flat_idx = np.flatnonzero(~is_flat)
            for local_i, global_i in enumerate(non_flat_idx):
                if r_norms[local_i] < 1e-12:
                    is_flat[global_i] = True
                else:
                    work[global_i] = ranks_c[local_i] / r_norms[local_i]
    else:
        non_flat = ~is_flat
        if non_flat.any():
            work[non_flat] = centered_rows[non_flat] / norms[non_flat, None]

    corr_mat = np.clip(work @ work.T, -1.0, 1.0)
    iu, ju = np.triu_indices(k_folds, k=1)
    pair_vals = corr_mat[iu, ju].copy()
    flat_u = is_flat[iu]
    flat_v = is_flat[ju]
    pair_vals[flat_u & flat_v] = 1.0
    pair_vals[flat_u ^ flat_v] = 0.0
    return float(np.mean(pair_vals)), float(np.min(pair_vals))


def _compute_grid_stability_metrics(
    cond_stack: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Calcola metriche invarianti per scala sulla varianza inter-fold in log-conduttanza centrata."""
    k_folds, grid_h, grid_w = cond_stack.shape
    log_c = np.log(np.maximum(np.asarray(cond_stack, dtype=np.float64), 1e-30))
    centered_log_c = log_c - log_c.mean(axis=(1, 2), keepdims=True)
    consensus_mean = centered_log_c.mean(axis=0)
    consensus_var = (
        centered_log_c.var(axis=0, ddof=1)
        if k_folds > 1
        else np.zeros_like(consensus_mean, dtype=np.float64)
    )
    consensus_sd = np.sqrt(consensus_var)

    v_fold = float(np.mean(consensus_var))
    sd_fold_rms = float(np.sqrt(v_fold))
    v_space_consensus = float(np.mean(consensus_mean ** 2))
    v_space_mean_fold = float(np.mean(centered_log_c ** 2))
    denom = v_space_consensus + v_fold
    icc = float(v_space_consensus / denom) if denom > 1e-18 else 0.0

    flat = centered_log_c.reshape(k_folds, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    mean_r, min_r = _pairwise_corr_summary(flat, use_spearman=False)
    mean_rho, min_rho = _pairwise_corr_summary(flat, use_spearman=True)

    metrics = {
        "n_folds": int(k_folds),
        "grid_h": int(grid_h),
        "grid_w": int(grid_w),
        "n_cells": int(grid_h * grid_w),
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
    return metrics, centered_log_c, consensus_mean, consensus_sd


def _save_conductance_grids_and_stability(
    output_dir: Path,
    *,
    dataset_name: str,
    model_name: str,
    features_source: str,
    pooling: str,
    split_tag: str,
) -> pd.DataFrame | None:
    """Salva `.npz` per regione e `conductance_grid_stability.csv` in `output_dir`."""
    if not CONDUCTANCE_GRID_STORE:
        return None
    grids_dir = output_dir / "conductance_grids"
    grids_dir.mkdir(parents=True, exist_ok=True)
    stability_rows: list[dict] = []

    for reg_name in sorted(CONDUCTANCE_GRID_STORE):
        entries = sorted(CONDUCTANCE_GRID_STORE[reg_name], key=lambda e: int(e["fold"]))
        cond_stack = np.stack([e["surface"] for e in entries], axis=0)
        metrics, centered_log_c, consensus_mean, consensus_sd = _compute_grid_stability_metrics(cond_stack)
        first = entries[0]
        sp_val = "" if first["species"] is None else str(first["species"])
        payload: dict[str, np.ndarray] = {
            "conductance_grids": cond_stack,
            "centered_log_conductance": centered_log_c,
            "consensus_mean_log": consensus_mean,
            "consensus_sd_log": consensus_sd,
            "folds": np.asarray([e["fold"] for e in entries], dtype=np.int32),
            "held_out_pops": np.asarray([e["held_out_pop"] for e in entries]),
            "grid_positions": first["grid_positions"],
            "site_patch_coords": first["site_patch_coords"],
            "sampling_unit_ids": np.asarray(first["sampling_unit_ids"]),
            "row_coords": first["row_coords"],
            "col_coords": first["col_coords"],
            "feature_names": np.asarray(first["feature_names"]),
            "patch_size": np.asarray(first["patch_size"], dtype=np.int32),
            "species": np.asarray(sp_val),
        }
        if all(e["coefficients"] is not None for e in entries):
            payload["coefficients"] = np.stack([e["coefficients"] for e in entries], axis=0)
            payload["intercepts"] = np.asarray([e["intercept"] for e in entries], dtype=np.float64)
        if all(e.get("mlp_w1_norm") is not None for e in entries):
            payload["mlp_w1_norms"] = np.asarray([e["mlp_w1_norm"] for e in entries], dtype=np.float64)
            payload["mlp_v2_norms"] = np.asarray([e["mlp_v2_norm"] for e in entries], dtype=np.float64)
        if all(e.get("microcnn_alpha") is not None for e in entries):
            payload["pooling_alphas"] = np.asarray([e["microcnn_alpha"] for e in entries], dtype=np.float64)
            payload["microcnn_out_norms"] = np.asarray([e["microcnn_out_norm"] for e in entries], dtype=np.float64)
        if all(e.get("mlp_bot_w") is not None for e in entries):
            payload["mlp_bot_w"] = np.stack([e["mlp_bot_w"] for e in entries], axis=0)
            payload["mlp_bot_b"] = np.stack([e["mlp_bot_b"] for e in entries], axis=0)
            payload["mlp_out_w"] = np.stack([e["mlp_out_w"] for e in entries], axis=0)

        np.savez_compressed(grids_dir / f"{reg_name}.npz", **payload)
        stability_rows.append(
            {
                "region": reg_name,
                "species": sp_val,
                "dataset": dataset_name,
                "model": model_name,
                "features": features_source,
                "pooling": pooling,
                "split": split_tag,
                **metrics,
            }
        )

    stability_df = pd.DataFrame(stability_rows)
    stability_df.to_csv(output_dir / "conductance_grid_stability.csv", index=False)
    print("\n--- Stabilità griglie di conduttanza inter-fold ---")
    print(
        stability_df[
            ["region", "n_folds", "v_fold", "v_space_consensus", "icc", "mean_pair_pearson", "mean_pair_spearman"]
        ].to_string(index=False)
    )
    return stability_df


def _make_solver_kwarg(model_cls, solver_name: str):
    """Restituisce il kwarg corretto (`solver=...` nella nuova API, `solver_config=...` nella vecchia)."""
    params = inspect.signature(model_cls.__init__).parameters
    if "solver" in params:
        if solver_name in ("default", "none", None):
            return {"solver": None}  # Usa ResistanceDistance().solver di JAXScape (universale)
        if solver_name == "cudss":
            from jaxscape.solvers import CuDSSSolver
            return {"solver": CuDSSSolver()}
        if solver_name == "amg":
            from jaxscape.solvers import AMJaxCGSolver
            return {"solver": AMJaxCGSolver(rtol=1e-6, atol=1e-6, max_steps=10_000, coarse_solver="pinv")}
        if solver_name == "pyamg":
            from jaxscape.solvers import PyAMGSolver
            return {"solver": PyAMGSolver()}
        return {"solver": None}
    # Fallback per vecchia API pre-pull
    assert ResistanceSolverConfig is not None
    s_name = "amg" if solver_name in ("default", "none") else solver_name
    return {"solver_config": ResistanceSolverConfig(solver=s_name, max_steps=10_000)}


def _select_ll_ungrounded(model):
    return (model.coefficients, model.intercepts)


def _select_ll_grounded(model):
    return (model.coefficients, model.intercepts, model.log_screening)


def _select_mlp_ungrounded(model):
    return (
        model.coefficients,
        model.intercepts,
        model.hidden_weight,
        model.hidden_bias,
        model.output_weight,
    )


def _select_mlp_grounded(model):
    return (
        model.coefficients,
        model.intercepts,
        model.hidden_weight,
        model.hidden_bias,
        model.output_weight,
        model.log_screening,
    )


def _microcnn_direction_residuals(model: MicroCNNConductance) -> jax.Array:
    """Deviazioni elemento-per-elemento di (W_bot, K_dw) dall'ancora iniziale condivisa tra i fold."""
    return model.direction_anchor_residuals()


def _select_microcnn_ungrounded(model):
    return (
        model.coefficients,
        model.intercepts,
        _microcnn_direction_residuals(model),
        model.bottleneck_bias,
        model.depthwise_bias,
        model.output_weight,
        model.raw_alpha,
    )


def _select_microcnn_grounded(model):
    return (
        model.coefficients,
        model.intercepts,
        _microcnn_direction_residuals(model),
        model.bottleneck_bias,
        model.depthwise_bias,
        model.output_weight,
        model.raw_alpha,
        model.log_screening,
    )


def _select_resnet_grounded(model):
    return model.log_screening


def _resnet_conv_and_bias_leaves(model: ResNet9Conductance) -> tuple:
    layers = (
        model.conv1,
        model.residual1.conv1,
        model.residual1.conv2,
        model.conv2,
        model.residual2.conv1,
        model.residual2.conv2,
        model.conv3,
    )
    norms = (
        model.norm1,
        model.residual1.norm1,
        model.residual1.norm2,
        model.norm2,
        model.residual2.norm1,
        model.residual2.norm2,
        model.norm3,
    )
    leaves = [layer.weight for layer in layers]
    leaves.extend(layer.bias for layer in layers if layer.bias is not None)
    leaves.extend(norm.bias for norm in norms if norm.bias is not None)
    return tuple(leaves)


def _resnet_norm_weight_leaves(model: ResNet9Conductance) -> tuple:
    norms = (
        model.norm1,
        model.residual1.norm1,
        model.residual1.norm2,
        model.norm2,
        model.residual2.norm1,
        model.residual2.norm2,
        model.norm3,
    )
    return tuple(norm.weight for norm in norms if norm.weight is not None)


def _make_resnet_penalty(
    *,
    grounded: bool,
    resnet_prior_sd: float | None,
    resnet_head_prior_sd: float | None,
    gamma_prior_sd: float,
    prior_log_gamma: float,
) -> RidgePenalty | None:
    if resnet_prior_sd is None:
        return (
            RidgePenalty(
                prior_sd=gamma_prior_sd,
                where=_select_resnet_grounded,
                prior_mean=prior_log_gamma,
            )
            if grounded
            else None
        )
    head_sd = float(resnet_prior_sd if resnet_head_prior_sd is None else resnet_head_prior_sd)
    bias_sd = max(1.0, float(resnet_prior_sd))
    if grounded:
        def _where(model):
            return (
                _resnet_conv_and_bias_leaves(model),
                _resnet_norm_weight_leaves(model),
                model.output.weight,
                model.output.bias,
                model.log_screening,
            )

        return RidgePenalty(
            prior_sd=(float(resnet_prior_sd), float(resnet_prior_sd), head_sd, bias_sd, float(gamma_prior_sd)),
            where=_where,
            prior_mean=(0.0, 1.0, 0.0, 0.0, float(prior_log_gamma)),
        )

    def _where_ungrounded(model):
        return (
            _resnet_conv_and_bias_leaves(model),
            _resnet_norm_weight_leaves(model),
            model.output.weight,
            model.output.bias,
        )

    return RidgePenalty(
        prior_sd=(float(resnet_prior_sd), float(resnet_prior_sd), head_sd, bias_sd),
        where=_where_ungrounded,
        prior_mean=(0.0, 1.0, 0.0, 0.0),
    )


def _pooling_group_key(meta: dict, pool_by: str) -> str | None:
    if pool_by == "all":
        return "all"
    if pool_by == "species":
        return meta.get("species") or meta.get("evo_unit")
    return meta.get("evo_unit") or meta.get("species")


def _label_neural_params(params):
    """Etichetta i pesi neurali come ``weights`` e gli scalari (`log_screening`, `loss_state`) come ``scalar``."""
    dist_model, loss_state = params

    def _label_dist(path, _leaf):
        if any(getattr(k, "name", None) == "log_screening" for k in path):
            return "scalar"
        return "weights"

    dist_labels = jax.tree_util.tree_map_with_path(_label_dist, dist_model)
    loss_labels = jax.tree.map(lambda _leaf: "scalar", loss_state)
    return (dist_labels, loss_labels)


def build_training_config(
    model_name: str,
    loss: MLPELoss,
    *,
    grounded: bool = False,
    sat_head: bool = False,
    sat_head_type: str = "exp",
    sat_beta_prior_sd: float | None = 1.0,
    initial_gamma: float = 1e-2,
    gamma_prior_sd: float = 2.0,
    coeff_prior_sd: float = 1.5,
    steps: int | None = None,
    learning_rate: float | None = None,
    gamma_lr: float = 2e-2,
    weight_decay: float = 1e-4,
    resnet_prior_sd: float | None = None,
    resnet_head_prior_sd: float | None = None,
    mlp_prior_sd: float | None = None,
    microcnn_prior_sd: float | None = None,
    microcnn_dir_prior_sd: float = 0.20,
    microcnn_alpha_prior_sd: float = 0.20,
    eval_every: int | None = None,
    use_validation: bool = False,
    seed: int = 17,
) -> TrainingConfig:
    """Costruisce la ``TrainingConfig`` una volta sola per riusare la compilazione XLA tra fold."""
    min_screening = 1e-6
    prior_log_gamma = math.log(max(initial_gamma - min_screening, 1e-8))
    if model_name == "loglinear":
        if grounded:
            penalty = RidgePenalty(
                prior_sd=(coeff_prior_sd, 0.01, gamma_prior_sd),
                where=_select_ll_grounded,
                prior_mean=(0.0, 0.0, prior_log_gamma),
            )
        else:
            penalty = RidgePenalty(
                prior_sd=(coeff_prior_sd, 0.01),
                where=_select_ll_ungrounded,
                prior_mean=(0.0, 0.0),
            )
        n_steps = 200 if steps is None else steps
        ev = 25 if eval_every is None else eval_every
        return TrainingConfig(
            loss=loss,
            optimizer=optax.lbfgs(),
            steps=n_steps,
            eval_every=ev,
            gradient_tolerance=1e-6,
            penalty=penalty,
            seed=seed,
            sat_head=sat_head,
            sat_head_type=sat_head_type,
            sat_beta_prior_sd=sat_beta_prior_sd,
        )

    if model_name == "resnet":
        lr = 1e-4 if learning_rate is None else learning_rate
        optimizer = optax.partition(
            {
                "weights": optax.adamw(learning_rate=lr, weight_decay=weight_decay),
                "scalar": optax.adam(learning_rate=gamma_lr),
            },
            _label_neural_params,
        )
        penalty = _make_resnet_penalty(
            grounded=grounded,
            resnet_prior_sd=resnet_prior_sd,
            resnet_head_prior_sd=resnet_head_prior_sd,
            gamma_prior_sd=gamma_prior_sd,
            prior_log_gamma=prior_log_gamma,
        )
        n_steps = 300 if steps is None else steps
        ev = (15 if use_validation else max(1, n_steps)) if eval_every is None else eval_every
        return TrainingConfig(
            loss=loss,
            optimizer=optimizer,
            steps=n_steps,
            eval_every=ev,
            penalty=penalty,
            seed=seed,
            sat_head=sat_head,
            sat_head_type=sat_head_type,
            sat_beta_prior_sd=sat_beta_prior_sd,
        )

    if model_name == "unet":
        lr = 1e-3 if learning_rate is None else learning_rate
        optimizer = optax.partition(
            {
                "weights": optax.adamw(learning_rate=lr, weight_decay=weight_decay),
                "scalar": optax.adam(learning_rate=gamma_lr),
            },
            _label_neural_params,
        )
        n_steps = 300 if steps is None else steps
        ev = (15 if use_validation else max(1, n_steps)) if eval_every is None else eval_every
        return TrainingConfig(
            loss=loss,
            optimizer=optimizer,
            steps=n_steps,
            eval_every=ev,
            seed=seed,
            sat_head=sat_head,
            sat_head_type=sat_head_type,
            sat_beta_prior_sd=sat_beta_prior_sd,
        )

    if model_name == "empty_grid":
        if grounded:
            penalty = RidgePenalty(
                prior_sd=gamma_prior_sd,
                where=_select_resnet_grounded,
                prior_mean=prior_log_gamma,
            )
            n_steps = 100 if steps is None else steps
        else:
            penalty = None
            n_steps = 0
        ev = max(1, n_steps) if eval_every is None else eval_every
        return TrainingConfig(
            loss=loss,
            optimizer=optax.lbfgs(),
            steps=n_steps,
            eval_every=ev,
            gradient_tolerance=1e-6,
            penalty=penalty,
            seed=seed,
            sat_head=sat_head,
            sat_head_type=sat_head_type,
            sat_beta_prior_sd=sat_beta_prior_sd,
        )

    if model_name == "mlp":
        mlp_sd = float(coeff_prior_sd if mlp_prior_sd is None else mlp_prior_sd)
        if grounded:
            penalty = RidgePenalty(
                prior_sd=(coeff_prior_sd, 0.01, mlp_sd, mlp_sd, mlp_sd, gamma_prior_sd),
                where=_select_mlp_grounded,
                prior_mean=(0.0, 0.0, 0.0, 0.0, 0.0, prior_log_gamma),
            )
        else:
            penalty = RidgePenalty(
                prior_sd=(coeff_prior_sd, 0.01, mlp_sd, mlp_sd, mlp_sd),
                where=_select_mlp_ungrounded,
                prior_mean=(0.0, 0.0, 0.0, 0.0, 0.0),
            )
        n_steps = 400 if steps is None else steps
        ev = 25 if eval_every is None else eval_every
        return TrainingConfig(
            loss=loss,
            optimizer=optax.lbfgs(),
            steps=n_steps,
            eval_every=ev,
            gradient_tolerance=1e-6,
            penalty=penalty,
            seed=seed,
            sat_head=sat_head,
            sat_head_type=sat_head_type,
            sat_beta_prior_sd=sat_beta_prior_sd,
        )

    if model_name == "micro_cnn":
        cnn_sd = float(0.10 if microcnn_prior_sd is None else microcnn_prior_sd)
        alpha_sd = float(microcnn_alpha_prior_sd)
        dir_sd = float(microcnn_dir_prior_sd)
        if grounded:
            penalty = RidgePenalty(
                prior_sd=(coeff_prior_sd, 0.01, dir_sd, cnn_sd, cnn_sd, cnn_sd, alpha_sd, gamma_prior_sd),
                where=_select_microcnn_grounded,
                prior_mean=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, prior_log_gamma),
            )
        else:
            penalty = RidgePenalty(
                prior_sd=(coeff_prior_sd, 0.01, dir_sd, cnn_sd, cnn_sd, cnn_sd, alpha_sd),
                where=_select_microcnn_ungrounded,
                prior_mean=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
        n_steps = 400 if steps is None else steps
        ev = 25 if eval_every is None else eval_every
        return TrainingConfig(
            loss=loss,
            optimizer=optax.lbfgs(),
            steps=n_steps,
            eval_every=ev,
            gradient_tolerance=1e-6,
            penalty=penalty,
            seed=seed,
            sat_head=sat_head,
            sat_head_type=sat_head_type,
            sat_beta_prior_sd=sat_beta_prior_sd,
        )

    raise ValueError(
        f"Unknown model {model_name!r}. Choose from: empty_grid, loglinear, mlp, micro_cnn, resnet, unet"
    )


def build_initial_model(
    model_name: str,
    n_features: int,
    patch_size: int,
    solver_name: str,
    loss: MLPELoss,
    train_regions: RegionBatch | list[RegionBatch],
    train_observations: PairwiseObservations | list[PairwiseObservations],
    *,
    grounded: bool = False,
    initial_gamma: float = 1e-2,
    patch_microbatch_size: int | None = None,
    resnet_channels: tuple[int, int, int] = (64, 128, 256),
    mlp_hidden_dim: int = 16,
    microcnn_channels: int = 4,
    microcnn_alpha_max: float = 1.5,
    microcnn_no_spatial: bool = False,
    species: tuple[str, ...] | None = None,
    seed: int = 17,
):
    """Inizializza il modello di distanza per uno specifico fold."""
    key = jax.random.PRNGKey(seed)
    min_screening = 1e-6
    if model_name == "loglinear":
        base_model = LogLinearConductance(
            n_features,
            species=species,
            patch_size=patch_size,
            patch_microbatch_size=patch_microbatch_size,
            grounded=grounded,
            initial_screening=initial_gamma,
            min_screening=min_screening,
            **_make_solver_kwarg(LogLinearConductance, solver_name),
        )
        init_loss = MLPELoss(sat_head=False) if isinstance(loss, MLPELoss) and loss.sat_head else loss
        return initialize_uniform_conductance(
            base_model, train_regions, train_observations, init_loss
        )

    if model_name == "resnet":
        return ResNet9Conductance(
            n_features,
            species=species,
            patch_size=patch_size,
            channels=resnet_channels,
            patch_microbatch_size=patch_microbatch_size,
            grounded=grounded,
            initial_screening=initial_gamma,
            min_screening=min_screening,
            **_make_solver_kwarg(ResNet9Conductance, solver_name),
            key=key,
        )

    if model_name == "unet":
        return UNetEmbeddingDistance(
            n_features,
            species=species,
            patch_size=patch_size,
            patch_microbatch_size=patch_microbatch_size,
            key=key,
        )

    if model_name == "empty_grid":
        return UniformConductance(
            species=species,
            patch_size=patch_size,
            grounded=grounded,
            initial_screening=initial_gamma,
            min_screening=min_screening,
            **_make_solver_kwarg(UniformConductance, solver_name),
        )

    if model_name == "mlp":
        return ResidualMLPConductance(
            n_features,
            hidden_dim=mlp_hidden_dim,
            species=species,
            patch_size=patch_size,
            patch_microbatch_size=patch_microbatch_size,
            grounded=grounded,
            initial_screening=initial_gamma,
            min_screening=min_screening,
            **_make_solver_kwarg(ResidualMLPConductance, solver_name),
            key=key,
        )

    if model_name == "micro_cnn":
        return MicroCNNConductance(
            n_features,
            hidden_channels=microcnn_channels,
            species=species,
            patch_size=patch_size,
            patch_microbatch_size=patch_microbatch_size,
            alpha_max=microcnn_alpha_max,
            spatial_gain=(1.0 if microcnn_no_spatial else 2.5),
            use_spatial_conv=(not microcnn_no_spatial),
            grounded=grounded,
            initial_screening=initial_gamma,
            min_screening=min_screening,
            **_make_solver_kwarg(MicroCNNConductance, solver_name),
            key=key,
        )

    raise ValueError(
        f"Unknown model {model_name!r}. Choose from: empty_grid, loglinear, mlp, micro_cnn, resnet, unet"
    )


def build_model_and_config(
    model_name: str,
    n_features: int,
    patch_size: int,
    solver_name: str,
    loss: MLPELoss,
    train_regions: RegionBatch | list[RegionBatch],
    train_observations: PairwiseObservations | list[PairwiseObservations],
    *,
    grounded: bool = False,
    sat_head: bool = False,
    sat_head_type: str = "exp",
    sat_beta_prior_sd: float | None = 1.0,
    initial_gamma: float = 1e-2,
    gamma_prior_sd: float = 2.0,
    coeff_prior_sd: float = 1.5,
    steps: int | None = None,
    learning_rate: float | None = None,
    gamma_lr: float = 2e-2,
    weight_decay: float = 1e-4,
    resnet_channels: tuple[int, int, int] = (64, 128, 256),
    resnet_prior_sd: float | None = None,
    resnet_head_prior_sd: float | None = None,
    mlp_hidden_dim: int = 16,
    mlp_prior_sd: float | None = None,
    microcnn_channels: int = 4,
    microcnn_prior_sd: float | None = None,
    microcnn_dir_prior_sd: float = 0.20,
    microcnn_alpha_prior_sd: float = 0.20,
    microcnn_alpha_max: float = 1.5,
    microcnn_no_spatial: bool = False,
    eval_every: int | None = None,
    use_validation: bool = False,
    patch_microbatch_size: int | None = None,
    species: tuple[str, ...] | None = None,
    seed: int = 17,
):
    """Inizializza il modello di distanza e la `TrainingConfig` appropriata."""
    init_model = build_initial_model(
        model_name,
        n_features,
        patch_size,
        solver_name,
        loss,
        train_regions,
        train_observations,
        grounded=grounded,
        initial_gamma=initial_gamma,
        patch_microbatch_size=patch_microbatch_size,
        resnet_channels=resnet_channels,
        mlp_hidden_dim=mlp_hidden_dim,
        microcnn_channels=microcnn_channels,
        microcnn_alpha_max=microcnn_alpha_max,
                    microcnn_no_spatial=microcnn_no_spatial,
        species=species,
        seed=seed,
    )
    config = build_training_config(
        model_name,
        loss,
        grounded=grounded,
        sat_head=sat_head,
        sat_head_type=sat_head_type,
        sat_beta_prior_sd=sat_beta_prior_sd,
        initial_gamma=initial_gamma,
        gamma_prior_sd=gamma_prior_sd,
        coeff_prior_sd=coeff_prior_sd,
        steps=steps,
        learning_rate=learning_rate,
        gamma_lr=gamma_lr,
        weight_decay=weight_decay,
        resnet_prior_sd=resnet_prior_sd,
        resnet_head_prior_sd=resnet_head_prior_sd,
        mlp_prior_sd=mlp_prior_sd,
        microcnn_prior_sd=microcnn_prior_sd,
        microcnn_dir_prior_sd=microcnn_dir_prior_sd,
        microcnn_alpha_prior_sd=microcnn_alpha_prior_sd,
        eval_every=eval_every,
        use_validation=use_validation,
        seed=seed,
    )
    return init_model, config


def _read_existing_region_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "delta_nll" not in df.columns and "delta_nll (ll - ibd)" in df.columns:
        df["delta_nll"] = df["delta_nll (ll - ibd)"]
    if "model_test_nll" not in df.columns and "ll_test_nll" in df.columns:
        df["model_test_nll"] = df["ll_test_nll"]
    return df


def _loglinear_diagnostics(fitted_dist, region: RegionBatch) -> tuple[float, float, float]:
    """Restituisce ``(coeff_l2_norm, coeff_max_abs, conductance_sat_pct)`` per LogLinear/ResidualMLP/MicroCNN."""
    if not isinstance(fitted_dist, (LogLinearConductance, ResidualMLPConductance, MicroCNNConductance)):
        return float("nan"), float("nan"), float("nan")
    coeff_vec = np.asarray(fitted_dist.coefficients[0], dtype=np.float64)
    sat_pct = (
        float(np.mean(fitted_dist.is_saturated(fitted_dist.backbone(region.feature_array), 0)))
        * 100.0
    )
    return float(np.linalg.norm(coeff_vec)), float(np.max(np.abs(coeff_vec))), sat_pct


def _microcnn_diagnostics(fitted_dist, sp_idx: int = 0) -> tuple[float, float, float, float]:
    """Restituisce ``(bot_l2, dw_l2, out_l2, pooling_alpha)`` per MicroCNNConductance."""
    if not isinstance(fitted_dist, MicroCNNConductance):
        return float("nan"), float("nan"), float("nan"), float("nan")
    bot_l2 = float(np.linalg.norm(np.asarray(fitted_dist.bottleneck_weight, dtype=np.float64)))
    dw_l2 = float(np.linalg.norm(np.asarray(fitted_dist.depthwise_weight, dtype=np.float64)))
    out_l2 = float(np.linalg.norm(np.asarray(fitted_dist.output_weight[sp_idx], dtype=np.float64)))
    alpha = float(np.asarray(fitted_dist.pooling_alpha(sp_idx)))
    return bot_l2, dw_l2, out_l2, alpha


def _mlp_diagnostics(fitted_dist) -> tuple[float, float, float]:
    """Restituisce ``(mlp_w1_l2_norm, mlp_b1_l2_norm, mlp_v2_l2_norm)`` per ResidualMLPConductance."""
    if not isinstance(fitted_dist, ResidualMLPConductance):
        return float("nan"), float("nan"), float("nan")
    w1_l2 = float(np.linalg.norm(np.asarray(fitted_dist.hidden_weight, dtype=np.float64)))
    b1_l2 = float(np.linalg.norm(np.asarray(fitted_dist.hidden_bias, dtype=np.float64)))
    v2_l2 = float(np.linalg.norm(np.asarray(fitted_dist.output_weight, dtype=np.float64)))
    return w1_l2, b1_l2, v2_l2


def _resnet_diagnostics(fitted_dist) -> tuple[float, float]:
    """Restituisce ``(resnet_head_l2_norm, resnet_backbone_l2_norm)`` per ResNet9Conductance."""
    if not isinstance(fitted_dist, ResNet9Conductance):
        return float("nan"), float("nan")
    head_l2 = float(np.linalg.norm(np.asarray(fitted_dist.output.weight, dtype=np.float64)))
    conv_leaves = [
        np.asarray(x, dtype=np.float64)
        for x in _resnet_conv_and_bias_leaves(fitted_dist)
    ]
    backbone_l2 = float(math.sqrt(sum(float(np.sum(arr * arr)) for arr in conv_leaves)))
    return head_l2, backbone_l2


def run_lopo_region(
    target_region: RegionBatch,
    target_obs: PairwiseObservations,
    *,
    dataset_name: str,
    model_name: str,
    pooling: str = "single",
    features_source: str = "geo",
    grounded: bool = False,
    sat_head: bool = False,
    sat_head_type: str = "exp",
    sat_beta_prior_sd: float | None = 1.0,
    initial_gamma: float = 1e-2,
    gamma_prior_sd: float = 2.0,
    coeff_prior_sd: float = 1.5,
    other_regions: list[tuple[RegionBatch, PairwiseObservations]] | None = None,
    patch_size: int = 32,
    solver: str = "default",
    steps: int | None = None,
    learning_rate: float | None = None,
    gamma_lr: float = 2e-2,
    weight_decay: float = 1e-4,
    resnet_channels: tuple[int, int, int] = (64, 128, 256),
    resnet_prior_sd: float | None = None,
    resnet_head_prior_sd: float | None = None,
    mlp_hidden_dim: int = 16,
    mlp_prior_sd: float | None = None,
    microcnn_channels: int = 4,
    microcnn_prior_sd: float | None = None,
    microcnn_dir_prior_sd: float = 0.20,
    microcnn_alpha_prior_sd: float = 0.20,
    microcnn_alpha_max: float = 1.5,
    microcnn_no_spatial: bool = False,
    eval_every: int | None = None,
    patch_microbatch_size: int | None = None,
    seed: int = 17,
) -> pd.DataFrame:
    """Esegue LOPO su `target_region` (in modalità `single` o `multi` pooling)."""
    loss_ibd = MLPELoss(sat_head=False)
    loss = MLPELoss(
        sat_head=sat_head,
        sat_head_type=sat_head_type,
        sat_beta_prior_sd=sat_beta_prior_sd,
    )
    n_features = len(target_region.feature_names)
    base_config = build_training_config(
        model_name,
        loss,
        grounded=grounded,
        sat_head=sat_head,
        sat_head_type=sat_head_type,
        sat_beta_prior_sd=sat_beta_prior_sd,
        initial_gamma=initial_gamma,
        gamma_prior_sd=gamma_prior_sd,
        coeff_prior_sd=coeff_prior_sd,
        steps=steps,
        learning_rate=learning_rate,
        gamma_lr=gamma_lr,
        weight_decay=weight_decay,
        resnet_prior_sd=resnet_prior_sd,
        resnet_head_prior_sd=resnet_head_prior_sd,
        mlp_prior_sd=mlp_prior_sd,
        microcnn_prior_sd=microcnn_prior_sd,
        microcnn_dir_prior_sd=microcnn_dir_prior_sd,
        microcnn_alpha_prior_sd=microcnn_alpha_prior_sd,
        eval_every=eval_every,
        use_validation=False,
        seed=seed,
    )

    all_pops = target_obs.sampling_unit_ids
    records: list[dict] = []
    empty_cond, cached_empty_dist, slim_region = _get_cached_empty_grid_baseline(
        target_region, patch_size, solver
    )

    for fold_idx, held_out_pop in enumerate(all_pops):
        train_pairs = [pair for pair in target_obs.observed_pairs if held_out_pop not in pair]
        test_pairs = [pair for pair in target_obs.observed_pairs if held_out_pop in pair]

        train_obs = target_obs.select_pairs(train_pairs)
        test_obs = target_obs.select_pairs(test_pairs)

        # --- Baseline 1: IBD (patch_size=1 -> log distanza Euclidea esatta sui pixel senza coppie a d=0) ---
        ibd_dist = IBDModel(patch_size=1)
        ibd_head = fit_calibration_head(target_region, train_obs, ibd_dist, loss=loss_ibd)
        ibd_model = LandscapeGeneticsModel(ibd_dist, ibd_head, target_region.feature_names)
        ibd_nll, ibd_nll_pair = evaluate_test_nll(ibd_model, target_region, test_obs)

        # --- Baseline 2: Griglia vuota uniforme (c_p == 1) per isolare il puro effetto circuit theory ---
        empty_head = fit_calibration_head(slim_region, train_obs, cached_empty_dist, loss=loss_ibd)
        empty_model = LandscapeGeneticsModel(cached_empty_dist, empty_head, slim_region.feature_names)
        empty_nll, empty_nll_pair = evaluate_test_nll(empty_model, slim_region, test_obs)

        # --- Modello target (single-region oppure multi-region complete pooling) ---
        if pooling == "multi" and other_regions:
            train_regs = [target_region] + [r for r, _ in other_regions]
            train_obss = [train_obs] + [o for _, o in other_regions]
        else:
            train_regs = target_region
            train_obss = train_obs

        if model_name == "empty_grid" and not grounded:
            fitted_dist = empty_cond
            converged, steps_completed, selected_step = True, 0, 0
            if not sat_head:
                fitted_head = empty_head
                fitted_model = empty_model
                mod_nll, mod_nll_pair = empty_nll, empty_nll_pair
            else:
                fitted_head = fit_calibration_head(slim_region, train_obs, cached_empty_dist, loss=loss)
                fitted_model = LandscapeGeneticsModel(
                    cached_empty_dist, fitted_head, slim_region.feature_names
                )
                mod_nll, mod_nll_pair = evaluate_test_nll(fitted_model, slim_region, test_obs)
            eval_mod_region = slim_region
        else:
            init_model = build_initial_model(
                model_name,
                n_features,
                patch_size,
                solver,
                loss,
                train_regs,
                train_obss,
                grounded=grounded,
                initial_gamma=initial_gamma,
                patch_microbatch_size=patch_microbatch_size,
                resnet_channels=resnet_channels,
                mlp_hidden_dim=mlp_hidden_dim,
                microcnn_channels=microcnn_channels,
                microcnn_alpha_max=microcnn_alpha_max,
                    microcnn_no_spatial=microcnn_no_spatial,
                seed=(seed if model_name == "micro_cnn" else seed + fold_idx),
            )
            config = replace(base_config, seed=seed + fold_idx)
            state = train(train_regs, train_obss, distance_model=init_model, config=config)
            fitted_dist = state.selected_model.distance_model
            fitted_head = fit_calibration_head(target_region, train_obs, fitted_dist, loss=loss)
            fitted_model = LandscapeGeneticsModel(
                fitted_dist, fitted_head, target_region.feature_names
            )
            mod_nll, mod_nll_pair = evaluate_test_nll(fitted_model, target_region, test_obs)
            eval_mod_region = target_region
            converged = bool(state.converged)
            steps_completed = int(state.step)
            selected_step = int(state.selected_step)

        _record_pair_predictions(
            tag={"split": "lopo", "region": target_region.name, "held_out_pop": held_out_pop, "fold": fold_idx},
            ibd_model=ibd_model,
            ibd_region=target_region,
            ibd_test_obs=test_obs,
            model=fitted_model,
            model_region=eval_mod_region,
            model_test_obs=test_obs,
            empty_model=empty_model,
            empty_region=slim_region,
            empty_test_obs=test_obs,
        )
        _record_conductance_grid(
            region_name=target_region.name,
            split="lopo",
            fold=fold_idx,
            held_out_pop=held_out_pop,
            species=test_obs.species,
            eval_region=target_region,
            fitted_dist=fitted_dist,
        )

        cal = fitted_head.for_region(target_region.name)
        coeff_l2_norm, coeff_max_abs, conductance_sat_pct = _loglinear_diagnostics(
            fitted_dist, target_region
        )
        mlp_w1_l2, mlp_b1_l2, mlp_v2_l2 = _mlp_diagnostics(fitted_dist)
        cnn_bot_l2, cnn_dw_l2, cnn_out_l2, pooling_alpha = _microcnn_diagnostics(fitted_dist, 0)
        resnet_head_l2, resnet_backbone_l2 = _resnet_diagnostics(fitted_dist)
        learned_gamma = (
            float(fitted_dist.screening(0))
            if hasattr(fitted_dist, "screening") and fitted_dist.screening(0) is not None
            else 0.0
        )
        delta_nll = mod_nll - ibd_nll
        delta_nll_vs_empty = mod_nll - empty_nll
        eff_mlp_sd = float(coeff_prior_sd if mlp_prior_sd is None else mlp_prior_sd)
        eff_cnn_sd = float(0.5 if microcnn_prior_sd is None else microcnn_prior_sd)
        records.append({
            "dataset": dataset_name,
            "features": features_source,
            "model": model_name,
            "pooling": pooling,
            "split": "lopo",
            "grounded": grounded,
            "sat_head": sat_head,
            "sat_head_type": sat_head_type if sat_head else "",
            "sat_beta_prior_sd": sat_beta_prior_sd if (sat_head and sat_beta_prior_sd is not None) else float("nan"),
            "coeff_prior_sd": coeff_prior_sd if model_name in ("loglinear", "mlp", "micro_cnn") else float("nan"),
            "coeff_l2_norm": coeff_l2_norm,
            "coeff_max_abs": coeff_max_abs,
            "conductance_sat_pct": conductance_sat_pct,
            "mlp_hidden_dim": mlp_hidden_dim if model_name == "mlp" else float("nan"),
            "mlp_prior_sd": eff_mlp_sd if model_name == "mlp" else float("nan"),
            "mlp_w1_l2_norm": mlp_w1_l2,
            "mlp_b1_l2_norm": mlp_b1_l2,
            "mlp_v2_l2_norm": mlp_v2_l2,
            "microcnn_channels": microcnn_channels if model_name == "micro_cnn" else float("nan"),
            "microcnn_prior_sd": eff_cnn_sd if model_name == "micro_cnn" else float("nan"),
            "microcnn_alpha_prior_sd": microcnn_alpha_prior_sd if model_name == "micro_cnn" else float("nan"),
            "microcnn_bot_l2_norm": cnn_bot_l2,
            "microcnn_dw_l2_norm": cnn_dw_l2,
            "microcnn_out_l2_norm": cnn_out_l2,
            "pooling_alpha": pooling_alpha,
            "resnet_head_l2_norm": resnet_head_l2,
            "resnet_backbone_l2_norm": resnet_backbone_l2,
            "learned_gamma": learned_gamma,
            "sat_beta": cal.sat_beta,
            "sat_scale": cal.saturation_scale,
            "sat_d_max": cal.sat_d_max,
            "sat_alpha": cal.sat_alpha,
            "region": target_region.name,
            "held_out_pop": held_out_pop,
            "n_test_pairs": len(test_pairs),
            "ibd_test_nll": ibd_nll,
            "empty_grid_test_nll": empty_nll,
            "empty_vs_ibd_delta_nll": empty_nll - ibd_nll,
            "model_test_nll": mod_nll,
            "ll_test_nll": mod_nll,  # retrocompatibilità
            "delta_nll": delta_nll,
            "delta_nll (ll - ibd)": delta_nll,  # retrocompatibilità
            "delta_nll_vs_empty": delta_nll_vs_empty,
            "ibd_nll_per_pair": ibd_nll_pair,
            "empty_grid_nll_per_pair": empty_nll_pair,
            "model_nll_per_pair": mod_nll_pair,
            "converged": converged,
            "steps_completed": steps_completed,
            "selected_step": selected_step,
        })
        gamma_str = f" | γ={learned_gamma:.3e}" if grounded else ""
        sat_str = f" | β={cal.sat_beta:.3e}" if sat_head and cal.sat_beta is not None else ""
        mlp_str = f" | |w_lin|={coeff_l2_norm:.2f} |v2|={mlp_v2_l2:.2f}" if model_name == "mlp" else ""
        mcnn_str = (
            f" | |w_lin|={coeff_l2_norm:.2f} |v_out|={cnn_out_l2:.2f} α={pooling_alpha:+.3f}"
            if model_name == "micro_cnn"
            else ""
        )
        print(
            f"[{target_region.name}] Pop {held_out_pop:18s}: IBD NLL={ibd_nll:8.3f} | "
            f"Empty NLL={empty_nll:8.3f} | {model_name} NLL={mod_nll:8.3f} | "
            f"ΔNLL(vs IBD)={delta_nll:+8.3f} | ΔNLL(vs Empty)={delta_nll_vs_empty:+8.3f}{mlp_str}{mcnn_str}{gamma_str}{sat_str}"
        )

    df = pd.DataFrame(records)
    print(f"\n--- Riepilogo LOPO {target_region.name} ({model_name}) ---")
    print(
        df[["ibd_test_nll", "empty_grid_test_nll", "model_test_nll", "delta_nll", "delta_nll_vs_empty"]]
        .agg(["sum", "mean", "median", "std"])
    )
    return df


def run_5fold(
    loaded: dict[str, tuple[RegionBatch, PairwiseObservations, dict]],
    fold_table: dict[tuple[str, int], dict[str, set[str]]],
    output_dir: Path,
    *,
    dataset_name: str,
    model_name: str,
    pooling: str,
    pool_by: str = "evo_unit",
    features_source: str = "geo",
    grounded: bool,
    sat_head: bool,
    sat_head_type: str = "exp",
    sat_beta_prior_sd: float | None = 1.0,
    initial_gamma: float,
    gamma_prior_sd: float,
    coeff_prior_sd: float,
    patch_size: int,
    solver: str,
    steps: int | None,
    learning_rate: float | None,
    gamma_lr: float,
    weight_decay: float,
    eval_every: int | None,
    patch_microbatch_size: int | None,
    seed: int,
    resnet_channels: tuple[int, int, int] = (64, 128, 256),
    resnet_prior_sd: float | None = None,
    resnet_head_prior_sd: float | None = None,
    mlp_hidden_dim: int = 16,
    mlp_prior_sd: float | None = None,
    microcnn_channels: int = 4,
    microcnn_prior_sd: float | None = None,
    microcnn_dir_prior_sd: float = 0.20,
    microcnn_alpha_prior_sd: float = 0.20,
    microcnn_alpha_max: float = 1.5,
    microcnn_no_spatial: bool = False,
    n_folds: int = 5,
    multispecies: bool = False,
    overwrite: bool = False,
) -> dict[str, pd.DataFrame]:
    """Esegue valutazione 5-fold population-holdout in modalità `single` o `multi` pooling."""
    loss_ibd = MLPELoss(sat_head=False)
    loss = MLPELoss(
        sat_head=sat_head,
        sat_head_type=sat_head_type,
        sat_beta_prior_sd=sat_beta_prior_sd,
    )
    use_validation = model_name not in ("loglinear", "mlp", "micro_cnn", "empty_grid")
    region_dfs: dict[str, pd.DataFrame] = {}
    fold_records: list[dict] = []

    def _evaluate_and_record_region(
        reg_name: str,
        fold: int,
        parts: dict[str, set[str]],
        train_obs: PairwiseObservations,
        test_obs_fold: PairwiseObservations,
        fitted_dist,
        state,
        pop_records: list[dict],
    ) -> None:
        raw_region, raw_obs, _ = loaded[reg_name]
        sp_name = train_obs.species
        if sp_name is not None:
            ibd_train_obs = raw_obs.select_pairs(train_obs.observed_pairs)
            ibd_test_obs_fold = raw_obs.select_pairs(test_obs_fold.observed_pairs)
            eval_region, eval_full_obs = _with_species_label(raw_region, raw_obs, sp_name)
        else:
            ibd_train_obs = train_obs
            ibd_test_obs_fold = test_obs_fold
            eval_region, eval_full_obs = raw_region, raw_obs

        ibd_dist = IBDModel(patch_size=1)
        ibd_head = fit_calibration_head(raw_region, ibd_train_obs, ibd_dist, loss=loss_ibd)
        ibd_model = LandscapeGeneticsModel(ibd_dist, ibd_head, raw_region.feature_names)

        empty_cond, cached_empty_dist, slim_region = _get_cached_empty_grid_baseline(
            raw_region, patch_size, solver
        )
        empty_head = fit_calibration_head(slim_region, ibd_train_obs, cached_empty_dist, loss=loss_ibd)
        empty_model = LandscapeGeneticsModel(cached_empty_dist, empty_head, slim_region.feature_names)

        if model_name == "empty_grid" and not grounded and sp_name is None:
            eval_for_mod = slim_region
            obs_for_mod_fold = ibd_test_obs_fold
            obs_for_mod_full = raw_obs
            if not sat_head:
                fitted_head = empty_head
                fitted_model = empty_model
            else:
                fitted_head = fit_calibration_head(
                    slim_region, ibd_train_obs, cached_empty_dist, loss=loss
                )
                fitted_model = LandscapeGeneticsModel(
                    cached_empty_dist, fitted_head, slim_region.feature_names
                )
        else:
            eval_for_mod = eval_region
            obs_for_mod_fold = test_obs_fold
            obs_for_mod_full = eval_full_obs
            fitted_head = fit_calibration_head(eval_region, train_obs, fitted_dist, loss=loss)
            fitted_model = LandscapeGeneticsModel(
                fitted_dist, fitted_head, eval_region.feature_names
            )

        cal = fitted_head.for_region(reg_name, species=sp_name)
        coeff_l2_norm, coeff_max_abs, conductance_sat_pct = _loglinear_diagnostics(
            fitted_dist, eval_region
        )
        mlp_w1_l2, mlp_b1_l2, mlp_v2_l2 = _mlp_diagnostics(fitted_dist)
        resnet_head_l2, resnet_backbone_l2 = _resnet_diagnostics(fitted_dist)
        sp_idx = (
            fitted_dist.species.index(sp_name)
            if (getattr(fitted_dist, "species", None) and sp_name in fitted_dist.species)
            else 0
        )
        cnn_bot_l2, cnn_dw_l2, cnn_out_l2, pooling_alpha = _microcnn_diagnostics(fitted_dist, sp_idx)
        learned_gamma = (
            float(fitted_dist.screening(sp_idx))
            if hasattr(fitted_dist, "screening") and fitted_dist.screening(sp_idx) is not None
            else 0.0
        )

        # Valutazione congiunta sulle coppie test dell'intero fold (senza doppi conteggi)
        fold_ibd_nll, fold_ibd_pair = evaluate_test_nll(ibd_model, raw_region, ibd_test_obs_fold)
        fold_empty_nll, fold_empty_pair = evaluate_test_nll(
            empty_model, slim_region, ibd_test_obs_fold
        )
        fold_mod_nll, fold_mod_pair = evaluate_test_nll(
            fitted_model, eval_for_mod, obs_for_mod_fold
        )
        _record_pair_predictions(
            tag={"split": "5fold", "region": reg_name, "held_out_pop": "", "fold": fold},
            ibd_model=ibd_model,
            ibd_region=raw_region,
            ibd_test_obs=ibd_test_obs_fold,
            model=fitted_model,
            model_region=eval_for_mod,
            model_test_obs=obs_for_mod_fold,
            empty_model=empty_model,
            empty_region=slim_region,
            empty_test_obs=ibd_test_obs_fold,
        )
        _record_conductance_grid(
            region_name=reg_name,
            split="5fold",
            fold=fold,
            held_out_pop="",
            species=sp_name,
            eval_region=eval_region,
            fitted_dist=(empty_cond if (model_name == "empty_grid" and not grounded and sp_name is None) else fitted_dist),
        )
        fold_records.append({
            "dataset": dataset_name,
            "features": features_source,
            "model": model_name,
            "pooling": pooling,
            "split": "5fold",
            "fold": fold,
            "grounded": grounded,
            "sat_head": sat_head,
            "sat_head_type": sat_head_type if sat_head else "",
            "sat_beta_prior_sd": sat_beta_prior_sd if (sat_head and sat_beta_prior_sd is not None) else float("nan"),
            "coeff_prior_sd": coeff_prior_sd if model_name in ("loglinear", "mlp", "micro_cnn") else float("nan"),
            "coeff_l2_norm": coeff_l2_norm,
            "coeff_max_abs": coeff_max_abs,
            "conductance_sat_pct": conductance_sat_pct,
            "mlp_hidden_dim": mlp_hidden_dim if model_name == "mlp" else float("nan"),
            "mlp_prior_sd": float(coeff_prior_sd if mlp_prior_sd is None else mlp_prior_sd) if model_name == "mlp" else float("nan"),
            "mlp_w1_l2_norm": mlp_w1_l2,
            "mlp_b1_l2_norm": mlp_b1_l2,
            "mlp_v2_l2_norm": mlp_v2_l2,
            "microcnn_channels": microcnn_channels if model_name == "micro_cnn" else float("nan"),
            "microcnn_prior_sd": float(0.5 if microcnn_prior_sd is None else microcnn_prior_sd) if model_name == "micro_cnn" else float("nan"),
            "microcnn_alpha_prior_sd": microcnn_alpha_prior_sd if model_name == "micro_cnn" else float("nan"),
            "microcnn_bot_l2_norm": cnn_bot_l2,
            "microcnn_dw_l2_norm": cnn_dw_l2,
            "microcnn_out_l2_norm": cnn_out_l2,
            "pooling_alpha": pooling_alpha,
            "resnet_head_l2_norm": resnet_head_l2,
            "resnet_backbone_l2_norm": resnet_backbone_l2,
            "learned_gamma": learned_gamma,
            "sat_beta": cal.sat_beta,
            "sat_scale": cal.saturation_scale,
            "sat_d_max": cal.sat_d_max,
            "sat_alpha": cal.sat_alpha,
            "region": reg_name,
            "n_test_pops": len(parts["test"]),
            "n_test_pairs": len(test_obs_fold.observed_pairs),
            "ibd_test_nll": fold_ibd_nll,
            "empty_grid_test_nll": fold_empty_nll,
            "empty_vs_ibd_delta_nll": fold_empty_nll - fold_ibd_nll,
            "model_test_nll": fold_mod_nll,
            "delta_nll": fold_mod_nll - fold_ibd_nll,
            "delta_nll_vs_empty": fold_mod_nll - fold_empty_nll,
            "ibd_nll_per_pair": fold_ibd_pair,
            "empty_grid_nll_per_pair": fold_empty_pair,
            "model_nll_per_pair": fold_mod_pair,
            "converged": bool(state.converged),
            "steps_completed": int(state.step),
            "selected_step": int(state.selected_step),
        })

        # Valutazione per singola popolazione held-out in questo fold
        for pop in sorted(parts["test"]):
            pop_pairs = [pair for pair in raw_obs.observed_pairs if pop in pair]
            pop_obs_raw = raw_obs.select_pairs(pop_pairs)
            ibd_nll, ibd_nll_pair = evaluate_test_nll(ibd_model, raw_region, pop_obs_raw)
            empty_nll, empty_nll_pair = evaluate_test_nll(empty_model, slim_region, pop_obs_raw)
            mod_nll, mod_nll_pair = evaluate_test_nll(
                fitted_model, eval_for_mod, obs_for_mod_full.select_pairs(pop_pairs)
            )
            delta_nll = mod_nll - ibd_nll
            delta_nll_vs_empty = mod_nll - empty_nll
            pop_records.append({
                "dataset": dataset_name,
                "features": features_source,
                "model": model_name,
                "pooling": pooling,
                "split": "5fold",
                "fold": fold,
                "grounded": grounded,
                "sat_head": sat_head,
                "sat_head_type": sat_head_type if sat_head else "",
                "sat_beta_prior_sd": sat_beta_prior_sd if (sat_head and sat_beta_prior_sd is not None) else float("nan"),
                "coeff_prior_sd": coeff_prior_sd if model_name in ("loglinear", "mlp") else float("nan"),
                "coeff_l2_norm": coeff_l2_norm,
                "coeff_max_abs": coeff_max_abs,
                "conductance_sat_pct": conductance_sat_pct,
                "mlp_hidden_dim": mlp_hidden_dim if model_name == "mlp" else float("nan"),
                "mlp_prior_sd": float(coeff_prior_sd if mlp_prior_sd is None else mlp_prior_sd) if model_name == "mlp" else float("nan"),
                "mlp_w1_l2_norm": mlp_w1_l2,
                "mlp_b1_l2_norm": mlp_b1_l2,
                "mlp_v2_l2_norm": mlp_v2_l2,
                "resnet_head_l2_norm": resnet_head_l2,
                "resnet_backbone_l2_norm": resnet_backbone_l2,
                "learned_gamma": learned_gamma,
                "sat_beta": cal.sat_beta,
                "sat_scale": cal.saturation_scale,
                "sat_d_max": cal.sat_d_max,
                "sat_alpha": cal.sat_alpha,
                "region": reg_name,
                "held_out_pop": pop,
                "n_test_pairs": len(pop_pairs),
                "ibd_test_nll": ibd_nll,
                "empty_grid_test_nll": empty_nll,
                "empty_vs_ibd_delta_nll": empty_nll - ibd_nll,
                "model_test_nll": mod_nll,
                "ll_test_nll": mod_nll,
                "delta_nll": delta_nll,
                "delta_nll (ll - ibd)": delta_nll,
                "delta_nll_vs_empty": delta_nll_vs_empty,
                "ibd_nll_per_pair": ibd_nll_pair,
                "empty_grid_nll_per_pair": empty_nll_pair,
                "model_nll_per_pair": mod_nll_pair,
                "converged": bool(state.converged),
                "steps_completed": int(state.step),
                "selected_step": int(state.selected_step),
            })
            gamma_str = f" | γ={learned_gamma:.3e}" if grounded else ""
            sat_str = f" | β={cal.sat_beta:.3e}" if sat_head and cal.sat_beta is not None else ""
            print(
                f"[Fold {fold} | {reg_name}] Pop {pop:18s}: IBD NLL={ibd_nll:8.3f} | "
                f"Empty NLL={empty_nll:8.3f} | {model_name} NLL={mod_nll:8.3f} | "
                f"ΔNLL(vs IBD)={delta_nll:+8.3f} | ΔNLL(vs Empty)={delta_nll_vs_empty:+8.3f}{gamma_str}{sat_str}",
                flush=True,
            )

    if pooling == "single":
        for reg_name, (region, obs, _) in loaded.items():
            reg_csv = output_dir / f"lopo_{reg_name}.csv"
            if not overwrite and reg_csv.is_file():
                print(f"[ Skip ] {reg_name} già presente in {reg_csv}, carico CSV esistente.")
                region_dfs[reg_name] = _read_existing_region_csv(reg_csv)
                continue

            print(
                f"\n=== 5-Fold Single | Dataset: {dataset_name} | Modello: {model_name} "
                f"| Grounded: {grounded} | SatHead: {sat_head} | Regione: {reg_name} ===",
                flush=True,
            )
            n_features = len(region.feature_names)
            base_config = build_training_config(
                model_name,
                loss,
                grounded=grounded,
                sat_head=sat_head,
                sat_head_type=sat_head_type,
                sat_beta_prior_sd=sat_beta_prior_sd,
                initial_gamma=initial_gamma,
                gamma_prior_sd=gamma_prior_sd,
                coeff_prior_sd=coeff_prior_sd,
                steps=steps,
                learning_rate=learning_rate,
                gamma_lr=gamma_lr,
                weight_decay=weight_decay,
                resnet_prior_sd=resnet_prior_sd,
                resnet_head_prior_sd=resnet_head_prior_sd,
                mlp_prior_sd=mlp_prior_sd,
                microcnn_prior_sd=microcnn_prior_sd,
                microcnn_dir_prior_sd=microcnn_dir_prior_sd,
                microcnn_alpha_prior_sd=microcnn_alpha_prior_sd,
                eval_every=eval_every,
                use_validation=use_validation,
                seed=seed,
            )
            pop_records: list[dict] = []
            for fold in range(n_folds):
                parts = fold_table[(reg_name, fold)]
                train_pairs, val_pairs, test_pairs = split_pairs_for_fold(obs, parts)
                train_obs = obs.select_pairs(train_pairs)
                val_obs = obs.select_pairs(val_pairs)
                test_obs_fold = obs.select_pairs(test_pairs)

                init_model = build_initial_model(
                    model_name,
                    n_features,
                    patch_size,
                    solver,
                    loss,
                    region,
                    train_obs,
                    grounded=grounded,
                    initial_gamma=initial_gamma,
                    patch_microbatch_size=patch_microbatch_size,
                    resnet_channels=resnet_channels,
                    mlp_hidden_dim=mlp_hidden_dim,
                    microcnn_channels=microcnn_channels,
                    microcnn_alpha_max=microcnn_alpha_max,
                    microcnn_no_spatial=microcnn_no_spatial,
                    seed=(seed if model_name == "micro_cnn" else seed + fold),
                )
                if model_name == "empty_grid" and not grounded:
                    fitted_dist = init_model
                    state = SimpleNamespace(converged=True, step=0, selected_step=0)
                else:
                    config = replace(base_config, seed=seed + fold)
                    validation_arg = (region, val_obs) if use_validation else None
                    state = train(
                        region,
                        train_obs,
                        distance_model=init_model,
                        config=config,
                        validation=validation_arg,
                    )
                    fitted_dist = state.selected_model.distance_model
                print(
                    f"=== Fold {fold} ({reg_name}): selected_step={state.selected_step}/{state.step} "
                    f"| converged={state.converged} ===",
                    flush=True,
                )
                _evaluate_and_record_region(
                    reg_name, fold, parts, train_obs, test_obs_fold, fitted_dist, state, pop_records
                )
                del state, fitted_dist, init_model
                gc.collect()

            df = pd.DataFrame(pop_records).sort_values("held_out_pop").reset_index(drop=True)
            df.to_csv(reg_csv, index=False)
            region_dfs[reg_name] = df
            print(f"\n--- Riepilogo 5-Fold {reg_name} ({model_name}) ---")
            print(df[["ibd_test_nll", "model_test_nll", "delta_nll"]].agg(["sum", "mean", "median", "std"]))
            jax.clear_caches()
            gc.collect()
    else:
        species_groups: dict[str | None, list[str]] = defaultdict(list)
        reg_sp = {
            reg_name: (_pooling_group_key(meta, pool_by) or "sp0")
            for reg_name, (_, _, meta) in loaded.items()
        }
        all_species = tuple(sorted(set(reg_sp.values())))
        use_ms = multispecies and len(all_species) > 1
        if use_ms:
            species_groups["+".join(all_species)] = list(loaded.keys())
        else:
            for reg_name, (_, _, meta) in loaded.items():
                sp_key = _pooling_group_key(meta, pool_by)
                species_groups[sp_key].append(reg_name)

        for sp_key, group_reg_names in species_groups.items():
            if not overwrite and all(
                (output_dir / f"lopo_{r}.csv").is_file() for r in group_reg_names
            ):
                print(f"[ Skip ] Gruppo {sp_key!r} ({group_reg_names}) già completo in {output_dir}.")
                for r in group_reg_names:
                    region_dfs[r] = _read_existing_region_csv(output_dir / f"lopo_{r}.csv")
                continue

            sp_label = "shared" if sp_key is None else str(sp_key)
            print(
                f"\n=== 5-Fold Multi-Pooling | Dataset: {dataset_name} | Specie: {sp_label} "
                f"| Modello: {model_name} | Grounded: {grounded} | SatHead: {sat_head} | Regioni: {group_reg_names} ===",
                flush=True,
            )
            n_features = len(loaded[group_reg_names[0]][0].feature_names)
            base_config = build_training_config(
                model_name,
                loss,
                grounded=grounded,
                sat_head=sat_head,
                sat_head_type=sat_head_type,
                sat_beta_prior_sd=sat_beta_prior_sd,
                initial_gamma=initial_gamma,
                gamma_prior_sd=gamma_prior_sd,
                coeff_prior_sd=coeff_prior_sd,
                steps=steps,
                learning_rate=learning_rate,
                gamma_lr=gamma_lr,
                weight_decay=weight_decay,
                resnet_prior_sd=resnet_prior_sd,
                resnet_head_prior_sd=resnet_head_prior_sd,
                mlp_prior_sd=mlp_prior_sd,
                microcnn_prior_sd=microcnn_prior_sd,
                microcnn_dir_prior_sd=microcnn_dir_prior_sd,
                microcnn_alpha_prior_sd=microcnn_alpha_prior_sd,
                eval_every=eval_every,
                use_validation=use_validation,
                seed=seed,
            )
            pop_records_by_reg: dict[str, list[dict]] = {r: [] for r in group_reg_names}

            for fold in range(n_folds):
                parts_by_reg: dict[str, dict[str, set[str]]] = {}
                train_obs_by_reg: dict[str, PairwiseObservations] = {}
                val_obs_by_reg: dict[str, PairwiseObservations] = {}
                test_obs_by_reg: dict[str, PairwiseObservations] = {}
                train_regs = []
                for r in group_reg_names:
                    raw_r, raw_o, _ = loaded[r]
                    if use_ms:
                        reg_obj, obs_obj = _with_species_label(raw_r, raw_o, reg_sp[r])
                    else:
                        reg_obj, obs_obj = raw_r, raw_o
                    parts = fold_table[(r, fold)]
                    train_pairs, val_pairs, test_pairs = split_pairs_for_fold(obs_obj, parts)
                    parts_by_reg[r] = parts
                    train_regs.append(reg_obj)
                    train_obs_by_reg[r] = obs_obj.select_pairs(train_pairs)
                    val_obs_by_reg[r] = obs_obj.select_pairs(val_pairs)
                    test_obs_by_reg[r] = obs_obj.select_pairs(test_pairs)

                train_obss = [train_obs_by_reg[r] for r in group_reg_names]
                val_obss = [val_obs_by_reg[r] for r in group_reg_names]

                init_model = build_initial_model(
                    model_name,
                    n_features,
                    patch_size,
                    solver,
                    loss,
                    train_regs,
                    train_obss,
                    grounded=grounded,
                    initial_gamma=initial_gamma,
                    patch_microbatch_size=patch_microbatch_size,
                    resnet_channels=resnet_channels,
                    mlp_hidden_dim=mlp_hidden_dim,
                    microcnn_channels=microcnn_channels,
                    microcnn_alpha_max=microcnn_alpha_max,
                    microcnn_no_spatial=microcnn_no_spatial,
                    species=(all_species if use_ms else None),
                    seed=(seed if model_name == "micro_cnn" else seed + fold),
                )
                if model_name == "empty_grid" and not grounded:
                    fitted_dist = init_model
                    state = SimpleNamespace(converged=True, step=0, selected_step=0)
                else:
                    config = replace(base_config, seed=seed + fold)
                    validation_arg = (train_regs, val_obss) if use_validation else None
                    state = train(
                        train_regs,
                        train_obss,
                        distance_model=init_model,
                        config=config,
                        validation=validation_arg,
                    )
                    fitted_dist = state.selected_model.distance_model
                print(
                    f"=== Fold {fold} ({sp_label}): selected_step={state.selected_step}/{state.step} "
                    f"| converged={state.converged} ===",
                    flush=True,
                )
                for r in group_reg_names:
                    _evaluate_and_record_region(
                        r,
                        fold,
                        parts_by_reg[r],
                        train_obs_by_reg[r],
                        test_obs_by_reg[r],
                        fitted_dist,
                        state,
                        pop_records_by_reg[r],
                    )
                del state, fitted_dist, init_model
                gc.collect()

            for r in group_reg_names:
                df = pd.DataFrame(pop_records_by_reg[r]).sort_values("held_out_pop").reset_index(
                    drop=True
                )
                df.to_csv(output_dir / f"lopo_{r}.csv", index=False)
                region_dfs[r] = df
                print(f"\n--- Riepilogo 5-Fold {r} ({model_name}, multi) ---")
                print(
                    df[["ibd_test_nll", "model_test_nll", "delta_nll"]].agg(
                        ["sum", "mean", "median", "std"]
                    )
                )
            jax.clear_caches()
            gc.collect()

    if fold_records:
        folds_df = pd.DataFrame(fold_records).sort_values(["region", "fold"]).reset_index(drop=True)
        folds_df.to_csv(output_dir / "folds_summary.csv", index=False)

    return region_dfs


# ==============================================================================
# PLOTTING & BEAMER TIKZ EXPORT
# ==============================================================================

def _draw_lollipop_axis(
    ax: plt.Axes,
    df_reg: pd.DataFrame,
    region_name: str,
    model_label: str,
    *,
    clip_abs: float = 16.0,
) -> None:
    """Disegna un lollipop plot orizzontale di ΔNLL in stile presentazione."""
    ordered = df_reg.sort_values("delta_nll", ascending=False).reset_index(drop=True)
    # Dal peggiore in basso (y=1) al migliore in alto (y=N)
    n_pops = len(ordered)
    y_pos = np.arange(1, n_pops + 1)
    vals = ordered["delta_nll"].to_numpy(dtype=np.float64)
    pops = ordered["held_out_pop"].astype(str).tolist()

    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    wins = int(np.sum(vals < 0.0))

    max_abs = float(np.max(np.abs(vals))) if n_pops else 5.0
    x_bound = min(max(max_abs * 1.15, 4.0), clip_abs)

    ax.axvline(0.0, color="#4b5563", linestyle="--", linewidth=1.3, zorder=2)
    ax.grid(axis="x", color="#e5e7eb", linestyle="-", linewidth=0.7, zorder=0)

    for y, pop, val in zip(y_pos, pops, vals, strict=True):
        color = "#1d4ed8" if val < 0 else "#dc2626"
        clipped = float(np.clip(val, -x_bound, x_bound))
        if abs(val) > x_bound:
            ax.annotate(
                "",
                xy=(clipped, y),
                xytext=(0.0, y),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.8),
                zorder=3,
            )
            align = "left" if val < 0 else "right"
            offset = 0.3 if val < 0 else -0.3
            ax.text(
                clipped + offset,
                y + 0.22,
                f"{val:+.1f}",
                color=color,
                fontsize=7.5,
                fontweight="bold",
                ha=align,
                va="bottom",
            )
        else:
            ax.plot([0.0, val], [y, y], color=color, linewidth=1.8, zorder=3)
            ax.scatter([val], [y], color=color, s=28, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(pops, fontsize=8, fontfamily="monospace")
    ax.set_xlim(-x_bound * 1.12, x_bound * 1.12)
    ax.set_ylim(0.3, n_pops + 1.1)
    ax.set_xlabel(r"$\Delta\mathrm{NLL}$ (" + f"{model_label} - IBD)", fontsize=9)
    ax.set_title(
        f"Region {region_name} ($n={n_pops}$)\n"
        f"Mean $\\Delta$NLL = {mean_val:+.2f}, Median = {median_val:+.2f} "
        f"({wins}/{n_pops} improved)",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_plots_and_tables(
    region_dfs: dict[str, pd.DataFrame],
    output_dir: Path,
    *,
    dataset_name: str,
    model_name: str,
    split_label: str = "LOPO",
    split_tag: str = "lopo",
) -> pd.DataFrame:
    """Salva i CSV riassuntivi, i lollipop plot PDF/PNG e il codice Beamer/TikZ."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model_label = {
        "empty_grid": "EmptyGrid",
        "loglinear": "LL",
        "mlp": "ResMLP",
        "micro_cnn": "MicroCNN",
        "resnet": "ResNet9",
        "unet": "UNet",
    }.get(model_name, model_name)

    # 1. CSV combinato e tabella riassuntiva per regione
    all_df = pd.concat(list(region_dfs.values()), ignore_index=True)
    all_df.to_csv(output_dir / "all_populations_raw.csv", index=False)

    summary_rows = []
    for reg_name, df_reg in region_dfs.items():
        vals = df_reg["delta_nll"].to_numpy(dtype=np.float64)
        n_pops = len(vals)
        wins = int(np.sum(vals < 0.0))
        row_dict = {
            "dataset": dataset_name,
            "model": model_name,
            "region": reg_name,
            "n_populations": n_pops,
            "mean_delta_nll": float(np.mean(vals)),
            "sd_delta_nll": float(np.std(vals, ddof=1)) if n_pops > 1 else 0.0,
            "median_delta_nll": float(np.median(vals)),
            "q25_delta_nll": float(np.percentile(vals, 25)),
            "q75_delta_nll": float(np.percentile(vals, 75)),
            "wins": wins,
            "win_ratio": f"{wins}/{n_pops}",
            "sum_ibd_nll": float(df_reg["ibd_test_nll"].sum()),
            "sum_model_nll": float(df_reg["model_test_nll"].sum()),
            "sum_delta_nll": float(np.sum(vals)),
        }
        if (
            "empty_grid_test_nll" in df_reg.columns
            and "delta_nll_vs_empty" in df_reg.columns
            and not df_reg["empty_grid_test_nll"].isna().all()
        ):
            vals_empty = df_reg["delta_nll_vs_empty"].to_numpy(dtype=np.float64)
            wins_empty = int(np.sum(vals_empty < 0.0))
            sum_empty = float(df_reg["empty_grid_test_nll"].sum())
            row_dict.update({
                "sum_empty_grid_nll": sum_empty,
                "sum_empty_vs_ibd_delta_nll": sum_empty - float(df_reg["ibd_test_nll"].sum()),
                "sum_delta_nll_vs_empty": float(np.sum(vals_empty)),
                "mean_delta_nll_vs_empty": float(np.mean(vals_empty)),
                "sd_delta_nll_vs_empty": float(np.std(vals_empty, ddof=1)) if n_pops > 1 else 0.0,
                "median_delta_nll_vs_empty": float(np.median(vals_empty)),
                "wins_vs_empty": wins_empty,
                "win_ratio_vs_empty": f"{wins_empty}/{n_pops}",
            })
        else:
            row_dict.update({
                "sum_empty_grid_nll": float("nan"),
                "sum_empty_vs_ibd_delta_nll": float("nan"),
                "sum_delta_nll_vs_empty": float("nan"),
                "mean_delta_nll_vs_empty": float("nan"),
                "sd_delta_nll_vs_empty": float("nan"),
                "median_delta_nll_vs_empty": float("nan"),
                "wins_vs_empty": float("nan"),
                "win_ratio_vs_empty": "",
            })
        summary_rows.append(row_dict)

        # Plot singolo per regione
        fig_h = max(3.2, 0.28 * n_pops + 1.2)
        fig, ax = plt.subplots(figsize=(4.8, fig_h))
        _draw_lollipop_axis(ax, df_reg, reg_name, model_label)
        fig.tight_layout()
        fig.savefig(output_dir / f"lollipop_{reg_name}.pdf", bbox_inches="tight")
        fig.savefig(output_dir / f"lollipop_{reg_name}.png", dpi=220, bbox_inches="tight")
        plt.close(fig)

    summary_df = pd.DataFrame(summary_rows).sort_values("mean_delta_nll").reset_index(drop=True)
    summary_df.to_csv(output_dir / "regions_summary.csv", index=False)

    # 2. Figura overview multi-regione
    ordered_regs = summary_df["region"].tolist()
    n_regs = len(ordered_regs)
    ncols = min(3, n_regs)
    nrows = int(np.ceil(n_regs / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.2 * nrows), squeeze=False)
    for idx, reg_name in enumerate(ordered_regs):
        r, c = divmod(idx, ncols)
        _draw_lollipop_axis(axes[r][c], region_dfs[reg_name], reg_name, model_label)
    for idx in range(n_regs, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis("off")
    fig.suptitle(
        f"{split_label} $\\Delta$NLL ({model_label} vs. IBD) — Dataset: {dataset_name}",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(
        output_dir / f"{split_tag}_overview_{dataset_name}_{model_name}.pdf", bbox_inches="tight"
    )
    fig.savefig(
        output_dir / f"{split_tag}_overview_{dataset_name}_{model_name}.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 3. Esportazione LaTeX Beamer/TikZ nello stile esatto richiesto
    tex_path = output_dir / f"{split_tag}_beamer_{dataset_name}_{model_name}.tex"
    tex_path.write_text(
        _build_beamer_tikz(
            region_dfs,
            summary_df,
            dataset_name=dataset_name,
            model_label=model_label,
            split_label=split_label,
        ),
        encoding="utf-8",
    )
    return summary_df


def _tex_escape(text: str) -> str:
    return text.replace("_", r"\_")


def _tikz_column_for_region(df_reg: pd.DataFrame, region_name: str, model_label: str) -> str:
    ordered = df_reg.sort_values("delta_nll", ascending=True).reset_index(drop=True)
    n_pops = len(ordered)
    vals = ordered["delta_nll"].to_numpy(dtype=np.float64)
    mean_val = float(np.mean(vals))
    median_val = float(np.median(vals))
    wins = int(np.sum(vals < 0.0))

    clip_bound = 16.0
    y_step = round(min(0.36, 3.8 / max(n_pops, 1)), 2)

    lines = [
        r"    \begin{column}{0.48\textwidth}",
        r"      \centering",
        f"      \\textbf{{\\small Region {_tex_escape(region_name)} ($n={n_pops}$)}}\\\\",
        f"      \\footnotesize $\\text{{Mean }}\\Delta\\text{{NLL}} = {mean_val:+.2f}$, "
        f"$\\text{{Median}} = {median_val:+.2f}$ \\quad ({wins}/{n_pops} improved)",
        r"      \vspace{0.1cm}",
        "",
        f"      \\begin{{tikzpicture}}[x=0.14cm, y={y_step}cm]",
        r"        \foreach \x in {-15, -10, -5, 5, 10} {",
        f"          \\draw[gray!25, very thin] (\\x, 0.4) -- (\\x, {n_pops + 0.5});",
        r"          \node[font=\tiny, gray] at (\x, -0.3) {\x};",
        r"        }",
        f"        \\draw[dashed, thick, darkgray] (0, 0.4) -- (0, {n_pops + 0.6}) "
        r"node[above, font=\tiny\bfseries] {IBD ($\Delta=0$)};",
        f"        \\node[font=\\tiny, blue!80!black, anchor=east] at (-0.5, {n_pops + 0.85}) "
        f"{{$\\leftarrow$ {model_label} better}};",
        f"        \\node[font=\\tiny, red!75!black, anchor=west] at (0.5, {n_pops + 0.85}) "
        r"{IBD better $\rightarrow$};",
    ]

    for idx, row in ordered.iterrows():
        y = n_pops - int(idx)
        pop_tex = _tex_escape(str(row["held_out_pop"]))
        val = float(row["delta_nll"])
        col = "blue!70!black" if val < 0 else "red!75!black"
        if val < -clip_bound:
            lines.append(f"        \\draw[{col}, thick, ->, >=stealth] (0, {y}) -- (-16.5, {y});")
            lines.append(
                f"        \\node[font=\\tiny\\bfseries, {col}, anchor=west] at (-16.2, {y + 0.45}) "
                f"{{${val:.1f}$}};"
            )
            lines.append(
                f"        \\node[font=\\tiny, anchor=east, darkgray] at (-17, {y}) "
                f"{{\\texttt{{{pop_tex}}}}};"
            )
        elif val > clip_bound:
            lines.append(f"        \\draw[{col}, thick, ->, >=stealth] (0, {y}) -- (16.5, {y});")
            lines.append(
                f"        \\node[font=\\tiny\\bfseries, {col}, anchor=east] at (16.2, {y + 0.45}) "
                f"{{${val:+.1f}$}};"
            )
            lines.append(
                f"        \\node[font=\\tiny, anchor=east, darkgray] at (-17, {y}) "
                f"{{\\texttt{{{pop_tex}}}}};"
            )
        else:
            lines.append(f"        \\draw[{col}, thick] (0, {y}) -- ({val:.2f}, {y});")
            lines.append(f"        \\filldraw[{col}] ({val:.2f}, {y}) circle (1.8pt);")
            lines.append(
                f"        \\node[font=\\tiny, anchor=east, darkgray] at (-17, {y}) "
                f"{{\\texttt{{{pop_tex}}}}};"
            )

    lines.extend([
        r"      \end{tikzpicture}",
        r"    \end{column}",
    ])
    return "\n".join(lines)


def _build_beamer_tikz(
    region_dfs: dict[str, pd.DataFrame],
    summary_df: pd.DataFrame,
    *,
    dataset_name: str,
    model_label: str,
    split_label: str = "LOPO",
) -> str:
    """Genera il frame Beamer con i due pannelli principali e la tabella riassuntiva."""
    ordered_regs = summary_df["region"].tolist()
    left_reg = ordered_regs[0]
    right_reg = ordered_regs[-1] if len(ordered_regs) > 1 else ordered_regs[0]

    col_left = _tikz_column_for_region(region_dfs[left_reg], left_reg, model_label)
    col_right = _tikz_column_for_region(region_dfs[right_reg], right_reg, model_label)

    col_spec = "l" + "c" * len(ordered_regs)
    headers = " & ".join(
        f"\\textbf{{{_tex_escape(r['region'])}}} ($n={r['n_populations']}$)"
        for _, r in summary_df.iterrows()
    )
    means = " & ".join(
        f"${r['mean_delta_nll']:+.2f} \\pm {r['sd_delta_nll']:.2f}$"
        for _, r in summary_df.iterrows()
    )
    medians = " & ".join(
        f"${r['median_delta_nll']:+.2f}$ ({r['win_ratio']})"
        for _, r in summary_df.iterrows()
    )

    return "\n".join([
        f"\\begin{{frame}}{{Preliminary results ({_tex_escape(dataset_name)}): "
        f"{split_label} $\\Delta\\text{{NLL}}$ ({model_label} vs.\\ IBD)}}",
        r"  \vspace{-0.2cm}",
        r"  \begin{columns}[T]",
        col_left,
        col_right,
        r"  \end{columns}",
        "",
        r"  \vspace{0.2cm}",
        r"  \centering",
        r"  \scriptsize",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        r"    \toprule",
        f"    \\textbf{{Region}} & {headers} \\\\",
        r"    \midrule",
        f"    \\textbf{{Mean $\\Delta\\text{{NLL}}$ ($\\pm$ SD)}} & {means} \\\\",
        f"    \\textbf{{Median $\\Delta\\text{{NLL}}$ (Wins)}} & {medians} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{frame}",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Leave-One-Population-Out (LOPO) evaluation across datasets and models."
    )
    parser.add_argument(
        "--dataset",
        default="wade",
        help=f"Dataset name ({', '.join(DATASET_REGISTRY)} or custom name with --processed-dir).",
    )
    parser.add_argument(
        "--model",
        default="loglinear",
        choices=("empty_grid", "loglinear", "mlp", "micro_cnn", "resnet", "unet"),
        help="Distance model architecture to compare against IBD and EmptyGrid.",
    )
    parser.add_argument(
        "--pooling",
        default="single",
        choices=("single", "multi"),
        help="'single': fit each region independently; 'multi': pool across all regions of same species.",
    )
    parser.add_argument(
        "--split",
        default="lopo",
        choices=("lopo", "5fold"),
        help="'lopo': Leave-One-Population-Out; '5fold': 5-fold population-holdout con validation.",
    )
    parser.add_argument("--folds-csv", type=Path, default=None)
    parser.add_argument(
        "--regions",
        nargs="+",
        default=None,
        help="Optional subset of regions to evaluate.",
    )
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument(
        "--features",
        default="geo",
        choices=("geo", "geos", "alphaearth"),
        help="Sorgente feature raster: 'geo' (14 canali WorldCover/DEM/roads), 'geos' (15 canali con slope 30 m), o 'alphaearth' (64 canali).",
    )
    parser.add_argument("--fst-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument(
        "--solver",
        default="default",
        choices=("default", "none", "amg", "pyamg", "cg", "cudss"),
        help="'default'/'none' usa ResistanceDistance().solver di JAXScape (universale).",
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument(
        "--gamma-lr",
        type=float,
        default=2e-2,
        help="Learning rate Adam per parametri scalari (log_screening e varianze MLPE) in ResNet/UNet.",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patch-microbatch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--grounded",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Usa il Laplaciano schermato L = L + gamma * I con gamma appreso (--grounded / --no-grounded).",
    )
    parser.add_argument(
        "--sat-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Applica la saturation head monotona (--sat-head / --no-sat-head).",
    )
    parser.add_argument(
        "--sat-head-type",
        default="exp",
        choices=("exp", "rational"),
        help="Forma della saturation head su u = R/mean(R): exp ((1-exp(-beta*u))/beta) o rational (u/(1+beta*u)).",
    )
    parser.add_argument(
        "--sat-beta-prior-sd",
        type=float,
        default=1.0,
        help="Deviazione standard del prior Ridge su beta adimensionale (<= 0 disabilita il prior su beta).",
    )
    parser.add_argument(
        "--coeff-prior-sd",
        type=float,
        default=1.5,
        help="Deviazione standard del prior L2 sui coefficienti in Log-Linear (RidgePenalty).",
    )
    parser.add_argument(
        "--initial-gamma",
        type=float,
        default=1e-2,
        help="Valore iniziale di gamma per il Laplaciano schermato L + gamma * I.",
    )
    parser.add_argument(
        "--gamma-prior-sd",
        type=float,
        default=2.0,
        help="Deviazione standard del prior L2 su log(gamma) nella RidgePenalty.",
    )
    parser.add_argument(
        "--resnet-channels",
        nargs=3,
        type=int,
        default=[64, 128, 256],
        metavar=("C1", "C2", "C3"),
        help="Larghezze dei 3 blocchi convoluzionali di ResNet9 (multipli di 8, default: 64 128 256).",
    )
    parser.add_argument(
        "--resnet-prior-sd",
        type=float,
        default=None,
        help="Deviazione standard del prior L2 sui pesi backbone della ResNet9 (RidgePenalty, default: disattivo).",
    )
    parser.add_argument(
        "--resnet-head-prior-sd",
        type=float,
        default=None,
        help="Deviazione standard del prior L2 su output.weight della ResNet9 (se omesso usa --resnet-prior-sd).",
    )
    parser.add_argument(
        "--mlp-hidden-dim",
        type=int,
        default=16,
        help="Numero di canali nascosti per ResidualMLPConductance (es. 16 o 64).",
    )
    parser.add_argument(
        "--mlp-prior-sd",
        type=float,
        default=None,
        help="Deviazione standard del prior L2 sui pesi del ramo MLP (se omesso usa --coeff-prior-sd).",
    )
    parser.add_argument(
        "--microcnn-channels",
        type=int,
        default=4,
        help="Numero di canali bottleneck C_bot (es. 4 o 8) per MicroCNNConductance.",
    )
    parser.add_argument(
        "--microcnn-prior-sd",
        type=float,
        default=0.10,
        help="Deviazione standard del prior L2 sull'ampiezza v_out e bias del ramo MicroCNN.",
    )
    parser.add_argument(
        "--microcnn-dir-prior-sd",
        type=float,
        default=0.20,
        help="Deviazione standard del prior L2 isotropo delle direzioni (W_bot, K_dw) attorno all'ancora iniziale.",
    )
    parser.add_argument(
        "--microcnn-alpha-prior-sd",
        type=float,
        default=0.20,
        help="Deviazione standard del prior L2 sull'esponente di pooling di Holder raw_alpha.",
    )
    parser.add_argument(
        "--microcnn-no-spatial",
        action="store_true",
        help="Disabilita la conv 3x3 depthwise in MicroCNNConductance (diventa Residual MLP pixel-wise + Holder pooling con jax.checkpoint).",
    )
    parser.add_argument(
        "--microcnn-alpha-max",
        type=float,
        default=1.5,
        help="Limite superiore smooth |alpha| < alpha_max via tanh per il pooling di Holder.",
    )
    parser.add_argument(
        "--pool-by",
        default="evo_unit",
        choices=("evo_unit", "species", "all"),
        help="Chiave di raggruppamento nel pooling multi-regione: evo_unit (default), species, o all.",
    )
    parser.add_argument(
        "--multispecies",
        action="store_true",
        help="In 5-fold multi-pooling, allena una dorsale condivisa su tutte le regioni con una conduttanza dedicata per ogni specie/evo_unit.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ricalcola anche le regioni il cui CSV è già presente nella cartella results/.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Rigenera solo grafici, tabelle e slide Beamer dai CSV già salvati.",
    )
    args = parser.parse_args()

    folds_path = args.folds_csv
    if args.dataset in DATASET_REGISTRY:
        spec = DATASET_REGISTRY[args.dataset]
        processed_dir = args.processed_dir or spec.resolve_processed_dir(args.features)
        fst_dir = args.fst_dir or spec.resolve_fst_dir()
        if folds_path is None:
            folds_path = spec.resolve_folds_path()
        default_regions = spec.regions
    else:
        if args.processed_dir is None or args.fst_dir is None:
            raise ValueError(
                f"Custom dataset {args.dataset!r} requires --processed-dir and --fst-dir"
            )
        processed_dir = args.processed_dir
        fst_dir = args.fst_dir
        default_regions = tuple(sorted(p.name for p in processed_dir.iterdir() if p.is_dir()))

    region_names = tuple(args.regions) if args.regions else default_regions
    assert region_names is not None

    split_tag = args.split
    split_label = "5-Fold" if args.split == "5fold" else "LOPO"
    feat_tag = (
        "_alphaearth"
        if args.features == "alphaearth"
        else ("_geos" if args.features == "geos" else "")
    )
    grounded_tag = "_grounded" if args.grounded else ""
    sat_beta_prior_sd = None if args.sat_beta_prior_sd <= 0 else float(args.sat_beta_prior_sd)
    if args.sat_head:
        sb_tag = (
            "_sbNone"
            if sat_beta_prior_sd is None
            else (f"_sb{sat_beta_prior_sd:g}" if sat_beta_prior_sd != 1.0 else "")
        )
        sat_tag = f"_sathead_{args.sat_head_type}{sb_tag}"
    else:
        sat_tag = ""
    prior_tag = (
        f"_sd{args.coeff_prior_sd:g}"
        if (args.model == "loglinear" and args.coeff_prior_sd != 1.5)
        else ""
    )
    resnet_channels = tuple(args.resnet_channels)
    width_tag = (
        f"_ch{'-'.join(str(c) for c in resnet_channels)}"
        if (args.model == "resnet" and resnet_channels != (64, 128, 256))
        else ""
    )
    resnet_reg_tag = ""
    if args.model == "resnet" and args.resnet_prior_sd is not None:
        resnet_reg_tag = f"_rsd{args.resnet_prior_sd:g}"
        if args.resnet_head_prior_sd is not None:
            resnet_reg_tag += f"_hsd{args.resnet_head_prior_sd:g}"
    mlp_tag = ""
    if args.model == "mlp":
        eff_mlp_sd = float(args.coeff_prior_sd if args.mlp_prior_sd is None else args.mlp_prior_sd)
        mlp_tag = f"_h{args.mlp_hidden_dim}_lsd{args.coeff_prior_sd:g}_msd{eff_mlp_sd:g}"
    if args.model == "micro_cnn":
        mlp_tag = (
            f"_c{args.microcnn_channels}_lsd{args.coeff_prior_sd:g}"
            f"_csd{args.microcnn_prior_sd:g}_asd{args.microcnn_alpha_prior_sd:g}"
        )
    pool_tag = (
        f"_pool{args.pool_by}" if (args.pooling == "multi" and args.pool_by != "evo_unit") else ""
    )
    ms_tag = "_multispecies" if args.multispecies else ""
    split_prefix = "5fold_" if args.split == "5fold" else ""
    output_dir = args.output_dir or (
        REPO_ROOT / "results" / f"{split_prefix}{args.dataset}_{args.model}_{args.pooling}{pool_tag}{ms_tag}{feat_tag}{grounded_tag}{sat_tag}{prior_tag}{width_tag}{resnet_reg_tag}{mlp_tag}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        region_dfs = {}
        for reg_name in region_names:
            for cand in (
                output_dir / f"lopo_{reg_name}.csv",
                REPO_ROOT / f"lopo_{args.dataset}_{args.model}_{reg_name}.csv",
                REPO_ROOT / f"lopo_{reg_name}.csv",
            ):
                if cand.is_file():
                    region_dfs[reg_name] = _read_existing_region_csv(cand)
                    break
        if not region_dfs:
            raise FileNotFoundError(f"Nessun CSV trovato per --plot-only in {output_dir} o {REPO_ROOT}")
        summary_df = save_plots_and_tables(
            region_dfs,
            output_dir,
            dataset_name=args.dataset,
            model_name=args.model,
            split_label=split_label,
            split_tag=split_tag,
        )
        print(summary_df.to_string(index=False))
        print(f"\nGrafici e slide Beamer aggiornati in: {output_dir}")
        return

    # Carica tutte le regioni richieste
    loaded: dict[str, tuple[RegionBatch, PairwiseObservations, dict]] = {}
    for reg_name in region_names:
        reg_path = processed_dir / reg_name / "features.npy"
        if not reg_path.is_file():
            print(f"[ Warning ] Regione {reg_name} non ancora preprocessata in {reg_path}, salto.")
            continue
        region, obs, meta = load_region(
            reg_name,
            processed_dir=processed_dir,
            fst_csv_path=fst_dir / f"{reg_name}_FST.csv",
        )
        if len(region.sampling_unit_ids) < 4:
            print(f"[ Warning ] Regione {reg_name} ha < 4 popolazioni, salto.")
            continue
        loaded[reg_name] = (region, obs, meta)

    if not loaded:
        raise RuntimeError("Nessuna regione valida trovata.")

    if args.split == "5fold":
        fold_table = load_fold_table(folds_path, loaded, n_folds=5, seed=args.seed)
        region_dfs = run_5fold(
            loaded,
            fold_table,
            output_dir,
            dataset_name=args.dataset,
            model_name=args.model,
            pooling=args.pooling,
            pool_by=args.pool_by,
            features_source=args.features,
            grounded=args.grounded,
            sat_head=args.sat_head,
            sat_head_type=args.sat_head_type,
            sat_beta_prior_sd=sat_beta_prior_sd,
            initial_gamma=args.initial_gamma,
            gamma_prior_sd=args.gamma_prior_sd,
            coeff_prior_sd=args.coeff_prior_sd,
            patch_size=args.patch_size,
            solver=args.solver,
            steps=args.steps,
            learning_rate=args.lr,
            gamma_lr=args.gamma_lr,
            weight_decay=args.weight_decay,
            eval_every=args.eval_every,
            patch_microbatch_size=args.patch_microbatch_size,
            seed=args.seed,
            resnet_channels=resnet_channels,
            resnet_prior_sd=args.resnet_prior_sd,
            resnet_head_prior_sd=args.resnet_head_prior_sd,
            mlp_hidden_dim=args.mlp_hidden_dim,
            mlp_prior_sd=args.mlp_prior_sd,
            microcnn_channels=args.microcnn_channels,
            microcnn_prior_sd=args.microcnn_prior_sd,
            microcnn_dir_prior_sd=args.microcnn_dir_prior_sd,
            microcnn_alpha_prior_sd=args.microcnn_alpha_prior_sd,
            microcnn_alpha_max=args.microcnn_alpha_max,
            microcnn_no_spatial=args.microcnn_no_spatial,
            multispecies=args.multispecies,
            overwrite=args.overwrite,
        )
    else:
        region_dfs = {}
        for reg_name, (region, obs, meta) in loaded.items():
            reg_csv = output_dir / f"lopo_{reg_name}.csv"
            if not args.overwrite and reg_csv.is_file():
                print(f"[ Skip ] {reg_name} già presente in {reg_csv}, carico CSV esistente.")
                region_dfs[reg_name] = _read_existing_region_csv(reg_csv)
                continue

            print(
                f"\n=== Dataset: {args.dataset} | Features: {args.features} | Modello: {args.model} "
                f"| Grounded: {args.grounded} | Regione: {reg_name} ==="
            )
            other_regs = None
            if args.pooling == "multi":
                target_sp = _pooling_group_key(meta, args.pool_by)
                other_regs = [
                    (r, o)
                    for name, (r, o, m) in loaded.items()
                    if name != reg_name and _pooling_group_key(m, args.pool_by) == target_sp
                ]

            df = run_lopo_region(
                region,
                obs,
                dataset_name=args.dataset,
                model_name=args.model,
                pooling=args.pooling,
                features_source=args.features,
                grounded=args.grounded,
                sat_head=args.sat_head,
                sat_head_type=args.sat_head_type,
                sat_beta_prior_sd=sat_beta_prior_sd,
                initial_gamma=args.initial_gamma,
                gamma_prior_sd=args.gamma_prior_sd,
                coeff_prior_sd=args.coeff_prior_sd,
                other_regions=other_regs,
                patch_size=args.patch_size,
                solver=args.solver,
                steps=args.steps,
                learning_rate=args.lr,
                gamma_lr=args.gamma_lr,
                weight_decay=args.weight_decay,
                resnet_channels=resnet_channels,
                resnet_prior_sd=args.resnet_prior_sd,
                resnet_head_prior_sd=args.resnet_head_prior_sd,
                mlp_hidden_dim=args.mlp_hidden_dim,
                mlp_prior_sd=args.mlp_prior_sd,
                microcnn_channels=args.microcnn_channels,
                microcnn_prior_sd=args.microcnn_prior_sd,
                microcnn_dir_prior_sd=args.microcnn_dir_prior_sd,
                microcnn_alpha_prior_sd=args.microcnn_alpha_prior_sd,
                microcnn_alpha_max=args.microcnn_alpha_max,
            microcnn_no_spatial=args.microcnn_no_spatial,
                eval_every=args.eval_every,
                patch_microbatch_size=args.patch_microbatch_size,
                seed=args.seed,
            )
            df.to_csv(reg_csv, index=False)
            region_dfs[reg_name] = df
            jax.clear_caches()
            gc.collect()

    if PAIR_PREDICTION_ROWS:
        pair_df = pd.DataFrame(PAIR_PREDICTION_ROWS)
        pair_df.to_csv(output_dir / "pair_predictions.csv", index=False)
        cols = [("IBD", "pred_ibd")]
        if "pred_empty_grid" in pair_df.columns:
            cols.append(("EMPTY_GRID", "pred_empty_grid"))
        cols.append(("MODEL", "pred_model"))
        for tag_name, col in cols:
            reg_r2, reg_r, reg_rho = [], [], []
            for _, gdf in pair_df.groupby("region", sort=False):
                t = gdf["target"].to_numpy(dtype=np.float64)
                p = gdf[col].to_numpy(dtype=np.float64)
                denom = float(np.sum((t - t.mean()) ** 2))
                reg_r2.append(1.0 - float(np.sum((t - p) ** 2)) / denom if denom > 0 else float("nan"))
                reg_r.append(float(np.corrcoef(t, p)[0, 1]) if np.std(p) > 0 and np.std(t) > 0 else 0.0)
                rt = rankdata(t)
                rp = rankdata(p)
                reg_rho.append(float(np.corrcoef(rt, rp)[0, 1]) if np.std(rp) > 0 and np.std(rt) > 0 else 0.0)
            print(
                f"[Within-region pair predictions | {tag_name}] regions={len(reg_r2)} n={len(pair_df)} "
                f"R2={np.mean(reg_r2):+.4f}±{np.std(reg_r2, ddof=1) if len(reg_r2) > 1 else 0.0:.4f} "
                f"r={np.mean(reg_r):.4f}±{np.std(reg_r, ddof=1) if len(reg_r) > 1 else 0.0:.4f} "
                f"rho={np.mean(reg_rho):.4f}±{np.std(reg_rho, ddof=1) if len(reg_rho) > 1 else 0.0:.4f}"
            )

    _save_conductance_grids_and_stability(
        output_dir,
        dataset_name=args.dataset,
        model_name=args.model,
        features_source=args.features,
        pooling=args.pooling,
        split_tag=split_tag,
    )

    summary_df = save_plots_and_tables(
        region_dfs,
        output_dir,
        dataset_name=args.dataset,
        model_name=args.model,
        split_label=split_label,
        split_tag=split_tag,
    )
    print(f"\n=== RIEPILOGO GLOBALE ({split_label} | {args.dataset} | {args.model} | {args.pooling}) ===")
    print(
        summary_df[
            ["region", "n_populations", "mean_delta_nll", "sd_delta_nll", "median_delta_nll", "win_ratio"]
        ].to_string(index=False)
    )
    print(f"\nTutti i file grezzi, i grafici PDF/PNG e la slide Beamer sono in: {output_dir}")


if __name__ == "__main__":
    main()
