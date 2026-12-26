"""Tests for scale-normalized, regularized exp and rational saturation heads."""

from itertools import combinations
from typing import cast

import coordax as cx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from ilg_toolkit import (
    DirectCalibrationHead,
    fit_calibration_head,
    LandscapeGeneticsModel,
    load_model,
    Log1pLoss,
    MLPECalibrationHead,
    MLPELoss,
    PairwiseObservations,
    RegionBatch,
    RidgePenalty,
    save_model,
    TargetSpec,
    train,
    TrainingConfig,
)
from ilg_toolkit.models import LogLinearConductance, ResNet9Conductance
from ilg_toolkit.models.base import EmbeddingDistanceModel


jax.config.update("jax_enable_x64", True)


class _OneDimEmbedding(EmbeddingDistanceModel):
    species: tuple[str, ...] | None = eqx.field(static=True, default=None)
    patch_size: int = eqx.field(static=True, default=1)

    def backbone(self, features: jax.Array) -> jax.Array:
        return features

    def embedding(self, latent: jax.Array, species_index) -> jax.Array:
        del species_index
        return latent


def _saturating_line_problem(
    *,
    kind: str = "exp",
    d_max: float = 0.85,
    beta: float = 2.0,
    alpha: float = 0.05,
    n_pops: int = 12,
    coord_scale: float = 1.0,
):
    coords = np.linspace(0.0, 20.0 * coord_scale, n_pops)
    features = cx.field(
        coords.reshape(1, n_pops, 1),
        "row",
        "column",
        cx.LabeledAxis("feature", np.array(["x"])),
    )
    pop_ids = tuple(f"p{i:02d}" for i in range(n_pops))
    region = RegionBatch("line", features, pop_ids, [[0, i] for i in range(n_pops)])
    pairs = list(combinations(pop_ids, 2))
    idx = {p: i for i, p in enumerate(pop_ids)}
    raw_r = np.array([abs(coords[idx[a]] - coords[idx[b]]) ** 2 for a, b in pairs], dtype=np.float64)
    u = raw_r / np.mean(raw_r)
    if kind == "rational":
        sat_signal = d_max * (beta * u / (1.0 + beta * u))
    else:
        sat_signal = d_max * (-np.expm1(-beta * u))
    rng = np.random.default_rng(42)
    pop_eff = rng.normal(0.0, 0.002, size=n_pops)
    eps = rng.normal(0.0, 0.001, size=len(pairs))
    targets = (
        sat_signal
        + alpha
        + np.array([pop_eff[idx[a]] + pop_eff[idx[b]] for a, b in pairs])
        + eps
    )
    obs = PairwiseObservations.from_pairs(
        pairs, targets, target=TargetSpec("dissimilarity", units="index")
    )
    return region, obs


@pytest.mark.parametrize("kind", ["exp", "rational"])
def test_mlpe_sat_head_recovers_curve_beats_linear_and_vanishes_at_large_r(kind: str):
    d_max, beta, alpha = 0.85, 2.0, 0.05
    region, obs = _saturating_line_problem(kind=kind, d_max=d_max, beta=beta, alpha=alpha, n_pops=12)
    model = _OneDimEmbedding()

    cal_pairs = list(combinations(region.sampling_unit_ids[:10], 2))
    sup_pairs = [
        p for p in obs.observed_pairs if p not in set(cal_pairs) and "p10" in p and "p11" not in p
    ][:3]
    qry_pairs = [("p10", "p11"), ("p00", "p11")]

    cal_obs = obs.select_pairs(cal_pairs)
    sup_obs = obs.select_pairs(sup_pairs)

    lin_head = cast(MLPECalibrationHead, fit_calibration_head(region, cal_obs, model, loss=MLPELoss()))
    sat_head = cast(
        MLPECalibrationHead,
        fit_calibration_head(
            region,
            cal_obs,
            model,
            loss=MLPELoss(sat_head=True, sat_head_type=kind, sat_beta_prior_sd=None),
        ),
    )
    cal = sat_head.for_region(region.name)
    lin_cal = lin_head.for_region(region.name)

    r_all = np.asarray(model.predict(region, obs.observed_pairs).values, dtype=np.float64)
    expected_beta_raw = beta / float(np.mean(r_all))

    assert cal.saturation_kind == kind
    assert cal.sat_beta is not None
    assert cal.sat_beta_raw is not None
    assert cal.sat_d_max is not None
    assert cal.sat_alpha is not None
    assert cal.sat_beta_raw == pytest.approx(expected_beta_raw, rel=0.15)
    assert cal.sat_d_max == pytest.approx(d_max, rel=0.15)
    assert cal.sat_alpha == pytest.approx(alpha, abs=0.03)
    assert cal.ml_log_likelihood > lin_cal.ml_log_likelihood + 15.0

    # Slope decreases strongly toward zero for very large R compared to small R.
    r_small = float(cal.saturation_scale) * 0.05
    r_large = float(cal.saturation_scale) * 200.0
    eps = r_small * 0.01
    d_small = sat_head.predict(jnp.array([r_small, r_small + eps]), qry_pairs, region_name=region.name).values
    d_large = sat_head.predict(jnp.array([r_large, r_large + eps]), qry_pairs, region_name=region.name).values
    slope_small = float((d_small[1] - d_small[0]) / eps)
    slope_large = float((d_large[1] - d_large[0]) / eps)
    assert slope_small > 0.0
    assert abs(slope_large) < 1e-4 * abs(slope_small)

    full = LandscapeGeneticsModel(model, sat_head, region.feature_names)
    marginal = full.predict(region, qry_pairs)
    known = full.predict(region, cal_pairs[:2], known_effects=True)
    cond = full.predict(region, qry_pairs, support=sup_obs)
    assert np.all(np.isfinite(marginal.values))
    assert np.all(np.isfinite(known.values))
    assert np.all(np.isfinite(cond.values))


@pytest.mark.parametrize("kind", ["exp", "rational"])
def test_mlpe_sat_head_is_scale_invariant(kind: str):
    reg_1, obs_1 = _saturating_line_problem(kind=kind, beta=2.5, coord_scale=1.0)
    reg_10, obs_10 = _saturating_line_problem(kind=kind, beta=2.5, coord_scale=10.0)
    model = _OneDimEmbedding()
    loss = MLPELoss(sat_head=True, sat_head_type=kind, sat_beta_prior_sd=1.0)
    cal_1 = cast(MLPECalibrationHead, fit_calibration_head(reg_1, obs_1, model, loss=loss)).for_region(reg_1.name)
    cal_10 = cast(MLPECalibrationHead, fit_calibration_head(reg_10, obs_10, model, loss=loss)).for_region(reg_10.name)
    assert cal_10.sat_beta == pytest.approx(cal_1.sat_beta, rel=1e-4)
    assert cal_10.ml_log_likelihood == pytest.approx(cal_1.ml_log_likelihood, abs=1e-4)
    assert cal_10.saturation_scale == pytest.approx(100.0 * cal_1.saturation_scale, rel=1e-6)


def _small_grid_problem(*, patch_size: int = 4, grid: int = 16, n_pops: int = 6, linear: bool = False):
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(grid, grid, 2))
    features = cx.field(
        raw,
        "row",
        "column",
        cx.LabeledAxis("feature", np.array(["canopy", "elev"])),
    )
    positions = [[2, 2], [2, 14], [14, 2], [14, 14], [6, 10], [10, 6]][:n_pops]
    pop_ids = tuple(f"pop{i}" for i in range(n_pops))
    region = RegionBatch("patchland", features, pop_ids, positions)
    pairs = list(combinations(pop_ids, 2))
    coords = np.array(positions, dtype=np.float64)
    dists = np.array(
        [np.linalg.norm(coords[int(a[3:])] - coords[int(b[3:])]) for a, b in pairs], dtype=np.float64
    )
    if linear:
        vals = 0.02 * dists + 0.01 + rng.uniform(0.0, 0.005, size=len(pairs))
    else:
        u = dists / np.mean(dists)
        vals = 0.35 * (1.2 * u / (1.0 + 1.2 * u)) + 0.02 + rng.uniform(0.0, 0.01, size=len(pairs))
    obs = PairwiseObservations.from_pairs(
        pairs, vals, target=TargetSpec("pairwise Fst", units="proportion", transform="odds")
    )
    return region, obs, patch_size


@pytest.mark.parametrize("kind", ["exp", "rational"])
def test_regularized_sat_head_lbfgs_converges_on_linear_data(kind: str):
    region, obs, patch_size = _small_grid_problem(patch_size=4, grid=16, n_pops=6, linear=True)
    model = LogLinearConductance(2, patch_size=patch_size)
    penalty = RidgePenalty(
        prior_sd=(1.5, 0.01),
        where=lambda m: (m.coefficients, m.intercepts),
        prior_mean=(0.0, 0.0),
    )
    config = TrainingConfig(
        loss=MLPELoss(),
        optimizer=optax.lbfgs(),
        steps=100,
        eval_every=25,
        gradient_tolerance=1e-6,
        penalty=penalty,
        seed=11,
        sat_head=True,
        sat_head_type=kind,
        sat_beta_prior_sd=1.0,
    )
    state = train(region, obs, distance_model=model, config=config)
    assert state.converged is True
    cal = cast(MLPECalibrationHead, state.selected_model.calibration_head).for_region(region.name)
    assert cal.sat_beta is not None
    assert 0.0 <= cal.sat_beta < 1.0


@pytest.mark.parametrize("kind", ["exp", "rational"])
def test_train_sat_head_loglinear_validation_and_persistence(tmp_path, kind: str):
    region, obs, patch_size = _small_grid_problem(patch_size=4, grid=16, n_pops=6)
    train_pairs = [p for p in obs.observed_pairs if "pop5" not in p]
    val_pairs = [p for p in obs.observed_pairs if "pop5" in p]
    train_obs = obs.select_pairs(train_pairs)
    val_obs = obs.select_pairs(val_pairs)

    model = LogLinearConductance(2, patch_size=patch_size)
    penalty = RidgePenalty(
        prior_sd=(1.5, 0.01),
        where=lambda m: (m.coefficients, m.intercepts),
        prior_mean=(0.0, 0.0),
    )
    config = TrainingConfig(
        loss=MLPELoss(),
        optimizer=optax.lbfgs(),
        steps=10,
        eval_every=5,
        penalty=penalty,
        seed=11,
    )
    state = train(
        region,
        train_obs,
        distance_model=model,
        config=config,
        validation=(region, val_obs),
        sat_head=True,
        sat_head_type=kind,
        sat_beta_prior_sd=1.0,
    )
    assert state.config.sat_head is True
    assert state.config.sat_head_type == kind
    assert state.config.loss.sat_head_type == kind
    cal = cast(MLPECalibrationHead, state.selected_model.calibration_head).for_region(region.name)
    assert cal.saturation_kind == kind
    assert cal.sat_beta is not None and cal.sat_beta >= 0.0
    assert cal.saturation_scale is not None and cal.saturation_scale > 0.0

    fitted_head = fit_calibration_head(
        region,
        train_obs,
        state.selected_model.distance_model,
        loss=MLPELoss(sat_head=True, sat_head_type=kind, sat_beta_prior_sd=1.0),
    )
    assert isinstance(fitted_head, MLPECalibrationHead)

    save_path = tmp_path / f"ll_sat_{kind}.eqx"
    save_model(save_path, state.selected_model)
    restored = load_model(save_path, distance_model=model)
    assert eqx.tree_equal(restored, state.selected_model)
    np.testing.assert_allclose(
        restored.predict(region, val_pairs).values,
        state.selected_model.predict(region, val_pairs).values,
        rtol=1e-12,
    )


@pytest.mark.parametrize("kind", ["exp", "rational"])
def test_train_sat_head_resnet_and_log1p_persistence(tmp_path, kind: str):
    region, obs, patch_size = _small_grid_problem(patch_size=4, grid=16, n_pops=6)
    resnet = ResNet9Conductance(
        2,
        patch_size=patch_size,
        channels=(8, 8, 8),
        key=jax.random.key(0),
    )
    state_mlpe = train(
        region,
        obs,
        distance_model=resnet,
        config=TrainingConfig(loss=MLPELoss(), optimizer=optax.adam(1e-3), steps=3, eval_every=3),
        sat_head=True,
        sat_head_type=kind,
    )
    cal = cast(MLPECalibrationHead, state_mlpe.selected_model.calibration_head).for_region(region.name)
    assert cal.saturation_kind == kind
    assert cal.sat_beta is not None and cal.sat_beta >= 0.0

    ll = LogLinearConductance(2, patch_size=patch_size)
    state_log1p = train(
        region,
        obs,
        distance_model=ll,
        config=TrainingConfig(
            loss=Log1pLoss(sat_head=True, sat_head_type=kind, sat_beta_prior_sd=1.0),
            optimizer=optax.adam(1e-2),
            steps=5,
            eval_every=5,
        ),
    )
    assert isinstance(state_log1p.selected_model.calibration_head, DirectCalibrationHead)
    assert state_log1p.selected_model.calibration_head.saturation_params is not None
    assert state_log1p.selected_model.calibration_head.saturation_kind == kind
    log1p_fit_head = fit_calibration_head(
        region,
        obs,
        state_log1p.selected_model.distance_model,
        loss=Log1pLoss(sat_head=True, sat_head_type=kind, sat_beta_prior_sd=1.0),
    )
    assert isinstance(log1p_fit_head, DirectCalibrationHead)
    assert log1p_fit_head.saturation_params is not None
    assert log1p_fit_head.saturation_kind == kind

    save_path = tmp_path / f"log1p_sat_{kind}.eqx"
    save_model(save_path, state_log1p.selected_model)
    restored = load_model(save_path, distance_model=ll)
    assert eqx.tree_equal(restored, state_log1p.selected_model)
    np.testing.assert_allclose(
        restored.predict(region, obs.observed_pairs).values,
        state_log1p.selected_model.predict(region, obs.observed_pairs).values,
        rtol=1e-12,
    )
