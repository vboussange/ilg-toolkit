"""Log-linear patch encoder with optional generalized Hölder power-mean pooling."""

import math
from collections.abc import Mapping, Sequence
from functools import partial
from numbers import Real
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np

from .._checks import _positive_integer, _require_float64
from .._training_utils import _prepare_training_inputs
from ..data import _feature_names, PairwiseObservations, RegionBatch
from ..losses import AbstractLoss
from ..resistance import _effective_resistance, _resistance_solver
from .base import (
    _check_regions,
    _model_species,
    _prepare_distance_context,
    _species_names,
    _species_rows,
    ConductanceModel,
)
from .common import _encode_patches


_SEARCH_GRID_SIZE = 256
_REFINEMENT_STEPS = 40
_IMPROVEMENT_RTOL = 1e-9
_CAP_SCALE = 0.1
_ALPHA_TAYLOR_THRESHOLD = 1e-3
_POOLING_MODES = ("mean", "holder")


def _holder_power_mean(log_c_patches: jax.Array, alpha: jax.Array) -> jax.Array:
    r"""Computes the exact smooth Hölder power-mean of positive conductances ``exp(log_c_patches)``.

    Given patch log-conductances of shape ``(H_c, W_c, P * P)`` and scalar exponent
    ``alpha``, evaluates:

    .. math::
        c_{\text{eff}} = \left(\frac{1}{P^2} \sum_{i=1}^{P^2} c_i^{\alpha}\right)^{1/\alpha}
        = \exp\left(\frac{\operatorname{logsumexp}(\alpha \log c) - \log(P^2)}{\alpha}\right)

    with an exact smooth Taylor expansion around ``alpha = 0`` (geometric mean).
    """
    z = jnp.asarray(log_c_patches)
    n_pix = z.shape[-1]
    mean_z = jnp.mean(z, axis=-1)
    dz = z - mean_z[..., None]
    var_z = jnp.mean(jnp.square(dz), axis=-1)
    skew_z = jnp.mean(dz * dz * dz, axis=-1)

    safe_alpha = jnp.where(jnp.abs(alpha) < _ALPHA_TAYLOR_THRESHOLD, 1.0, alpha)
    exact_log = (
        mean_z
        + (jax.scipy.special.logsumexp(safe_alpha * dz, axis=-1) - math.log(n_pix)) / safe_alpha
    )
    taylor_log = mean_z + 0.5 * alpha * var_z + (alpha * alpha / 6.0) * skew_z
    log_eff = jnp.where(jnp.abs(alpha) < _ALPHA_TAYLOR_THRESHOLD, taylor_log, exact_log)
    return jnp.exp(log_eff)


@final
class LogLinearConductance(ConductanceModel):
    r"""A log-linear patch encoder with species-specific coefficients.

    Supports two sub-patch aggregation modes:

    - ``pooling="mean"`` (default): averages landscape features over each
      ``patch_size x patch_size`` patch before applying the log-linear map.
    - ``pooling="holder"``: predicts log-conductance at native feature resolution
      and aggregates conductances across each patch via a learnable generalized
      Hölder power-mean with exponent :math:`\alpha_s = \alpha_{\max} \tanh(\text{raw\_alpha}_s)`
      (:math:`\alpha = -1` harmonic/bottleneck, :math:`\alpha = 0` geometric/2D
      isotropic limit, :math:`\alpha = +1` arithmetic/parallel corridors).

    Conductance is ``min_conductance + exp(predictor)``, capped smoothly at
    ``max_conductance``.

    Args:
        in_channels: Number of landscape features, in their retained feature order.
        species: Species names, one coefficient row each; ``None`` models one unnamed species.
        patch_size: Side length of square raster patches, default 32.
        patch_microbatch_size: Maximum patches encoded together; ``None`` encodes all at once.
        min_conductance: Positive conductance floor, default 0.01.
        max_conductance: Positive conductance cap, default 1000.0.
        pooling: Sub-patch pooling mode, ``"mean"`` (default) or ``"holder"``.
        alpha_max: Smooth bound :math:`|\alpha_s| < \alpha_{\max}` when ``pooling="holder"``.
        solver: Resistance solver, or ``None`` for JAXScape's default solver.
    """

    coefficients: jax.Array
    intercepts: jax.Array
    raw_alpha: jax.Array | None
    species: tuple[str, ...] | None = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    patch_microbatch_size: int | None = eqx.field(static=True)
    min_conductance: float = eqx.field(static=True)
    max_conductance: float = eqx.field(static=True)
    pooling: str = eqx.field(static=True)
    alpha_max: float = eqx.field(static=True)
    solver: lx.AbstractLinearSolver = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        *,
        species: Sequence[str] | None = None,
        patch_size: int = 32,
        patch_microbatch_size: int | None = None,
        min_conductance: float = 0.01,
        max_conductance: float = 1000.0,
        pooling: str = "mean",
        alpha_max: float = 1.5,
        solver: lx.AbstractLinearSolver | None = None,
    ):
        in_channels = _positive_integer("in_channels", in_channels)
        species = _species_names(species)
        patch_size = _positive_integer("patch_size", patch_size)
        if pooling not in _POOLING_MODES:
            raise ValueError(f"pooling must be one of {_POOLING_MODES!r}, got {pooling!r}")
        if (
            isinstance(alpha_max, bool)
            or not isinstance(alpha_max, Real)
            or not math.isfinite(alpha_max)
            or alpha_max <= 0
        ):
            raise ValueError("alpha_max must be a finite positive real number")
        if (
            any(
                isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                for value in (min_conductance, max_conductance)
            )
            or not 0 < min_conductance < max_conductance
        ):
            raise ValueError(
                "Require finite conductance bounds 0 < min_conductance < max_conductance"
            )
        patch_microbatch_size = _positive_integer(
            "patch_microbatch_size", patch_microbatch_size, optional=True
        )
        solver = _resistance_solver(solver)
        self.species = species
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.patch_microbatch_size = patch_microbatch_size
        self.min_conductance = float(min_conductance)
        self.max_conductance = float(max_conductance)
        self.pooling = pooling
        self.alpha_max = float(alpha_max)
        self.solver = solver
        count = _species_rows(species)
        self.coefficients = jnp.zeros((count, in_channels))
        self.intercepts = jnp.zeros(count)
        self.raw_alpha = jnp.zeros(count) if pooling == "holder" else None

    def pooling_alpha(self, species_index: int | jax.Array) -> jax.Array | None:
        """Returns one species' bounded Hölder exponent ``alpha_s`` when ``pooling="holder"``."""
        if self.pooling != "holder" or self.raw_alpha is None:
            return None
        return self.alpha_max * jnp.tanh(self.raw_alpha[species_index])

    def backbone(self, features: jax.Array) -> jax.Array:
        """Prepares patch features (patch means for ``"mean"``, full patches for ``"holder"``)."""
        if features.ndim != 3 or features.shape[-1] != self.in_channels:
            raise ValueError(f"Expected row, column, feature data with {self.in_channels} features")
        if self.pooling == "mean":
            return _encode_patches(self, features, partial(jnp.mean, axis=(1, 2)))
        h, w, c = features.shape
        p = self.patch_size
        if h % p != 0 or w % p != 0:
            raise ValueError(f"Raster dimensions {(h, w)} must be divisible by patch_size={p}")
        return features.reshape(h // p, p, w // p, p, c).transpose(0, 2, 1, 3, 4)

    def _predictor_to_conductance(self, predictor: jax.Array) -> jax.Array:
        return jnp.clip(
            jnp.exp(self._capped(predictor)) + self.min_conductance,
            self.min_conductance,
            self.max_conductance,
        )

    def conductance(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Computes one species' coarse conductance surface on the circuit grid."""
        if self.pooling == "mean":
            return self._predictor_to_conductance(self._linear_predictor(latent, species_index))
        # latent has shape (H_c, W_c, p, p, C)
        predictor = self._linear_predictor(latent, species_index)
        c_fine = self._predictor_to_conductance(predictor)
        h_c, w_c, p1, p2 = c_fine.shape
        log_c_patches = jnp.log(c_fine).reshape(h_c, w_c, p1 * p2)
        alpha = self.pooling_alpha(species_index)
        assert alpha is not None
        return jnp.clip(
            _holder_power_mean(log_c_patches, alpha),
            self.min_conductance,
            self.max_conductance,
        )

    def conductance_high_res(
        self, features: jax.Array, species_index: int | jax.Array = 0
    ) -> jax.Array:
        """Evaluates conductance at native input feature resolution (e.g. ``10 m`` or ``30 m``)."""
        if features.ndim != 3 or features.shape[-1] != self.in_channels:
            raise ValueError(
                f"Expected (H, W, {self.in_channels}) feature array, got {features.shape}"
            )
        return self._predictor_to_conductance(self._linear_predictor(features, species_index))

    def is_saturated(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Returns where one species' conductance sits at the conductance floor or cap."""
        predictor = self._linear_predictor(latent, species_index)
        below_floor = jnp.exp(predictor) < self.min_conductance
        return below_floor | (predictor >= self._ceiling())

    def _linear_predictor(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        return latent @ self.coefficients[species_index] + self.intercepts[species_index]

    def _ceiling(self) -> jax.Array:
        return jnp.log(self.max_conductance - self.min_conductance)

    def _capped(self, predictor: jax.Array) -> jax.Array:
        ceiling = self._ceiling()
        return ceiling - _CAP_SCALE * jax.nn.softplus((ceiling - predictor) / _CAP_SCALE)

    def _uncapped(self, excess: jax.Array) -> jax.Array:
        return excess - _CAP_SCALE * jnp.log(-jnp.expm1((excess - self._ceiling()) / _CAP_SCALE))

    def feature_effects(self, feature_names: Sequence[str]) -> dict[str, tuple[float, ...]]:
        """Returns each feature's log-conductance coefficient per species, by feature name."""
        names = _feature_names(feature_names)
        if len(names) != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} feature names, one per feature, got {len(names)}"
            )
        coefficients = np.asarray(self.coefficients, dtype=np.float64).T.tolist()
        return {name: tuple(values) for name, values in zip(names, coefficients, strict=True)}


def initialize_uniform_conductance(
    model: LogLinearConductance,
    region: RegionBatch | Sequence[RegionBatch] | Mapping[str, RegionBatch],
    observations: PairwiseObservations
    | Sequence[PairwiseObservations | Sequence[PairwiseObservations]]
    | Mapping[str, PairwiseObservations | Sequence[PairwiseObservations]],
    loss: AbstractLoss,
) -> LogLinearConductance:
    """Initializes a log-linear patch encoder at the best uniform conductance."""
    _require_float64()
    if not isinstance(model, LogLinearConductance):
        raise TypeError("initialize_uniform_conductance requires a LogLinearConductance")
    if not isinstance(loss, AbstractLoss):
        raise TypeError("loss must be an AbstractLoss")
    prepared = _prepare_training_inputs(region, observations, model.species)
    _check_regions(model, prepared.regions)
    if prepared.inputs[0].region.feature_array.shape[-1] != model.in_channels:
        raise ValueError(f"Expected landscape features with {model.in_channels} channels")
    groups = prepared.training
    regions = {item.region.name: item.region for item in prepared.inputs}
    unit_resistances = _unit_conductance_resistances(model, regions)
    contexts = {
        group.key: loss._prepare(group.region, group.observations, training=True)
        for group in groups
    }
    loss_state = loss._initialize(contexts)
    bounds = np.asarray([math.log(model.min_conductance), math.log(model.max_conductance)])
    intercepts = np.array(model.intercepts)
    for index in range(len(_model_species(model))):
        selected = [group for group in groups if group.species_index == index]
        if not selected:
            continue
        distances = []
        for group in selected:
            matrix_rows, resistances = unit_resistances[group.region.name]
            rows = np.asarray(
                [matrix_rows[pixel] for pixel in group.region.pixel_nodes.tolist()], dtype=np.intp
            )
            left, right = contexts[group.key].pairs
            distances.append(resistances[rows[np.asarray(left)], rows[np.asarray(right)]])
        intercepts[index] = _best_intercept(
            loss,
            tuple(distances),
            tuple(contexts[group.key] for group in selected),
            tuple(loss._group_state(loss_state, group.key) for group in selected),
            np.asarray([group.loss_weight for group in selected]),
            bounds,
            model,
            index,
        )
    return eqx.tree_at(
        lambda current: (current.coefficients, current.intercepts),
        model,
        (jnp.zeros_like(model.coefficients), jnp.asarray(intercepts)),
    )


def _unit_conductance_resistances(
    model: LogLinearConductance, regions: Mapping[str, RegionBatch]
) -> dict[str, tuple[dict[int, int], np.ndarray]]:
    contexts = {}
    results = {}
    for name, region in regions.items():
        raster_shape = region.feature_array.shape[:2]
        context = contexts.get(raster_shape)
        if context is None:
            context = _prepare_distance_context(model, region.feature_array)
        assert context is not None
        pixels = np.asarray(region.pixel_nodes)
        patch_rows, patch_columns = (np.asarray(region.grid_positions) // model.patch_size).T
        vertices = patch_rows * (region.feature_array.shape[1] // model.patch_size) + patch_columns
        unique = np.unique(vertices)
        rows = np.searchsorted(unique, vertices)
        surface = np.ones(context.graph_shape, dtype=model.intercepts.dtype)
        resistances, contexts[raster_shape] = _effective_resistance(
            surface, unique, context=context
        )
        results[name] = (
            dict(zip(pixels.tolist(), rows.tolist(), strict=True)),
            np.asarray(resistances),
        )
    return results


def _species_loss(log_conductance, loss, distances, contexts, states, weights):
    conductance = jnp.exp(log_conductance)
    values = [
        loss._value(unit / conductance, context, state)
        for unit, context, state in zip(distances, contexts, states, strict=True)
    ]
    return jnp.dot(weights, jnp.stack(values))


@eqx.filter_jit
def _best_intercept(loss, distances, contexts, states, weights, bounds, model, species_index):
    intercept = model.intercepts[species_index]
    current = jnp.log(model.min_conductance + jnp.exp(model._capped(intercept)))
    log_conductance = _best_log_conductance(
        loss, distances, contexts, states, weights, bounds, current
    )
    excess = bounds[0] + jnp.log(jnp.expm1(log_conductance - bounds[0]))
    best = jnp.where(log_conductance == current, intercept, model._uncapped(excess))
    return best.astype(model.intercepts.dtype)


def _best_log_conductance(loss, distances, contexts, states, weights, bounds, current):
    def value(log_conductance):
        return _species_loss(log_conductance, loss, distances, contexts, states, weights)

    lower, upper = bounds
    grid = lower + (upper - lower) * jnp.arange(1, _SEARCH_GRID_SIZE + 1) / (_SEARCH_GRID_SIZE + 1)
    best = jnp.argmin(jax.vmap(value)(grid))
    edges = jnp.concatenate([lower[None], grid, upper[None]])
    ratio = (math.sqrt(5) - 1) / 2

    def refine(_, bracket):
        left, right = bracket
        inner_left = right - ratio * (right - left)
        inner_right = left + ratio * (right - left)
        keep_left = value(inner_left) < value(inner_right)
        return jnp.where(keep_left, left, inner_left), jnp.where(keep_left, inner_right, right)

    left, right = jax.lax.fori_loop(0, _REFINEMENT_STEPS, refine, (edges[best], edges[best + 2]))
    refined = (left + right) / 2
    current_value = value(current)
    improves = ~jnp.isfinite(current_value) | (
        value(refined) < current_value - _IMPROVEMENT_RTOL * jnp.abs(current_value)
    )
    inside = (current > lower) & (current < upper)
    return jnp.where(improves | ~inside, refined, current)
