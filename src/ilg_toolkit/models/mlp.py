"""Residual MLP patch encoder from patch-averaged landscape features."""

import math
from collections.abc import Sequence
from functools import partial
from numbers import Real
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from .._checks import _positive_integer
from ..resistance import _resistance_solver
from .base import _species_names, _species_rows, ConductanceModel
from .common import _encode_patches


_CAP_SCALE = 0.1


@final
class ResidualMLPConductance(ConductanceModel):
    r"""A patch-averaged residual MLP conductance encoder with a log-linear skip path.

    For each patch :math:`p` and species :math:`s`, the log-conductance predictor combines
    a direct linear skip term with a 2-layer smooth ``SiLU`` MLP:

    .. math::
        \eta_{p,s} = (\mathbf{x}_p^\top \mathbf{w}_{\text{lin},s} + b_{0,s})
        + \mathbf{v}_{2,s}^\top \mathrm{SiLU}(W_1 \mathbf{x}_p + \mathbf{b}_1),

    mapped to conductance via ``min_conductance + exp_capped(eta_{p,s})`` using the
    exact same smooth floor/ceiling parameterization as ``LogLinearConductance``.

    Args:
        in_channels: Number of landscape features in channel order.
        hidden_dim: Number of hidden units in the MLP branch (e.g. 16 or 64).
        species: Optional species names; ``None`` models one unnamed species.
        patch_size: Side length of square raster patches, default 32.
        patch_microbatch_size: Maximum patches encoded together; ``None`` encodes all.
        min_conductance: Positive conductance floor, default 0.01.
        max_conductance: Positive conductance cap, default 1000.0.
        solver: Resistance solver of the effective-resistance layer, or ``None``.
        grounded: Whether to apply trainable Laplacian screening ``L + gamma * I``.
        initial_screening: Initial screening ``gamma`` when ``grounded=True``.
        min_screening: Lower screening floor when ``grounded=True``.
        max_screening: Upper screening cap when ``grounded=True``.
        init_scale: Balanced initialization scale for ``hidden_weight`` and
            ``output_weight`` to avoid the ``(0, 0)`` L-BFGS saddle point.
        key: JAX PRNGKey for initializing the MLP weights.
    """

    coefficients: jax.Array
    intercepts: jax.Array
    hidden_weight: jax.Array
    hidden_bias: jax.Array
    output_weight: jax.Array
    log_screening: jax.Array | None
    species: tuple[str, ...] | None = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    patch_microbatch_size: int | None = eqx.field(static=True)
    min_conductance: float = eqx.field(static=True)
    max_conductance: float = eqx.field(static=True)
    solver: lx.AbstractLinearSolver = eqx.field(static=True)
    grounded: bool = eqx.field(static=True)
    min_screening: float = eqx.field(static=True)
    max_screening: float = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_dim: int = 16,
        species: Sequence[str] | None = None,
        patch_size: int = 32,
        patch_microbatch_size: int | None = None,
        min_conductance: float = 0.01,
        max_conductance: float = 1000.0,
        solver: lx.AbstractLinearSolver | None = None,
        grounded: bool = False,
        initial_screening: float = 1e-2,
        min_screening: float = 1e-6,
        max_screening: float = 100.0,
        init_scale: float = 0.25,
        key: jax.Array,
    ):
        in_channels = _positive_integer("in_channels", in_channels)
        hidden_dim = _positive_integer("hidden_dim", hidden_dim)
        species = _species_names(species)
        patch_size = _positive_integer("patch_size", patch_size)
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
        if not isinstance(grounded, bool):
            raise TypeError("grounded must be a bool")
        if (
            any(
                isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
                for value in (initial_screening, min_screening, max_screening)
            )
            or not 0 < min_screening < initial_screening < max_screening
        ):
            raise ValueError(
                "Require finite screening bounds 0 < min_screening < initial_screening < max_screening"
            )
        if (
            isinstance(init_scale, bool)
            or not isinstance(init_scale, Real)
            or not math.isfinite(init_scale)
            or init_scale <= 0
        ):
            raise ValueError("init_scale must be a finite positive real number")
        patch_microbatch_size = _positive_integer(
            "patch_microbatch_size", patch_microbatch_size, optional=True
        )
        solver = _resistance_solver(solver)
        self.species = species
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.patch_microbatch_size = patch_microbatch_size
        self.min_conductance = float(min_conductance)
        self.max_conductance = float(max_conductance)
        self.solver = solver
        self.grounded = grounded
        self.min_screening = float(min_screening)
        self.max_screening = float(max_screening)

        count = _species_rows(species)
        k1, k2 = jax.random.split(key)
        self.coefficients = jnp.zeros((count, in_channels), dtype=jnp.float64)
        self.intercepts = jnp.zeros(count, dtype=jnp.float64)
        self.hidden_weight = jax.random.normal(
            k1, (hidden_dim, in_channels), dtype=jnp.float64
        ) * (float(init_scale) / math.sqrt(in_channels * math.sqrt(hidden_dim)))
        self.hidden_bias = jnp.zeros(hidden_dim, dtype=jnp.float64)
        self.output_weight = jax.random.normal(
            k2, (count, hidden_dim), dtype=jnp.float64
        ) * (float(init_scale) / (hidden_dim ** 0.25))
        self.log_screening = (
            jnp.full(
                count,
                math.log(float(initial_screening) - float(min_screening)),
                dtype=jnp.float64,
            )
            if grounded
            else None
        )

    @property
    def log_gamma(self) -> jax.Array | None:
        """Alias for ``log_screening`` (the trainable log-screening parameter of ``L + gamma * I``)."""
        return self.log_screening

    def screening(self, species_index: int | jax.Array) -> jax.Array | None:
        """Returns one species' positive screening parameter ``gamma`` for ``L + gamma * I``, or ``None``."""
        if not self.grounded or self.log_screening is None:
            return None
        raw = self.log_screening[species_index]
        ceiling = jnp.log(self.max_screening - self.min_screening)
        capped = ceiling - _CAP_SCALE * jax.nn.softplus((ceiling - raw) / _CAP_SCALE)
        return jnp.clip(
            jnp.exp(capped) + self.min_screening,
            self.min_screening,
            self.max_screening,
        )

    def backbone(self, features: jax.Array) -> jax.Array:
        """Averages landscape features over each patch."""
        if features.ndim != 3 or features.shape[-1] != self.in_channels:
            raise ValueError(f"Expected row, column, feature data with {self.in_channels} features")
        return _encode_patches(self, features, partial(jnp.mean, axis=(1, 2)))

    def _predictor(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        linear = latent @ self.coefficients[species_index] + self.intercepts[species_index]
        hidden = jax.nn.silu(latent @ self.hidden_weight.T + self.hidden_bias)
        return linear + (hidden @ self.output_weight[species_index])

    def _ceiling(self) -> jax.Array:
        return jnp.log(self.max_conductance - self.min_conductance)

    def _capped(self, predictor: jax.Array) -> jax.Array:
        ceiling = self._ceiling()
        return ceiling - _CAP_SCALE * jax.nn.softplus((ceiling - predictor) / _CAP_SCALE)

    def conductance(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Computes one species' conductance surface from patch-averaged landscape features."""
        predictor = self._predictor(latent, species_index)
        return jnp.clip(
            jnp.exp(self._capped(predictor)) + self.min_conductance,
            self.min_conductance,
            self.max_conductance,
        )

    def is_saturated(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Returns where one species' conductance sits at the conductance floor or cap."""
        predictor = self._predictor(latent, species_index)
        below_floor = jnp.exp(predictor) < self.min_conductance
        return below_floor | (predictor >= self._ceiling())
