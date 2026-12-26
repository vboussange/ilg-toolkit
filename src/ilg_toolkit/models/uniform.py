"""Uniform (empty-grid) conductance baseline on the circuit graph."""

import math
from collections.abc import Sequence
from numbers import Real
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from .._checks import _positive_integer
from ..resistance import _resistance_solver
from .base import _species_names, _species_rows, ConductanceModel


_CAP_SCALE = 0.1


@final
class UniformConductance(ConductanceModel):
    r"""Feature-independent uniform conductance surface (:math:`c_p \equiv 1`) on the 2D lattice.

    Isolates the pure 2D circuit-theory / domain-geometry effect (boundary pinching
    and logarithmic 2D Green's function scaling) from any learned environmental
    conductance heterogeneity.

    Args:
        species: Optional species names for multi-species API compatibility; ``None``
            (default) models one unnamed species.
        patch_size: Side length of square raster patches, default 32. Both raster
            dimensions must be divisible by it.
        solver: Resistance solver of the effective-resistance layer, or ``None``
            (default) for JAXScape's default solver.
        grounded: Whether to apply a trainable Laplacian screening term
            ``L + gamma * I``. Defaults to ``False`` (pure unscreened empty grid).
        initial_screening: Initial positive screening ``gamma`` when ``grounded=True``.
        min_screening: Lower screening floor when ``grounded=True``.
        max_screening: Upper screening cap when ``grounded=True``.
    """

    log_screening: jax.Array | None = None
    species: tuple[str, ...] | None = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    solver: lx.AbstractLinearSolver = eqx.field(static=True)
    grounded: bool = eqx.field(default=False, static=True)
    min_screening: float = eqx.field(default=1e-6, static=True)
    max_screening: float = eqx.field(default=100.0, static=True)

    def __init__(
        self,
        *,
        species: Sequence[str] | None = None,
        patch_size: int = 32,
        solver: lx.AbstractLinearSolver | None = None,
        grounded: bool = False,
        initial_screening: float = 1e-2,
        min_screening: float = 1e-6,
        max_screening: float = 100.0,
    ):
        species = _species_names(species)
        patch_size = _positive_integer("patch_size", patch_size)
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
        solver = _resistance_solver(solver)
        self.species = species
        self.patch_size = patch_size
        self.solver = solver
        self.grounded = grounded
        self.min_screening = float(min_screening)
        self.max_screening = float(max_screening)
        count = _species_rows(species)
        self.log_screening = (
            jnp.full(count, math.log(float(initial_screening) - float(min_screening)))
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
        """Returns a zero-channel vertex grid matching the patch layout without reading feature values."""
        if features.ndim != 3:
            raise ValueError(f"Expected row, column, feature data, got shape {features.shape}")
        rows, columns = features.shape[0] // self.patch_size, features.shape[1] // self.patch_size
        return jnp.zeros((rows, columns, 0), dtype=jnp.float64)

    def conductance(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Returns an identically uniform positive conductance surface (``1.0`` everywhere)."""
        del species_index
        return jnp.ones(latent.shape[:2], dtype=jnp.float64)
