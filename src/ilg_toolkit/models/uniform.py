"""Uniform (empty-grid) conductance baseline on the circuit graph."""

from collections.abc import Sequence
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from .._checks import _positive_integer
from ..resistance import _resistance_solver
from .base import _species_names, ConductanceModel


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
    """

    species: tuple[str, ...] | None = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    solver: lx.AbstractLinearSolver = eqx.field(static=True)

    def __init__(
        self,
        *,
        species: Sequence[str] | None = None,
        patch_size: int = 32,
        solver: lx.AbstractLinearSolver | None = None,
    ):
        self.species = _species_names(species)
        self.patch_size = _positive_integer("patch_size", patch_size)
        self.solver = _resistance_solver(solver)

    def backbone(self, features: jax.Array) -> jax.Array:
        """Returns a zero-channel vertex grid matching the patch layout without reading features."""
        if features.ndim != 3:
            raise ValueError(f"Expected row, column, feature data, got shape {features.shape}")
        rows, columns = features.shape[0] // self.patch_size, features.shape[1] // self.patch_size
        return jnp.zeros((rows, columns, 0), dtype=jnp.float64)

    def conductance(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Returns an identically uniform positive conductance surface (``1.0`` everywhere)."""
        del species_index
        return jnp.ones(latent.shape[:2], dtype=jnp.float64)
