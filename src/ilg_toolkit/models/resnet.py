"""A ResNet9 patch encoder mapping raster patches to vertex conductances."""

from __future__ import annotations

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
from .common import _encode_patches


@final
class _ResidualBlock(eqx.Module):
    """Two convolutions with GroupNorm and an identity skip connection."""

    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d
    norm1: eqx.nn.GroupNorm
    norm2: eqx.nn.GroupNorm

    def __init__(self, channels: int, *, key: jax.Array):
        first, second = jax.random.split(key)
        self.conv1 = eqx.nn.Conv2d(channels, channels, 3, padding=1, dtype=jnp.float32, key=first)
        self.conv2 = eqx.nn.Conv2d(channels, channels, 3, padding=1, dtype=jnp.float32, key=second)
        self.norm1 = eqx.nn.GroupNorm(8, channels, dtype=jnp.float32)
        self.norm2 = eqx.nn.GroupNorm(8, channels, dtype=jnp.float32)

    def __call__(self, inputs: jax.Array) -> jax.Array:
        """Applies the residual block to one channel-first feature map."""
        residual = inputs
        outputs = jax.nn.relu(self.norm1(self.conv1(inputs)))
        outputs = self.norm2(self.conv2(outputs))
        return jax.nn.relu(outputs + residual)


@eqx.filter_jit
def _initial_layers(in_channels: int, channels: tuple[int, int, int], outputs: int, key: jax.Array):
    """Initializes the ResNet9 layers in one compiled program.

    Eager initialization compiles the random draw of each weight shape separately;
    on CPU those compilations dominate construction time.
    """
    first, second, third = channels
    keys = jax.random.split(key, 8)
    return (
        eqx.nn.Conv2d(in_channels, first, 3, padding=1, dtype=jnp.float32, key=keys[0]),
        eqx.nn.GroupNorm(8, first, dtype=jnp.float32),
        _ResidualBlock(first, key=keys[1]),
        eqx.nn.Conv2d(first, second, 3, padding=1, dtype=jnp.float32, key=keys[2]),
        eqx.nn.GroupNorm(8, second, dtype=jnp.float32),
        _ResidualBlock(second, key=keys[3]),
        eqx.nn.Conv2d(second, third, 3, padding=1, dtype=jnp.float32, key=keys[4]),
        eqx.nn.GroupNorm(8, third, dtype=jnp.float32),
        eqx.nn.Linear(third, outputs, dtype=jnp.float32, key=keys[5]),
    )


@final
class ResNet9Conductance(ConductanceModel):
    """A ResNet9 patch encoder mapping each raster patch to one vertex conductance.

    A backbone of convolutions, two residual blocks and spatial pooling encodes
    each patch; a species-specific head maps the encoding to a positive
    conductance through a linear map, softplus and ``min_conductance``.

    Args:
        in_channels:
            Number of landscape features, in their retained feature order.
        species: Species names, one output row each in parameter order; ``None``
            (default) models one unnamed species. The convolutional layers are
            shared by all regions and species.
        patch_size: Square patch side length, at least 4 (default 4). Raster dimensions
            must be divisible by it; output shape is
            ``(rows // patch_size, columns // patch_size)``. Sampling units in the
            same patch share a vertex.
        channels: Widths of the three convolutional stages, default ``(64, 128, 256)``
            as in the paper. Each width is a positive multiple of 8, the GroupNorm
            group count.
        min_conductance: Positive conductance floor added after softplus, default 1e-6.
        patch_microbatch_size: Maximum patches encoded together; ``None`` encodes
            all patches at once. Lower values trade throughput for peak activation
            memory; predictions stay the same.
        solver: Resistance solver of the effective-resistance layer: a Lineax solver
            that ``jaxscape.ResistanceDistance(solver=...)`` accepts, with its own
            settings, which must hold no JAX arrays, or ``None`` (default) for JAXScape's
            default solver, ``ResistanceDistance().solver``.
        key: JAX random key for reproducible parameter initialization.

    Notes:
        Convolutions and GroupNorm use float32 parameters; effective resistance
        uses float64. Each patch is encoded on its own; the conductance grid graph
        connects the conductances of neighboring patches.
    """

    conv1: eqx.nn.Conv2d
    conv2: eqx.nn.Conv2d
    conv3: eqx.nn.Conv2d
    norm1: eqx.nn.GroupNorm
    norm2: eqx.nn.GroupNorm
    norm3: eqx.nn.GroupNorm
    residual1: _ResidualBlock
    residual2: _ResidualBlock
    output: eqx.nn.Linear
    log_screening: jax.Array | None = None
    species: tuple[str, ...] | None = eqx.field(static=True)
    channels: tuple[int, int, int] = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    min_conductance: float = eqx.field(static=True)
    patch_microbatch_size: int | None = eqx.field(static=True)
    solver: lx.AbstractLinearSolver = eqx.field(static=True)
    grounded: bool = eqx.field(default=False, static=True)
    min_screening: float = eqx.field(default=1e-6, static=True)
    max_screening: float = eqx.field(default=100.0, static=True)

    def __init__(
        self,
        in_channels: int,
        *,
        species: Sequence[str] | None = None,
        patch_size: int = 4,
        channels: tuple[int, int, int] = (64, 128, 256),
        min_conductance: float = 1e-6,
        patch_microbatch_size: int | None = None,
        solver: lx.AbstractLinearSolver | None = None,
        grounded: bool = False,
        initial_screening: float = 1e-2,
        min_screening: float = 1e-6,
        max_screening: float = 100.0,
        key: jax.Array,
    ):
        species = _species_names(species)
        in_channels = _positive_integer("in_channels", in_channels)
        patch_size = _positive_integer("patch_size", patch_size)
        if patch_size < 4:
            raise ValueError("ResNet9Conductance requires integer patch_size >= 4")
        widths = tuple(_positive_integer("channels", width) for width in channels)
        if len(widths) != 3 or any(width % 8 for width in widths):
            raise ValueError("ResNet9Conductance channels must be three positive multiples of 8")
        if (
            isinstance(min_conductance, bool)
            or not isinstance(min_conductance, Real)
            or not math.isfinite(min_conductance)
            or min_conductance <= 0
        ):
            raise ValueError("min_conductance must be a finite positive real number")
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
        patch_microbatch_size = _positive_integer(
            "patch_microbatch_size", patch_microbatch_size, optional=True
        )
        solver = _resistance_solver(solver)
        first, second, third = widths
        count = _species_rows(species)
        (
            self.conv1,
            self.norm1,
            self.residual1,
            self.conv2,
            self.norm2,
            self.residual2,
            self.conv3,
            self.norm3,
            self.output,
        ) = _initial_layers(in_channels, (first, second, third), count, key)
        self.species = species
        self.channels = (first, second, third)
        self.patch_size = patch_size
        self.min_conductance = float(min_conductance)
        self.patch_microbatch_size = patch_microbatch_size
        self.solver = solver
        self.grounded = grounded
        self.min_screening = float(min_screening)
        self.max_screening = float(max_screening)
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
        raw = jnp.asarray(self.log_screening[species_index], dtype=jnp.float64)
        ceiling = jnp.log(self.max_screening - self.min_screening)
        capped = ceiling - 0.1 * jax.nn.softplus((ceiling - raw) / 0.1)
        return jnp.clip(
            jnp.exp(capped) + self.min_screening,
            self.min_screening,
            self.max_screening,
        )

    def _encode_patch(self, patch: jax.Array) -> jax.Array:
        """Encodes one channel-first raster patch."""
        patch = jnp.asarray(patch, dtype=self.conv1.weight.dtype)
        values = jax.nn.relu(self.norm1(self.conv1(patch)))
        values = eqx.nn.MaxPool2d(2, stride=2)(values)
        values = self.residual1(values)
        values = jax.nn.relu(self.norm2(self.conv2(values)))
        values = eqx.nn.MaxPool2d(2, stride=2)(values)
        values = self.residual2(values)
        values = jax.nn.relu(self.norm3(self.conv3(values)))
        values = jnp.mean(values, axis=(1, 2))
        return values

    def backbone(self, features: jax.Array) -> jax.Array:
        """Encodes each raster patch with the convolutional backbone.

        Args:
            features: Landscape features with shape ``(rows, columns, in_channels)``.

        Returns:
            Patch encodings with shape ``(rows // patch_size, columns // patch_size,
            channels[2])``.
        """
        if features.ndim != 3 or features.shape[-1] != self.conv1.weight.shape[1]:
            raise ValueError(
                f"Expected row, column, feature data with {self.conv1.weight.shape[1]} features"
            )
        return _encode_patches(self, features, self._encode_patch)

    def conductance(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Computes one species' positive conductance surface from the backbone output.

        Args:
            latent: Patch encodings returned by ``backbone``.
            species_index: Parameter row of the species, an integer or a scalar
                integer array.

        Returns:
            Conductances above ``min_conductance``, one per vertex.
        """
        assert self.output.bias is not None
        logits = latent @ self.output.weight[species_index] + self.output.bias[species_index]
        return jax.nn.softplus(logits) + self.min_conductance
