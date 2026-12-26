"""Resolution-invariant sub-patch Micro-CNN conductance encoder with regularized Holder pooling."""

from __future__ import annotations

from collections.abc import Sequence
import math
from numbers import Real
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np

from .._checks import _positive_integer
from ..resistance import _resistance_solver
from .base import _species_names, _species_rows, ConductanceModel


_CAP_SCALE = 0.1
_ALPHA_TAYLOR_THRESHOLD = 1e-3
_NORM_EPS = 1e-8


def _nonnegative_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _initial_depthwise_kernels(hidden_channels: int, key: jax.Array) -> jax.Array:
    """Builds unit-norm zero-mean 3x3 spatial contrast filters (Sobel, Laplacian, diagonals)."""
    templates = jnp.asarray(
        [
            # Sobel horizontal gradient (East-West slope / edge)
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            # Sobel vertical gradient (North-South slope / edge)
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            # 2D isotropic discrete Laplacian (ridges / gorges / narrow channels)
            [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]],
            # Diagonal saddle / corner filter
            [[-1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, -1.0]],
        ],
        dtype=jnp.float64,
    )
    norms = jnp.linalg.norm(templates.reshape(4, -1), axis=1, keepdims=True)[:, None]
    templates = templates / norms

    repeats = (hidden_channels + 3) // 4
    tiled = jnp.tile(templates, (repeats, 1, 1))[:hidden_channels]
    noise = jax.random.normal(key, (hidden_channels, 3, 3), dtype=jnp.float64)
    noise = noise - jnp.mean(noise, axis=(1, 2), keepdims=True)
    noise = noise / jnp.maximum(
        jnp.linalg.norm(noise.reshape(hidden_channels, -1), axis=1)[:, None, None], 1e-12
    )
    mixed = 0.85 * tiled + 0.15 * noise
    mixed = mixed - jnp.mean(mixed, axis=(1, 2), keepdims=True)
    mixed = mixed / jnp.maximum(
        jnp.linalg.norm(mixed.reshape(hidden_channels, -1), axis=1)[:, None, None], 1e-12
    )
    return mixed[:, None, :, :]  # unit-norm (C, 1, 3, 3)


@final
class MicroCNNConductance(ConductanceModel):
    r"""A resolution-invariant pixel-level Micro-CNN + regularized Holder-mean patch encoder.

    When ``hidden_channels == 0``, evaluates the pure Stage-1 pixel-linear predictor
    :math:`\eta_{r,c,s} = \mathbf{x}_{r,c}^\top \mathbf{w}_{\text{lin},s} + b_{0,s}` at
    full 30 m resolution and coarsens ``patch_size x patch_size`` blocks via Stage-2
    regularized Holder power-mean pooling (:math:`\alpha_s`), cleanly isolating sub-patch
    physical homogenization without any non-convex CNN parameters.

    When ``hidden_channels > 0``, adds Branch B (direction-normalized ``1x1`` bottleneck
    + zero-mean ``3x3`` depthwise spatial filters + zero-linear-slope smooth activation
    :math:`\phi(u) = \mathrm{SiLU}(u) - \tfrac{1}{2}u` + ``1x1`` amplitude ``v_out``),
    with static initial anchors ``anchor_bot`` and ``anchor_dw`` for isotropic angular
    regularization across folds.
    """

    coefficients: jax.Array
    intercepts: jax.Array
    bottleneck_weight: jax.Array
    bottleneck_bias: jax.Array
    depthwise_weight: jax.Array
    depthwise_bias: jax.Array
    output_weight: jax.Array
    raw_alpha: jax.Array
    log_screening: jax.Array | None
    species: tuple[str, ...] | None = eqx.field(static=True)
    in_channels: int = eqx.field(static=True)
    hidden_channels: int = eqx.field(static=True)
    patch_size: int = eqx.field(static=True)
    patch_microbatch_size: int | None = eqx.field(static=True)
    alpha_max: float = eqx.field(static=True)
    spatial_gain: float = eqx.field(static=True)
    use_spatial_conv: bool = eqx.field(static=True)
    min_conductance: float = eqx.field(static=True)
    max_conductance: float = eqx.field(static=True)
    anchor_bot_flat: tuple[float, ...] = eqx.field(static=True)
    anchor_dw_flat: tuple[float, ...] = eqx.field(static=True)
    solver: lx.AbstractLinearSolver = eqx.field(static=True)
    grounded: bool = eqx.field(static=True)
    min_screening: float = eqx.field(static=True)
    max_screening: float = eqx.field(static=True)

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_channels: int = 4,
        species: Sequence[str] | None = None,
        patch_size: int = 32,
        patch_microbatch_size: int | None = None,
        alpha_max: float = 1.5,
        spatial_gain: float = 2.5,
        use_spatial_conv: bool = True,
        min_conductance: float = 0.01,
        max_conductance: float = 1000.0,
        solver: lx.AbstractLinearSolver | None = None,
        grounded: bool = False,
        initial_screening: float = 1e-2,
        min_screening: float = 1e-6,
        max_screening: float = 100.0,
        key: jax.Array,
    ):
        in_channels = _positive_integer("in_channels", in_channels)
        hidden_channels = _nonnegative_integer("hidden_channels", hidden_channels)
        species = _species_names(species)
        patch_size = _positive_integer("patch_size", patch_size)
        if (
            isinstance(alpha_max, bool)
            or not isinstance(alpha_max, Real)
            or not math.isfinite(alpha_max)
            or alpha_max <= 0
        ):
            raise ValueError("alpha_max must be a finite positive real number")
        if (
            isinstance(spatial_gain, bool)
            or not isinstance(spatial_gain, Real)
            or not math.isfinite(spatial_gain)
            or spatial_gain <= 0
        ):
            raise ValueError("spatial_gain must be a finite positive real number")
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
        if not isinstance(use_spatial_conv, bool):
            raise TypeError("use_spatial_conv must be a bool")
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

        self.species = species
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.patch_size = patch_size
        self.patch_microbatch_size = patch_microbatch_size
        self.alpha_max = float(alpha_max)
        self.spatial_gain = float(spatial_gain)
        self.use_spatial_conv = use_spatial_conv
        self.min_conductance = float(min_conductance)
        self.max_conductance = float(max_conductance)
        self.solver = solver
        self.grounded = grounded
        self.min_screening = float(min_screening)
        self.max_screening = float(max_screening)

        count = _species_rows(species)
        self.coefficients = jnp.zeros((count, in_channels), dtype=jnp.float64)
        self.intercepts = jnp.zeros(count, dtype=jnp.float64)

        if hidden_channels == 0:
            self.bottleneck_weight = jnp.zeros((0, in_channels), dtype=jnp.float64)
            self.bottleneck_bias = jnp.zeros((0,), dtype=jnp.float64)
            self.depthwise_weight = jnp.zeros((0, 1, 3, 3), dtype=jnp.float64)
            self.depthwise_bias = jnp.zeros((0,), dtype=jnp.float64)
            self.output_weight = jnp.zeros((count, 0), dtype=jnp.float64)
            self.anchor_bot_flat = ()
            self.anchor_dw_flat = ()
        else:
            k_bot, k_dw = jax.random.split(key, 2)
            raw_bot = jax.random.normal(k_bot, (hidden_channels, in_channels), dtype=jnp.float64)
            bot_w = raw_bot / jnp.maximum(
                jnp.linalg.norm(raw_bot, axis=1, keepdims=True), 1e-12
            )
            self.bottleneck_weight = bot_w
            self.bottleneck_bias = jnp.zeros(hidden_channels, dtype=jnp.float64)
            self.output_weight = jnp.zeros((count, hidden_channels), dtype=jnp.float64)
            self.anchor_bot_flat = tuple(float(x) for x in np.asarray(bot_w, dtype=np.float64).ravel())
            if use_spatial_conv:
                dw_w = _initial_depthwise_kernels(hidden_channels, k_dw)
                self.depthwise_weight = dw_w
                self.depthwise_bias = jnp.zeros(hidden_channels, dtype=jnp.float64)
                self.anchor_dw_flat = tuple(float(x) for x in np.asarray(dw_w, dtype=np.float64).ravel())
            else:
                self.depthwise_weight = jnp.zeros((0, 1, 3, 3), dtype=jnp.float64)
                self.depthwise_bias = jnp.zeros((0,), dtype=jnp.float64)
                self.anchor_dw_flat = ()

        self.raw_alpha = jnp.zeros(count, dtype=jnp.float64)
        self.log_screening = (
            jnp.full(
                count,
                math.log(float(initial_screening) - float(min_screening)),
                dtype=jnp.float64,
            )
            if grounded
            else None
        )

    def direction_anchor_residuals(self) -> jax.Array:
        """Returns elementwise deviations of ``(bottleneck_weight, depthwise_weight)`` from initial anchors."""
        if self.hidden_channels == 0:
            return jnp.zeros((1,), dtype=jnp.float64)
        bot_anchor = jnp.asarray(self.anchor_bot_flat, dtype=jnp.float64).reshape(
            self.hidden_channels, self.in_channels
        )
        if not self.use_spatial_conv:
            return (self.bottleneck_weight - bot_anchor).ravel()
        dw_anchor = jnp.asarray(self.anchor_dw_flat, dtype=jnp.float64).reshape(
            self.hidden_channels, 1, 3, 3
        )
        return jnp.concatenate(
            [
                (self.bottleneck_weight - bot_anchor).ravel(),
                (self.depthwise_weight - dw_anchor).ravel(),
            ],
            axis=0,
        )

    def with_patch_size(self, patch_size: int) -> MicroCNNConductance:
        """Returns a copy evaluating the exact same fine-scale field at a new ``patch_size``."""
        patch_size = _positive_integer("patch_size", patch_size)
        clone = object.__new__(MicroCNNConductance)
        for name in self.__dataclass_fields__:
            object.__setattr__(
                clone, name, patch_size if name == "patch_size" else getattr(self, name)
            )
        return clone

    def pooling_alpha(self, species_index: int | jax.Array | None = None) -> jax.Array:
        """Returns bounded Holder pooling exponent(s) ``alpha in (-alpha_max, +alpha_max)``."""
        bounded = self.alpha_max * jnp.tanh(self.raw_alpha / self.alpha_max)
        return bounded if species_index is None else bounded[species_index]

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

    def _normalized_bottleneck(self) -> jax.Array:
        norms = jnp.sqrt(jnp.sum(jnp.square(self.bottleneck_weight), axis=1, keepdims=True) + _NORM_EPS)
        return self.bottleneck_weight / norms

    def _normalized_depthwise(self) -> jax.Array:
        centered = self.depthwise_weight - jnp.mean(
            self.depthwise_weight, axis=(2, 3), keepdims=True
        )
        norms = jnp.sqrt(jnp.sum(jnp.square(centered), axis=(1, 2, 3), keepdims=True) + _NORM_EPS)
        return centered / norms

    def fine_log_conductance(self, features: jax.Array) -> jax.Array:
        """Computes the pixel-level (e.g. 30 m) log-conductance predictor ``(H, W, S)``."""
        if features.ndim != 3 or features.shape[-1] != self.in_channels:
            raise ValueError(f"Expected row, column, feature data with {self.in_channels} features")
        raster = jnp.asarray(features, dtype=jnp.float64)
        if self.hidden_channels == 0:
            return raster @ self.coefficients.T + self.intercepts

        count = _species_rows(self.species)
        gain = self.spatial_gain * math.sqrt(self.in_channels)
        w_bot_hat = self._normalized_bottleneck()
        joint_weight = jnp.concatenate([self.coefficients, gain * w_bot_hat], axis=0)
        joint_bias = jnp.concatenate([self.intercepts, self.bottleneck_bias], axis=0)
        projected = raster @ joint_weight.T + joint_bias

        eta_lin = projected[..., :count]
        z = projected[..., count:]

        if not self.use_spatial_conv:
            phi = jax.nn.silu(z) - 0.5 * z
            return eta_lin + (phi @ self.output_weight.T)

        z_nchw = jnp.transpose(z, (2, 0, 1))[None, ...]
        z_pad = jnp.pad(z_nchw, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
        u_nchw = jax.lax.conv_general_dilated(
            z_pad,
            self._normalized_depthwise(),
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
            feature_group_count=self.hidden_channels,
        )
        u = jnp.transpose(u_nchw[0], (1, 2, 0)) + self.depthwise_bias

        phi = jax.nn.silu(u) - 0.5 * u
        return eta_lin + (phi @ self.output_weight.T)

    def backbone(self, features: jax.Array) -> jax.Array:
        """Evaluates fine-scale log-conductance and coarsens ``P x P`` blocks via Holder pooling."""
        if features.ndim != 3 or features.shape[-1] != self.in_channels:
            raise ValueError(f"Expected row, column, feature data with {self.in_channels} features")
        height, width, _ = features.shape
        count = _species_rows(self.species)
        p = self.patch_size
        if height % p or width % p:
            raise ValueError(
                f"Raster shape {(height, width)} is not divisible by patch_size={p}"
            )
        if p == 1:
            return self.fine_log_conductance(features)

        rows, cols = height // p, width // p
        alpha = self.pooling_alpha()[None, :]  # (1, S)
        far_from_zero = jnp.abs(alpha) >= _ALPHA_TAYLOR_THRESHOLD
        alpha_safe = jnp.where(far_from_zero, alpha, 1.0)

        def _pool_blocks(blocks: jax.Array) -> jax.Array:
            # blocks: (cols, p*p, count) -> (cols, count)
            mean_eta = jnp.mean(blocks, axis=1)
            delta = blocks - mean_eta[:, None, :]

            scaled = alpha_safe[:, None, :] * delta
            m_max = jax.lax.stop_gradient(jnp.max(scaled, axis=1, keepdims=True))
            lme = m_max[:, 0, :] + jnp.log(jnp.mean(jnp.exp(scaled - m_max), axis=1))
            exact_branch = mean_eta + lme / alpha_safe

            m2 = jnp.mean(delta ** 2, axis=1)
            m3 = jnp.mean(delta ** 3, axis=1)
            m4 = jnp.mean(delta ** 4, axis=1)
            taylor_branch = (
                mean_eta
                + 0.5 * alpha * m2
                + (alpha ** 2 / 6.0) * m3
                + (alpha ** 3 / 24.0) * (m4 - 3.0 * (m2 ** 2))
            )
            return jnp.where(far_from_zero, exact_branch, taylor_branch)

        if self.hidden_channels > 0 and not self.use_spatial_conv:
            raster = jnp.asarray(features, dtype=jnp.float64)
            in_ch = raster.shape[-1]
            row_feats = raster.reshape(rows, p, width, in_ch)

            @jax.checkpoint
            def _eval_coarse_row(row_feat: jax.Array) -> jax.Array:
                eta_row = self.fine_log_conductance(row_feat)  # (p, width, count)
                blocks = (
                    eta_row.reshape(p, cols, p, count)
                    .transpose(1, 0, 2, 3)
                    .reshape(cols, p * p, count)
                )
                return _pool_blocks(blocks)

            def _scan_body(carry, row_feat):
                return carry, _eval_coarse_row(row_feat)

            _, pooled_rows = jax.lax.scan(_scan_body, None, row_feats)
            return pooled_rows

        eta_fine = self.fine_log_conductance(features)
        patches = (
            eta_fine.reshape(rows, p, cols, p, count)
            .transpose(0, 2, 1, 3, 4)
            .reshape(rows, cols, p * p, count)
        )
        return jax.vmap(_pool_blocks)(patches)

    def _ceiling(self) -> jax.Array:
        return jnp.log(self.max_conductance - self.min_conductance)

    def _capped(self, predictor: jax.Array) -> jax.Array:
        ceiling = self._ceiling()
        return ceiling - _CAP_SCALE * jax.nn.softplus((ceiling - predictor) / _CAP_SCALE)

    def conductance(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Maps the patch-coarsened log-conductance predictor to positive cell conductances."""
        predictor = latent[..., species_index]
        return jnp.clip(
            jnp.exp(self._capped(predictor)) + self.min_conductance,
            self.min_conductance,
            self.max_conductance,
        )

    def is_saturated(self, latent: jax.Array, species_index: int | jax.Array) -> jax.Array:
        """Returns where one species' conductance sits at the conductance floor or cap."""
        predictor = latent[..., species_index]
        below_floor = jnp.exp(predictor) < self.min_conductance
        return below_floor | (predictor >= self._ceiling())
