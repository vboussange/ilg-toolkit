"""Losses: statistical criteria of region–species groups and their numerical settings."""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, final, TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ._checks import _is_finite_real, _positive_integer, _require_float64
from ._training_utils import _prepare_training_inputs, _RegionSpeciesKey
from .data import PairwiseObservations, RegionBatch, TargetSpec


if TYPE_CHECKING:
    from .calibration import AbstractCalibrationHead
    from .models import AbstractDistanceModel


@final
class _LossContext(eqx.Module):
    """Model-scale targets of one region–species group and their sampling-unit pairs."""

    targets: jax.Array
    pairs: tuple[jax.Array, jax.Array]
    population_count: int = eqx.field(static=True)


class AbstractLoss(ABC):
    """Abstract loss: a statistical criterion for one region–species group.

    A loss defines its reduction, its statistical parameter state and the
    calibration head it produces. Training averages the losses of region–species
    groups over regions within each species, then over species. The target
    transform applies to the observations before the loss.
    """

    @abstractmethod
    def _prepare(self, region, observations, *, training: bool) -> _LossContext: ...

    @abstractmethod
    def _initialize(self, groups: Mapping[_RegionSpeciesKey, _LossContext]) -> Any: ...

    @abstractmethod
    def _group_state(self, state, identity: _RegionSpeciesKey) -> Any: ...

    @abstractmethod
    def _value(self, distances, context: _LossContext, state, fixed=None) -> jax.Array: ...

    @abstractmethod
    def _finalize(self, distances, context, state, *, region, observations, step) -> Any: ...

    @abstractmethod
    def _fixed_parameters(self, fitted) -> Any: ...

    @abstractmethod
    def _calibration_head(
        self,
        target: TargetSpec,
        fitted: Mapping[_RegionSpeciesKey, Any],
        species: tuple[str, ...] | None,
    ) -> "AbstractCalibrationHead": ...

    @abstractmethod
    def _iteration_budget(self, max_iterations: int | None) -> int | None: ...

    @abstractmethod
    def _fit_group(
        self,
        distances: Callable[[], jax.Array],
        observations: PairwiseObservations,
        *,
        max_iterations: int | None,
    ) -> Any: ...

    def sum_over_pairs(
        self,
        region: RegionBatch,
        observations: PairwiseObservations,
        distance_model: "AbstractDistanceModel",
        loss_state: Any,
    ) -> jax.Array:
        """Returns the loss of one region–species group summed over its observed pairs.

        The summed loss is the loss times the number of observed pairs: the
        maximum-likelihood population effects (MLPE) negative log likelihood for
        ``MLPELoss``, and the sum of squared differences for ``Log1pLoss``. At the
        distance model and statistical parameter state that ``train`` returns for one
        region–species group, the summed loss plus the penalty is the number of pairs
        times the training objective.

        The value is differentiable with respect to the distance model and compiles with
        ``eqx.filter_jit``. ``MLPELoss`` holds its generalized least squares
        coefficients fixed under differentiation: first derivatives are those of the
        profiled likelihood, ``jax.hessian`` and similar second-order automatic
        differentiation are conditional on the coefficients, and central finite
        differences of the gradient give the second derivatives of the profiled
        likelihood.

        Args:
            region: Region batch holding the observed sampling units.
            observations: Pairwise genetic observations of the region–species group.
            distance_model: Distance model, evaluated in inference mode.
            loss_state: Statistical parameter state, as in ``TrainingState.loss_state``.

        Returns:
            The scalar summed loss, not-a-number when ``MLPELoss`` rejects the distances,
            as it does constant distances.

        Raises:
            ValueError: If the inputs do not form one region–species group of the
                distance model, the statistical parameter state does not hold that
                group, or the loss rejects the observations.
            RuntimeError: If float64 is disabled.

        Examples:
            The summed loss plus the penalty of one region–species group, and its gradient
            at the distance model that ``train`` returns:

            >>> def summed_loss_plus_penalty(distance_model):
            ...     summed = loss.sum_over_pairs(
            ...         region, observations, distance_model, state.loss_state
            ...     )
            ...     return summed + penalty(distance_model)
            >>> model = state.latest_model.distance_model
            >>> gradient = eqx.filter_grad(summed_loss_plus_penalty)(model)
        """
        from .models.base import _model_species, _species_distances, _SpeciesQuery

        _require_float64()
        # The inputs are concrete; an enclosing compilation keeps them as constants.
        with jax.ensure_compile_time_eval():
            (group,) = _prepare_training_inputs(
                region, observations, distance_model.species
            ).training
            context = self._prepare(group.region, group.observations, training=True)
        labels = group.region.sampling_unit_ids
        pairs = tuple(
            (labels[left], labels[right])
            for left, right in zip(*map(np.asarray, context.pairs), strict=True)
        )
        name = _model_species(distance_model)[group.species_index]
        query = _SpeciesQuery(name, group.species_index, pairs)
        _, _, distances = _species_distances(distance_model, region, (query,))[name]
        state = self._group_state(loss_state, group.key)
        return _criterion(self, distances, context, state, None) * len(pairs)


@eqx.filter_jit
def _criterion(loss, distances, context, state, fixed):
    """Returns the loss of one region–species group."""
    return loss._value(distances, context, state, fixed)


def _context(region: RegionBatch, observations: PairwiseObservations) -> _LossContext:
    """Returns the model-scale targets and index pairs of observations in a region batch."""
    pairs, values = observations.aligned_pairs(region)
    return _LossContext(observations.target.forward(values), pairs, len(region.sampling_unit_ids))


@final
class _Log1pSatGroupState(eqx.Module):
    """Per-group saturation link parameters for Log1pLoss."""

    raw_d_max: jax.Array
    raw_beta: jax.Array
    alpha: jax.Array


@final
class _Log1pSatState(eqx.Module):
    """Saturation head parameter state for Log1pLoss, keyed by region–species group."""

    groups: dict[_RegionSpeciesKey, _Log1pSatGroupState]


@final
class _Log1pSatFixed(eqx.Module):
    """Frozen saturation parameters used during Log1p validation."""

    d_max: jax.Array
    beta: jax.Array
    alpha: jax.Array
    scale: jax.Array


def _validate_sat_options(sat_head: bool, sat_head_type: str, sat_beta_prior_sd: float | None):
    from .mlpe.likelihood import SAT_HEAD_TYPES

    if not isinstance(sat_head, bool):
        raise ValueError("sat_head must be a bool")
    if sat_head_type not in SAT_HEAD_TYPES:
        raise ValueError(f"sat_head_type must be one of {SAT_HEAD_TYPES!r}, got {sat_head_type!r}")
    if sat_beta_prior_sd is not None:
        if not _is_finite_real(sat_beta_prior_sd) or sat_beta_prior_sd <= 0:
            raise ValueError("sat_beta_prior_sd must be a positive finite real number or None")
        return float(sat_beta_prior_sd)
    return None


@final
@dataclass(frozen=True)
class Log1pLoss(AbstractLoss):
    r"""Log1p loss: mean squared difference of log1p ecological distances and targets.

    For a region–species group with observed pairs $\mathcal O$, ecological
    distances $s_{ij}$, and model-scale targets $t_{ij}=T(y_{ij})$ under the
    target transform $T$,

    $$L=\frac{1}{|\mathcal O|}\sum_{(i,j)\in\mathcal O}
    \left[\log(1+s_{ij})-\log(1+t_{ij})\right]^2.$$

    Training averages $L$ over regions within each species, then over species. The
    log1p comparison applies after the target transform, and the target describes
    nonnegative dissimilarities. The loss accepts individual-based region batches.

    When ``sat_head=True``, each group passes normalized ecological distances
    $u_{ij}=R_{ij}/\bar R$ through the learnable monotone saturation head
    (``exp`` or ``rational``) with optional Ridge prior ``sat_beta_prior_sd`` on $\beta$.

    Examples:
        >>> config = TrainingConfig(loss=Log1pLoss(), steps=100)
        >>> state = train(region, observations, distance_model=distance_model, config=config)
        >>> head = fit_calibration_head(region, observations,
        ...                             state.selected_model.distance_model, loss=Log1pLoss())
    """

    sat_head: bool = False
    sat_head_type: str = "exp"
    sat_beta_prior_sd: float | None = 1.0

    def __post_init__(self):
        prior_sd = _validate_sat_options(
            self.sat_head, self.sat_head_type, self.sat_beta_prior_sd
        )
        object.__setattr__(self, "sat_beta_prior_sd", prior_sd)

    def _prepare(self, region, observations, *, training):
        if observations.target.kind != "dissimilarity" or np.any(
            np.asarray(observations.observed_values) < 0
        ):
            raise ValueError("Log1pLoss requires nonnegative dissimilarities")
        return _context(region, observations)

    def _initialize(self, groups):
        if not self.sat_head:
            return None
        values = {}
        for identity, context in groups.items():
            d_max_init = jnp.maximum(jnp.max(context.targets), 0.1)
            positive = jnp.maximum(d_max_init - 1e-8, 1e-6)
            raw_d_max = positive + jnp.log(-jnp.expm1(-positive))
            values[identity] = _Log1pSatGroupState(
                raw_d_max=jnp.asarray(raw_d_max, dtype=jnp.float64),
                raw_beta=jnp.asarray(math.sqrt(0.2), dtype=jnp.float64),
                alpha=jnp.asarray(0.0, dtype=jnp.float64),
            )
        return _Log1pSatState(values)

    def _group_state(self, state, identity):
        if not self.sat_head:
            return None
        if identity not in state.groups:
            raise ValueError(
                f"The statistical parameter state has no region–species group {identity!r}"
            )
        return state.groups[identity]

    def _decode_sat_group(self, state: _Log1pSatGroupState):
        from .mlpe.likelihood import _decode_saturation_rate

        d_max = jax.nn.softplus(jnp.asarray(state.raw_d_max, dtype=jnp.float64)) + 1e-8
        beta = _decode_saturation_rate(state.raw_beta)
        alpha = jnp.asarray(state.alpha, dtype=jnp.float64)
        return d_max, beta, alpha

    def _value(self, distances, context, state, fixed=None):
        from .mlpe.likelihood import _apply_full_saturation_link

        penalty = jnp.asarray(0.0, dtype=jnp.float64)
        if self.sat_head:
            r = jnp.asarray(distances, dtype=jnp.float64)
            if fixed is not None:
                d_max, beta, alpha, r_scale = fixed.d_max, fixed.beta, fixed.alpha, fixed.scale
            else:
                d_max, beta, alpha = self._decode_sat_group(state)
                r_scale = jnp.maximum(jnp.mean(r), 1e-12)
                if self.sat_beta_prior_sd is not None:
                    penalty = 0.5 * (beta / self.sat_beta_prior_sd) ** 2 / r.size
            distances = jnp.maximum(
                _apply_full_saturation_link(
                    r, d_max, beta, alpha, scale=r_scale, kind=self.sat_head_type
                ),
                0.0,
            )
        return jnp.mean(jnp.square(jnp.log1p(distances) - jnp.log1p(context.targets))) + penalty

    def _finalize(self, distances, context, state, *, region, observations, step):
        if not self.sat_head:
            return None
        d_max, beta, alpha = self._decode_sat_group(state)
        r = jnp.asarray(distances, dtype=jnp.float64)
        r_scale = float(jnp.maximum(jnp.mean(r), 1e-12))
        return (float(d_max), float(beta), float(alpha), r_scale)

    def _fixed_parameters(self, fitted):
        if not self.sat_head:
            return None
        d_max, beta, alpha, r_scale = fitted
        return _Log1pSatFixed(
            jnp.asarray(d_max, dtype=jnp.float64),
            jnp.asarray(beta, dtype=jnp.float64),
            jnp.asarray(alpha, dtype=jnp.float64),
            jnp.asarray(r_scale, dtype=jnp.float64),
        )

    def _calibration_head(self, target, fitted, species):
        from .calibration import DirectCalibrationHead

        if not self.sat_head:
            return DirectCalibrationHead(target)
        return DirectCalibrationHead(
            target,
            saturation_params={
                (region, None if species is None else species[index]): params
                for (region, index), params in fitted.items()
            },
            saturation_kind=self.sat_head_type,
        )

    def _iteration_budget(self, max_iterations):
        if not self.sat_head:
            if max_iterations is not None:
                raise ValueError("A direct calibration head has no iteration budget")
            return None
        return _positive_integer("max_iterations", 2000 if max_iterations is None else max_iterations)

    def _fit_group(self, distances, observations, *, max_iterations):
        if not self.sat_head:
            return None
        from scipy.optimize import minimize

        r = np.asarray(distances(), dtype=np.float64)
        t = np.asarray(
            observations.target.forward(jnp.asarray(observations.observed_values, dtype=jnp.float64))
        )
        log_t = np.log1p(t)
        r_scale = max(float(np.mean(r)), 1e-12)
        u = r / r_scale
        d_init = max(float(np.max(t)) - float(np.min(t)), 0.1)
        a_init = max(float(np.min(t)), 0.0)
        prior_sd = self.sat_beta_prior_sd
        is_rational = self.sat_head_type == "rational"

        def obj(params):
            log_d_max, beta, alpha = params
            d_max = math.exp(log_d_max)
            if is_rational:
                bu = beta * u
                denom = 1.0 + bu
                frac = bu / denom
                dfrac_dbeta = u / (denom * denom)
            else:
                e = np.exp(-beta * u)
                frac = -np.expm1(-beta * u)
                dfrac_dbeta = u * e
            raw_pred = d_max * frac + alpha
            pred = np.maximum(raw_pred, 0.0)
            active = raw_pred > 0.0
            res = np.log1p(pred) - log_t
            loss_val = float(np.mean(res * res))
            scale = np.where(active, 2.0 * res / (1.0 + pred) / len(r), 0.0)
            g_d_max = float(np.sum(scale * frac)) * d_max
            g_beta = float(np.sum(scale * d_max * dfrac_dbeta))
            g_alpha = float(np.sum(scale))
            if prior_sd is not None:
                loss_val += 0.5 * (beta / prior_sd) ** 2 / len(r)
                g_beta += (beta / (prior_sd * prior_sd)) / len(r)
            return loss_val, np.array([g_d_max, g_beta, g_alpha], dtype=np.float64)

        best = None
        for b_init in (0.05, 0.5, 2.0):
            res = minimize(
                obj,
                np.array([math.log(d_init), b_init, a_init]),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-20.0, 20.0), (0.0, 50.0), (-10.0, 10.0)],
                options={"maxiter": max_iterations or 2000},
            )
            if best is None or res.fun < best.fun:
                best = res
        assert best is not None
        return (float(math.exp(best.x[0])), float(best.x[1]), float(best.x[2]), r_scale)


@final
class _MLPEGroupState(eqx.Module):
    """Unconstrained population and residual variances (and optional saturation rate)."""

    raw_variances: jax.Array
    raw_saturation_rate: jax.Array | None = None


@final
class _MLPEState(eqx.Module):
    """MLPE statistical parameter state, keyed by region–species group."""

    groups: dict[_RegionSpeciesKey, _MLPEGroupState]


@final
class _MLPEFixedParameters(eqx.Module):
    """Coefficients and distance moments from training, held fixed in validation."""

    coefficients: jax.Array
    distance_center: jax.Array
    distance_scale: jax.Array
    saturation_rate: jax.Array | None = None
    saturation_scale: jax.Array | None = None


@final
@dataclass(frozen=True)
class MLPELoss(AbstractLoss):
    r"""MLPE loss: marginal maximum-likelihood population effects (MLPE) negative log likelihood.

    MLPE accounts for dependence between pairwise genetic observations sharing a
    population. With sample-standardized ecological distances
    $x_{ij}=(s_{ij}-c)/a$, model-scale targets follow

    $$t_{ij}=\alpha+\beta x_{ij}+b_i+b_j+\epsilon_{ij},\qquad
    b_i\sim N(0,u),\quad\epsilon_{ij}\sim N(0,e+j).$$

    The intercept $\alpha$ and slope $\beta$ are signed; $u$ and $e$ are positive
    population and residual variances, and $j$ is the fixed ``jitter``. A pair has
    variance $2u+e+j$, and distinct pairs sharing a population have covariance $u$.
    With incidence matrix $Z$ and design $X=[\mathbf 1, x]$, the covariance is
    $V=(e+j)I+uZZ^\top$. Generalized least squares profiles the coefficients, and
    the loss is the marginal negative log likelihood per observed pair,

    $$\ell=\frac{1}{2m}\left\{m\log(2\pi)+\log\det V+
    (t-X\hat\theta)^\top V^{-1}(t-X\hat\theta)\right\},$$

    without restricted-likelihood correction. Coefficients, variance components,
    distance moments and population-effect posteriors are estimated for each
    region–species group (group-specific calibration), and distance-model
    parameters are shared across groups. Standardization makes the loss invariant
    to the scale of ecological distances, so MLPE identifies no absolute
    connectivity scale. MLPE requires population sampling units and dissimilarity
    targets. Each region–species group yields an
    [`MLPECalibration`][ilg_toolkit.mlpe.MLPECalibration].

    Args:
        variance_floor: Positive lower bound of both variance components.
        min_distance_scale: Positive minimum sample standard deviation of the
            ecological distances of a region–species group.
        jitter: Fixed residual variance added to $e$, in [0, 1e-6].

    Raises:
        ValueError: If a setting is nonfinite or out of range.

    Examples:
        >>> loss = MLPELoss(jitter=0.0)
        >>> state = train(region, observations, distance_model=distance_model,
        ...               config=TrainingConfig(loss=loss, steps=500))
        >>> head = fit_calibration_head(region, observations,
        ...                             state.selected_model.distance_model,
        ...                             loss=loss, max_iterations=2000)

        Validation during training uses the coefficients, distance moments and
        variances from training. ``train`` updates distance-model and variance
        parameters with the configured optimizer, and zero training steps only
        initializes the variances. ``fit_calibration_head`` keeps the distance model
        fixed and estimates both variance components with deterministic multistart
        optimization.
    """

    variance_floor: float = 1e-10
    min_distance_scale: float = 1e-12
    jitter: float = 0.0
    sat_head: bool = False
    sat_head_type: str = "exp"
    sat_beta_prior_sd: float | None = 1.0

    def __post_init__(self):
        prior_sd = _validate_sat_options(
            self.sat_head, self.sat_head_type, self.sat_beta_prior_sd
        )
        object.__setattr__(self, "sat_beta_prior_sd", prior_sd)
        for name in ("variance_floor", "min_distance_scale", "jitter"):
            value = getattr(self, name)
            if not _is_finite_real(value):
                raise ValueError(f"{name} must be finite and numeric")
            value = float(value)
            if name == "jitter":
                if not 0 <= value <= 1e-6:
                    raise ValueError("jitter must be in [0, 1e-6]")
            elif value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, float(value))

    def _prepare(self, region, observations, *, training):
        if observations.target.kind != "dissimilarity":
            raise ValueError("MLPE losses require dissimilarity targets")
        if region.individual_based:
            raise ValueError("MLPE losses reject individual-based region batches")
        context = _context(region, observations)
        if training:
            if len(context.targets) < 3:
                raise ValueError("MLPE training requires at least three observed pairs")
            degree = np.bincount(np.concatenate(context.pairs), minlength=context.population_count)
            if degree.max() <= 1:
                raise ValueError("MLPE variances are unidentifiable: pairs share no sampling units")
        return eqx.tree_at(lambda c: c.targets, context, context.targets.astype(jnp.float64))

    def _initialize(self, groups):
        values = {}
        for identity, context in groups.items():
            variance = jnp.maximum(jnp.var(context.targets, ddof=1), self.variance_floor * 100)
            variances = jnp.maximum(variance * jnp.asarray([0.25, 0.5]), self.variance_floor * 10)
            positive = variances - self.variance_floor
            values[identity] = _MLPEGroupState(
                positive + jnp.log(-jnp.expm1(-positive)),
                raw_saturation_rate=(
                    jnp.asarray(math.sqrt(0.2), dtype=jnp.float64) if self.sat_head else None
                ),
            )
        return _MLPEState(values)

    def _group_state(self, state, identity):
        if identity not in state.groups:
            raise ValueError(
                f"The statistical parameter state has no region–species group {identity!r}"
            )
        return state.groups[identity]

    def _options(self, context, state):
        return dict(
            n_populations=context.population_count,
            raw_variances=state.raw_variances,
            variance_floor=self.variance_floor,
            jitter=self.jitter,
            min_distance_scale=self.min_distance_scale,
        )

    def _value(self, distances, context, state, fixed=None):
        from .mlpe.likelihood import (
            _apply_saturation_link,
            _decode_saturation_rate,
            _mlpe_ml_negative_log_likelihood,
            _profiled_mlpe_ml_fit,
        )

        distances = distances.astype(jnp.float64)
        sat_beta = None
        if self.sat_head:
            if fixed is not None:
                distances = _apply_saturation_link(
                    distances,
                    fixed.saturation_rate,
                    scale=fixed.saturation_scale,
                    kind=self.sat_head_type,
                )
            else:
                sat_beta = _decode_saturation_rate(state.raw_saturation_rate)
                r_scale = jnp.maximum(jnp.mean(distances), 1e-12)
                distances = _apply_saturation_link(
                    distances, sat_beta, scale=r_scale, kind=self.sat_head_type
                )
        options = self._options(context, state)
        if fixed is None:
            value = _profiled_mlpe_ml_fit(distances, context.targets, *context.pairs, **options)[0]
            if sat_beta is not None and self.sat_beta_prior_sd is not None:
                value = value + 0.5 * (sat_beta / self.sat_beta_prior_sd) ** 2
        else:
            value = _mlpe_ml_negative_log_likelihood(
                distances,
                context.targets,
                *context.pairs,
                fixed_effects=fixed.coefficients,
                distance_center=fixed.distance_center,
                distance_scale=fixed.distance_scale,
                **options,
            )
        return value / len(distances)

    def _finalize(self, distances, context, state, *, region, observations, step):
        from .mlpe.fit import _calibration_from_fit
        from .mlpe.likelihood import (
            _apply_saturation_link,
            _decode_saturation_rate,
            _finalize_mlpe_fit,
        )

        distances = distances.astype(jnp.float64)
        saturation_rate = None
        saturation_scale = None
        if self.sat_head:
            beta = _decode_saturation_rate(state.raw_saturation_rate)
            r_scale = float(jnp.maximum(jnp.mean(distances), 1e-12))
            distances = _apply_saturation_link(
                distances, beta, scale=r_scale, kind=self.sat_head_type
            )
            saturation_rate = float(beta)
            saturation_scale = r_scale
        result = _finalize_mlpe_fit(
            distances,
            context.targets,
            *context.pairs,
            **self._options(context, state),
        )
        return _calibration_from_fit(
            result,
            population_ids=region.sampling_unit_ids,
            calibration_pairs=observations.observed_pairs,
            loss=self,
            optimizer_iterations=step,
            optimizer_message="Variances trained jointly with the distance model",
            converged=False,
            saturation_rate=saturation_rate,
            saturation_scale=saturation_scale,
            saturation_kind=self.sat_head_type,
        )

    def _fixed_parameters(self, fitted):
        # JAX arrays are traced by compiled validation; the calibration's Python floats
        # would be static.
        return _MLPEFixedParameters(
            jnp.asarray((fitted.intercept, fitted.slope)),
            jnp.asarray(fitted.distance_center),
            jnp.asarray(fitted.distance_scale),
            None
            if fitted.saturation_rate is None
            else jnp.asarray(fitted.saturation_rate, dtype=jnp.float64),
            None
            if fitted.saturation_scale is None
            else jnp.asarray(fitted.saturation_scale, dtype=jnp.float64),
        )

    def _calibration_head(self, target, fitted, species):
        from .calibration import MLPECalibrationHead

        return MLPECalibrationHead(
            target,
            {
                (region, None if species is None else species[index]): calibration
                for (region, index), calibration in fitted.items()
            },
        )

    def _iteration_budget(self, max_iterations):
        from .mlpe.fit import MLPEError

        return _positive_integer(
            "max_iterations", 2000 if max_iterations is None else max_iterations, error=MLPEError
        )

    def _fit_group(self, distances, observations, *, max_iterations):
        from .mlpe.fit import _fit_mlpe

        assert max_iterations is not None
        return _fit_mlpe(distances(), observations, loss=self, max_iterations=max_iterations)
