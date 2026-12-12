"""Cache the fixed-OU state likelihood between ordered sigma and state updates.

The compound sweep is deliberately ordered ``site amplitude -> state``. A
stock PyMC NUTS step first updates site amplitudes using their exact
conditional likelihood. If that transition changes the amplitudes, the
sampler rebuilds the state-likelihood quadratic for the returned values. The
following stock state NUTS step holds that quadratic fixed, so its leapfrog
evaluations do not refactor the observation covariance.

Fixed site amplitudes are the special case without an amplitude step: the
quadratic is built once, for the fixed values, and the sweep is the stock
state NUTS step alone.

At the end of each sweep the installed quadratic matches the recorded draw, so
the last step can record its normalized value as the sample statistic
:data:`CACHED_LOG_LIKELIHOOD_STAT`. The sampler moves that statistic into the
``log_likelihood`` group instead of refactoring the covariance per draw.
"""

from __future__ import annotations

# ruff: noqa: E402

from openghg_inversions._pymc_config import configure_pytensor

configure_pytensor()

from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
import pymc as pm
from pymc.step_methods import CompoundStep
import pytensor
import pytensor.tensor as pt
from pytensor.compile.mode import Mode
from pymc.blocking import PointType, StatsType
from pymc.model import ValueGradFunction, modelcontext
from pymc.step_methods.compound import BlockedStep, Competence, StepMethodState
from pymc.step_methods.hmc.quadpotential import QuadPotentialDiagAdapt
from pymc.step_methods.state import dataclass_state
from pymc.util import RandomGenerator, get_random_generator, get_value_vars_from_user_vars
from pytensor.gradient import DisconnectedType, grad_not_implemented
from pytensor.graph.basic import Apply, Variable
from pytensor.graph.op import Op, OutputStorageType
from pytensor.graph.replace import clone_replace
from pytensor.graph.traversal import graph_inputs
from pytensor.tensor.variable import TensorVariable

from openghg_inversions.models.cached_sigma import (
    FixedOuCachedSigmaTarget,
    MarginalQuadraticCache,
)


FloatArray = NDArray[np.float64]

CACHED_LOG_LIKELIHOOD_STAT = "cached_log_likelihood"
"""Sample statistic holding the installed quadratic at the end of each sweep."""

_RECORDED_STAT_INFO: tuple[type, list[int]] = (float, [])


class PytensorMarginalQuadraticCache:
    """Float64 quadratic coefficients read by the state-only PyTensor graph."""

    def __init__(self, initial: MarginalQuadraticCache) -> None:
        # Large absolute concentrations can make the quadratic terms cancel.
        dtype = np.float64
        self.constant = pytensor.shared(
            np.asarray(initial.constant, dtype=dtype),
            name="cached_marginal_constant",
        )
        self.linear = pytensor.shared(
            np.asarray(initial.linear, dtype=dtype),
            name="cached_marginal_linear",
        )
        self.precision = pytensor.shared(
            np.asarray(initial.precision, dtype=dtype),
            name="cached_marginal_precision",
        )

    @property
    def n_state(self) -> int:
        """Return the represented affine-coefficient dimension."""
        return int(self.linear.get_value(borrow=True).size)

    def log_likelihood(self, coefficients: TensorVariable) -> TensorVariable:
        """Return the normalized cached quadratic as a PyTensor scalar."""
        coefficients = coefficients.astype(self.linear.dtype)
        return cast(
            TensorVariable,
            self.constant
            + pt.dot(self.linear, coefficients)
            - np.asarray(0.5, dtype=self.constant.dtype)
            * pt.dot(coefficients, pt.dot(self.precision, coefficients)),
        )

    def update(self, cache: MarginalQuadraticCache) -> None:
        """Install the supplied state-likelihood quadratic between compound steps."""
        self.constant.set_value(np.asarray(cache.constant, dtype=self.constant.dtype))
        self.linear.set_value(np.asarray(cache.linear, dtype=self.linear.dtype))
        self.precision.set_value(np.asarray(cache.precision, dtype=self.precision.dtype))


class _PytensorSigmaLikelihoodOp(Op):
    """Exact sigma conditional with a chain-local residual in prepared mode coordinates."""

    # Keep the prepared arrays out of Numba's object-mode callbacks.
    holds_numpy_target = True

    def __init__(self, target: FixedOuCachedSigmaTarget) -> None:
        self.target = target
        self.residual = pytensor.shared(
            np.zeros(target.n_obs, dtype=np.float64),
            name="sigma_conditional_mode_residual",
        )

    def make_node(self, *inputs: Any) -> Apply:
        sigma, residual = inputs
        sigma_variable = pt.as_tensor_variable(sigma)
        residual_variable = pt.as_tensor_variable(residual)
        if sigma_variable.ndim != 1:
            raise TypeError("sigma must be a one-dimensional PyTensor variable.")
        if residual_variable.ndim != 1:
            raise TypeError("residual must be a one-dimensional PyTensor variable.")
        return Apply(
            self,
            [sigma_variable, residual_variable],
            [pt.dscalar(), pt.dvector()],
        )

    def perform(
        self,
        node: Apply,
        inputs: Sequence[Any],
        output_storage: OutputStorageType,
    ) -> None:
        del node
        sigma = np.asarray(inputs[0], dtype=np.float64)
        transformed_residual = np.asarray(inputs[1], dtype=np.float64)
        log_likelihood, gradient_amplitude = self.target._evaluate_from_transformed_residual(
            transformed_residual, sigma,
        )
        output_storage[0][0] = np.asarray(
            log_likelihood,
            dtype=np.float64,
        )
        output_storage[1][0] = np.asarray(
            gradient_amplitude,
            dtype=np.float64,
        )

    def L_op(
        self,
        inputs: Sequence[Variable],
        outputs: Sequence[Variable],
        output_grads: Sequence[Variable],
    ) -> list[Variable]:
        if not isinstance(output_grads[1].type, DisconnectedType):
            return [
                grad_not_implemented(self, 0, inputs[0]),
                grad_not_implemented(self, 1, inputs[1]),
            ]
        logp_gradient = cast(TensorVariable, output_grads[0])
        amplitude_gradient = cast(TensorVariable, outputs[1])
        return [
            logp_gradient * amplitude_gradient,
            grad_not_implemented(self, 1, inputs[1]),
        ]

    def infer_shape(self, *args: Any) -> list[tuple[Any, ...]]:
        """Accept both ``(node, shapes)`` and legacy ``(fgraph, node, shapes)`` hooks."""
        input_shapes = args[-1]
        return [(), input_shapes[0]]

    def install_residual(self, residual: ArrayLike) -> None:
        """Transform the observation residual once for the next conditional trajectory."""
        value = np.asarray(residual, dtype=np.float64)
        if value.shape != (self.target.n_obs,):
            raise ValueError(f"residual has shape {value.shape}, expected {(self.target.n_obs,)}.")
        # Preserve nonfinite rejection without transforming invalid observations.
        if np.isfinite(value).all():
            with np.errstate(over="ignore", invalid="ignore"):
                value = self.target.prepared.mode_transform @ value
        self.residual.set_value(value)


@dataclass_state
class _CachedSigmaNutsState(StepMethodState):
    """Chain-local state including the delegated stock PyMC NUTS state."""

    tune: bool
    nuts_step: Any


class PymcCachedSigmaNutsStep(BlockedStep):
    """Sample site amplitudes conditional on the current completed model mean."""

    name = "cached_sigma_nuts"
    default_blocked = True
    stats_dtypes_shapes: ClassVar[dict[str, tuple[type, list[int]]]] = {
        "tune": (bool, []),
        "sigma_nuts_tree_steps": (int, []),
        "sigma_nuts_tree_depth": (int, []),
        "sigma_nuts_diverging": (bool, []),
        "sigma_nuts_divergences": (int, []),
        "sigma_nuts_energy_error": (float, []),
        "sigma_nuts_max_energy_error": (float, []),
        "sigma_nuts_reached_max_treedepth": (bool, []),
        "sigma_nuts_index_in_trajectory": (int, []),
        "sigma_accept_probability": (float, []),
        "sigma_proposal_scale": (float, []),
        "cache_refreshes": (int, []),
    }
    _state_class = _CachedSigmaNutsState

    def __init__(  # noqa: PLR0913
        self,
        sigma: TensorVariable,
        *,
        target: FixedOuCachedSigmaTarget,
        shared_cache: PytensorMarginalQuadraticCache,
        initial_cache: MarginalQuadraticCache,
        modelled_mean: TensorVariable,
        target_accept: float = 0.8,
        max_treedepth: int = 10,
        early_max_treedepth: int = 8,
        step_scale: float = 0.25,
        initial_point: PointType | None = None,
        model: pm.Model | None = None,
        blocked: bool = True,
        rng: RandomGenerator = None,
    ) -> None:
        outer_model = modelcontext(model)
        value_vars = get_value_vars_from_user_vars([sigma], outer_model)
        if len(value_vars) != 1:
            raise ValueError("Exactly one grouped sigma variable is required.")
        sigma_value_name = cast(str | None, value_vars[0].name)
        if not sigma_value_name:
            raise ValueError("The transformed-sigma point name must be non-empty.")
        if shared_cache.n_state != target.n_state:
            raise ValueError("Shared cache and marginalized target dimensions differ.")
        if not np.isfinite(target_accept) or not 0.0 < target_accept < 1.0:
            raise ValueError("target_accept must lie strictly between zero and one.")
        if max_treedepth <= 0:
            raise ValueError("max_treedepth must be positive.")
        if early_max_treedepth <= 0 or early_max_treedepth > max_treedepth:
            raise ValueError(
                "early_max_treedepth must be positive and no larger than max_treedepth."
            )
        if not np.isfinite(step_scale) or step_scale <= 0.0:
            raise ValueError("step_scale must be finite and positive.")

        point = outer_model.initial_point() if initial_point is None else initial_point
        try:
            initial_eta = np.asarray(point[sigma_value_name])
        except KeyError as exc:
            raise KeyError(f"Initial point is missing value {exc.args[0]!r}.") from exc
        if initial_eta.shape != (target.n_group,):
            raise ValueError(
                f"Initial transformed sigma has shape {initial_eta.shape}, "
                f"expected {(target.n_group,)}."
            )
        outer_sigma_rv = outer_model.values_to_rvs[value_vars[0]]
        # The conditional density needs the physical prior and its transform Jacobian.
        prior_logp = outer_model.logp(vars=[outer_sigma_rv], jacobian=True)
        # Reuse PyMC's inverse transform for both log and bounded interval coordinates.
        physical_sigma = outer_model.replace_rvs_by_values([sigma])[0]
        dependencies = set(graph_inputs([prior_logp, physical_sigma]))
        if any(value in dependencies for value in outer_model.value_vars if value is not value_vars[0]):
            raise ValueError("Cached amplitudes require independent priors without other free variables.")
        self.physical_sigma_fn = pytensor.function([value_vars[0]], physical_sigma)
        prior_logp_fn = pytensor.function([value_vars[0]], prior_logp)
        if not np.isfinite(initial_eta).all() or not np.isfinite(prior_logp_fn(initial_eta)):
            raise ValueError("Initial site amplitudes require a finite transformed point and prior density.")

        self.vars = value_vars
        self.blocked = blocked
        self.rng = get_random_generator(rng)
        self.target = target
        self.shared_cache = shared_cache
        self.sigma_value_name = sigma_value_name
        modelled_mean_value = outer_model.replace_rvs_by_values([modelled_mean])[0]
        self.modelled_mean_fn = outer_model.compile_fn(
            modelled_mean_value,
            inputs=outer_model.value_vars,
            on_unused_input="ignore",
        )
        initial_mean = np.asarray(self.modelled_mean_fn(point), dtype=np.float64)
        if initial_mean.shape != (target.n_obs,):
            raise ValueError(
                "Modelled mean has shape "
                f"{initial_mean.shape}, expected {(target.n_obs,)}."
            )
        self.tune = True
        initial_sigma = self.physical_sigma_fn(initial_eta)
        if not np.isfinite(initial_sigma).all() or np.any(initial_sigma <= 0.0):
            raise ValueError("Initial site amplitudes must be finite and strictly positive.")
        tolerance = 8.0 * np.finfo(initial_eta.dtype).eps
        if not np.allclose(initial_cache.sigma, initial_sigma, rtol=tolerance, atol=0.0):
            raise ValueError("Initial cache and transformed sigma point do not match.")
        self.current_cache = initial_cache
        self.current_eta = initial_eta.astype(np.float64)

        point_dtype = initial_eta.dtype
        self.likelihood_op = _PytensorSigmaLikelihoodOp(target)
        # Isolate amplitude NUTS from the outer state graph and observed likelihood.
        with pm.Model(model=None) as conditional_model:
            conditional_sigma = pm.Flat(
                sigma_value_name, shape=target.n_group, dtype=point_dtype.name,
            )
            conditional_prior, conditional_physical = clone_replace(
                [prior_logp, physical_sigma],
                replace={value_vars[0]: conditional_model.rvs_to_values[conditional_sigma]},
            )
            likelihood, _ = cast(
                list[TensorVariable],
                self.likelihood_op(conditional_physical, self.likelihood_op.residual),
            )
            pm.Potential("sigma_conditional_likelihood", likelihood + conditional_prior)
        conditional_initial = conditional_model.initial_point()
        conditional_initial[sigma_value_name] = initial_eta.copy()
        nuts_rng, potential_rng = self.rng.spawn(2)
        potential = QuadPotentialDiagAdapt(
            target.n_group,
            np.zeros(target.n_group, dtype=point_dtype),
            np.ones(target.n_group, dtype=point_dtype),
            10,
            dtype=point_dtype.name,
            rng=potential_rng,
        )
        self.conditional_model = conditional_model
        self.conditional_sigma = conditional_sigma
        self.nuts_step = pm.NUTS(
            vars=[conditional_sigma],
            target_accept=target_accept,
            max_treedepth=int(max_treedepth),
            early_max_treedepth=int(early_max_treedepth),
            step_scale=float(step_scale),
            model=conditional_model,
            initial_point=conditional_initial,
            rng=nuts_rng,
            dtype=point_dtype.name,
            potential=potential,
            # The numerical Op already runs in NumPy/SciPy. CVM avoids copying
            # its captured target through Numba's object-mode callback per call.
            compile_kwargs={"mode": Mode(linker="cvm", optimizer="fast_run")},
        )

    def _point_values(self, point: PointType) -> tuple[FloatArray, FloatArray]:
        eta = np.asarray(point[self.sigma_value_name])
        modelled_mean = np.asarray(
            self.modelled_mean_fn(point),
            dtype=np.float64,
        )
        residual = self.target.observations - modelled_mean
        return eta.astype(np.float64), residual

    def _ensure_cache_matches(self, eta: FloatArray) -> int:
        if np.array_equal(eta, self.current_eta):
            return 0
        self.current_cache = self.target.refresh(self.physical_sigma_fn(eta.astype(self.vars[0].dtype)))
        self.shared_cache.update(self.current_cache)
        self.current_eta = eta.copy()
        return 1

    def step(self, point: PointType) -> tuple[PointType, StatsType]:
        """Delegate the conditional trajectory and refresh only when changed."""
        eta_initial, residual = self._point_values(point)
        cache_refreshes = self._ensure_cache_matches(eta_initial)
        self.likelihood_op.install_residual(residual)
        conditional_point = {
            self.sigma_value_name: np.asarray(point[self.sigma_value_name]).copy()
        }
        conditional_updated, stats = self.nuts_step.step(conditional_point)
        if len(stats) != 1:
            raise AssertionError("Stock sigma NUTS returned an unexpected stats block.")
        nuts_stats = stats[0]
        eta_next_point = np.asarray(
            conditional_updated[self.sigma_value_name],
            dtype=np.asarray(point[self.sigma_value_name]).dtype,
        )
        eta_next = eta_next_point.astype(np.float64)
        changed = not np.array_equal(eta_next, eta_initial)
        if changed:
            cache = self.target.refresh(self.physical_sigma_fn(eta_next_point))
            self.current_cache = cache
            self.shared_cache.update(cache)
            self.current_eta = eta_next.copy()
            cache_refreshes += 1
        point_new = point.copy()
        point_new[self.sigma_value_name] = eta_next_point
        return point_new, [
            {
                "tune": self.tune,
                "sigma_nuts_tree_steps": int(nuts_stats["tree_size"]),
                "sigma_nuts_tree_depth": int(nuts_stats["depth"]),
                "sigma_nuts_diverging": bool(nuts_stats["diverging"]),
                "sigma_nuts_divergences": int(nuts_stats["divergences"]),
                "sigma_nuts_energy_error": float(nuts_stats["energy_error"]),
                "sigma_nuts_max_energy_error": float(nuts_stats["max_energy_error"]),
                "sigma_nuts_reached_max_treedepth": bool(
                    nuts_stats["reached_max_treedepth"]
                ),
                "sigma_nuts_index_in_trajectory": int(
                    nuts_stats["index_in_trajectory"]
                ),
                "sigma_accept_probability": float(nuts_stats["mean_tree_accept"]),
                "sigma_proposal_scale": float(nuts_stats["step_size"]),
                "cache_refreshes": cache_refreshes,
            }
        ]

    def setup_chain(self, rng: RandomGenerator, tune: int, draws: int) -> None:
        """Propagate PyMC's per-chain setup into the delegated stock NUTS step.

        Args:
            rng: Random generator for this chain.
            tune: Number of tuning iterations.
            draws: Number of posterior draws.
        """
        parent_setup = getattr(super(), "setup_chain", None)
        if parent_setup is None:  # PyMC 6.0 uses set_rng for per-chain setup.
            super().set_rng(rng)
            self.nuts_step.set_rng(self.rng.spawn(1)[0])
        else:
            parent_setup(rng, tune, draws)
            self.nuts_step.setup_chain(self.rng.spawn(1)[0], tune, draws)

    def set_rng(self, rng: RandomGenerator) -> None:
        """Reseed this step and its delegated NUTS step.

        Older PyMC releases call this method during sampling. Newer releases
        call :meth:`setup_chain` directly and supply tuning and draw counts.

        Args:
            rng: Random generator for this chain.
        """
        self.setup_chain(rng, tune=0, draws=0)

    def stop_tuning(self) -> None:
        """Freeze delegated step-size and mass-matrix adaptation."""
        self.nuts_step.stop_tuning()
        self.tune = False

    def reset_tuning(self) -> None:
        """Reset delegated NUTS adaptation for a fresh chain."""
        self.nuts_step.reset_tuning()
        self.tune = True

    @staticmethod
    def competence(var: Any, has_grad: bool) -> Literal[Competence.INCOMPATIBLE]:
        """Never claim variables through PyMC's automatic assignment."""
        return Competence.INCOMPATIBLE


class _RecordsCachedLogLikelihood:
    """Record the installed quadratic at the point returned by the last step of a sweep."""

    log_likelihood_fn: Callable[[PointType], Any]

    def record_log_likelihood(self, model: pm.Model, cached_state_logp: TensorVariable) -> None:
        """Compile the installed quadratic as a function of a transformed point."""
        quadratic = model.replace_rvs_by_values([cached_state_logp])[0]
        self.log_likelihood_fn = model.compile_fn(quadratic, inputs=model.value_vars, on_unused_input="ignore")

    def step(self, point: PointType) -> tuple[PointType, StatsType]:
        """Take the wrapped transition and record the quadratic at the new point."""
        point_new, stats = super().step(point)  # type: ignore[misc]
        stats[0][CACHED_LOG_LIKELIHOOD_STAT] = float(self.log_likelihood_fn(point_new))
        return point_new, stats


class _RecordingNuts(_RecordsCachedLogLikelihood, pm.NUTS):
    """Stock state NUTS that ends the sweep and records its likelihood."""

    stats_dtypes_shapes: ClassVar[dict[str, tuple[Any, list[int]]]] = {
        **pm.NUTS.stats_dtypes_shapes, CACHED_LOG_LIKELIHOOD_STAT: _RECORDED_STAT_INFO,
    }


class _RecordingCachedSigmaStep(_RecordsCachedLogLikelihood, PymcCachedSigmaNutsStep):
    """Amplitude step that ends a sweep without active states and records its likelihood."""

    stats_dtypes_shapes: ClassVar[dict[str, tuple[type, list[int]]]] = {
        **PymcCachedSigmaNutsStep.stats_dtypes_shapes, CACHED_LOG_LIKELIHOOD_STAT: _RECORDED_STAT_INFO,
    }


def _make_cached_state_step(  # noqa: PLR0913
    *,
    model: pm.Model,
    states: Sequence[TensorVariable],
    cached_state_logp: TensorVariable | None,
    point: PointType,
    state_target_accept: float,
    rng: RandomGenerator,
    nuts_kwargs: Mapping[str, Any] | None = None,
    record_log_likelihood: bool = False,
) -> pm.NUTS:
    """Return stock state NUTS on the model priors plus the installed cached quadratic.

    With ``record_log_likelihood``, each transition also records
    ``cached_state_logp`` at its returned point as a sample statistic.
    """
    state_function = None
    if cached_state_logp is not None:
        state_values = get_value_vars_from_user_vars(list(states), model)
        quadratic = model.replace_rvs_by_values([cached_state_logp])[0]
        cost = model.logp(vars=model.free_RVs, jacobian=True) + quadratic
        state_function = ValueGradFunction(
            costs=[cost],
            grad_vars=state_values,
            extra_vars_and_values={
                value: point[cast(str, value.name)]
                for value in model.value_vars
                if value not in state_values
            },
            model=model,
            initial_point=point,
            ravel_inputs=True,
        )
        state_function.set_extra_values(point)
    step_class = _RecordingNuts if record_log_likelihood else pm.NUTS
    with model:
        step = step_class(
            vars=list(states),
            target_accept=state_target_accept,
            initial_point=point,
            model=model,
            rng=rng,
            logp_dlogp_func=state_function,
            **(nuts_kwargs or {}),
        )
    if isinstance(step, _RecordingNuts):
        step.record_log_likelihood(model, cast(TensorVariable, cached_state_logp))
    return step


def make_cached_sigma_compound_step(  # noqa: PLR0913
    *,
    model: pm.Model,
    sigma: TensorVariable | None,
    states: Sequence[TensorVariable],
    modelled_mean: TensorVariable,
    target: FixedOuCachedSigmaTarget,
    shared_cache: PytensorMarginalQuadraticCache,
    initial_cache: MarginalQuadraticCache,
    cached_state_logp: TensorVariable | None = None,
    initial_point: PointType | None = None,
    sigma_target_accept: float = 0.8,
    state_target_accept: float = 0.9,
    state_nuts_kwargs: Mapping[str, Any] | None = None,
    record_log_likelihood: bool = False,
    rng: RandomGenerator = None,
) -> CompoundStep:
    """Construct the required sigma-then-state stock PyMC compound sweep.

    At the start of each sweep, the sigma step evaluates ``modelled_mean`` at
    the current state point. It then updates sigma and refreshes the quadratic
    for the value returned by that transition before the following stock NUTS
    step jointly updates ``states``. With no active states, the sweep contains
    only the amplitude step.

    ``sigma=None`` declares fixed site amplitudes: ``initial_cache`` is then
    the exact state quadratic for the whole run. It is installed once, there
    is no amplitude step and no refresh, and the sweep contains only the state
    NUTS step (``sigma_target_accept`` is unused). Fixed amplitudes with no
    active states leave nothing to sample and are rejected.
    ``state_nuts_kwargs`` passes additional PyMC NUTS options, such as
    ``max_treedepth``, to the state step. Use ``state_target_accept`` for its
    target acceptance rate.

    Observed models require an explicit ``cached_state_logp`` expression. The
    state function combines this quadratic with the model's free-variable
    priors and transform Jacobians, excluding the observed likelihood. Legacy
    Potential-only callers may omit the expression. Prepared inputs must stay
    fixed after construction.

    With ``record_log_likelihood``, the last step of each sweep records
    ``cached_state_logp`` at the swept point as the sample statistic
    :data:`CACHED_LOG_LIKELIHOOD_STAT`. The installed quadratic then belongs to
    that draw's amplitudes, so the value is the normalized joint observation
    likelihood of the draw.

    Raises:
        ValueError: If an observed model lacks ``cached_state_logp``, if
            recording lacks it, if fixed amplitudes have no active states, or
            if the fixed cache does not match the target dimensions.
    """
    if cached_state_logp is None and model.observed_RVs:
        raise ValueError("Observed models require an explicit cached_state_logp for state NUTS.")
    if cached_state_logp is None and record_log_likelihood:
        raise ValueError("Recording the cached log likelihood requires cached_state_logp.")
    if sigma is None:
        if not states:
            raise ValueError(
                "Fixed site amplitudes leave no active states to sample; the cached fixed-OU "
                "sampler needs at least one active state."
            )
        if shared_cache.n_state != target.n_state or initial_cache.n_state != target.n_state:
            raise ValueError("Shared cache and marginalized target dimensions differ.")
    point = model.initial_point() if initial_point is None else initial_point
    root_rng = get_random_generator(rng)
    sigma_rng, state_rng = root_rng.spawn(2)
    if sigma is None:
        # Fixed amplitudes: the quadratic is exact for every state, so it is
        # installed once and never refreshed.
        shared_cache.update(initial_cache)
        return CompoundStep([
            _make_cached_state_step(
                model=model,
                states=states,
                cached_state_logp=cached_state_logp,
                point=point,
                state_target_accept=state_target_accept,
                rng=state_rng,
                nuts_kwargs=state_nuts_kwargs,
                record_log_likelihood=record_log_likelihood,
            )
        ])
    # With active states, the state step ends the sweep and records instead.
    sigma_class = _RecordingCachedSigmaStep if record_log_likelihood and not states else PymcCachedSigmaNutsStep
    sigma_step = sigma_class(
        sigma,
        target=target,
        shared_cache=shared_cache,
        initial_cache=initial_cache,
        modelled_mean=modelled_mean,
        target_accept=sigma_target_accept,
        initial_point=point,
        model=model,
        rng=sigma_rng,
    )
    if not states:
        if isinstance(sigma_step, _RecordingCachedSigmaStep):
            sigma_step.record_log_likelihood(model, cast(TensorVariable, cached_state_logp))
        return CompoundStep([sigma_step])
    state_step = _make_cached_state_step(
        model=model,
        states=states,
        cached_state_logp=cached_state_logp,
        point=point,
        state_target_accept=state_target_accept,
        rng=state_rng,
        nuts_kwargs=state_nuts_kwargs,
        record_log_likelihood=record_log_likelihood,
    )
    return CompoundStep([sigma_step, state_step])


__all__ = [
    "CACHED_LOG_LIKELIHOOD_STAT",
    "PymcCachedSigmaNutsStep",
    "PytensorMarginalQuadraticCache",
    "make_cached_sigma_compound_step",
]
