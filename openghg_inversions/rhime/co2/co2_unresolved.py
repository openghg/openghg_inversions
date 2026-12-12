"""Condition persisted CO2 country functionals on a saved fit's draws.

Staged CO2 outputs report complete native country totals when the prepared
artifact carries :attr:`~openghg_inversions.rhime.co2.co2_preparation.Co2PreparedInputs.country_functionals`.
This module rebuilds what
:func:`~openghg_inversions.postprocessing.unresolved_functionals.complete_functional_draws`
needs from the saved trace and prepared artifact alone: each posterior draw's
observation residual and the fit's own ``(A + R)^-1`` at that draw's noise
parameters.

``A`` is the aggregation-error covariance the fit used, as stored in the
prepared artifact. The products use the exact unresolved covariance
``B_perp``, so the joint covariance of the products and the observations is
consistent only with the exact ``A``: an artifact carrying country products
must store dense ``A`` (``aggregation_error_rank=None``), and the fit then
samples the same ``A`` it is conditioned on. The conditioning carries the
artifact's
:attr:`~openghg_inversions.rhime.co2.co2_preparation.Co2PreparedInputs.reduction_identity`,
which the products must share, and records a structured account of the
``A`` and noise model it used.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import replace
import json

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
import xarray as xr

from openghg_inversions.coherent_reduction import NativeFunctionalProducts
from openghg_inversions.models.fixed_ou import prepare_fixed_ou_low_rank
from openghg_inversions.models.outer_flux import (
    _OUTER_FACTOR, _OUTER_MEAN, _OUTER_OBSERVATION_FACTOR, _OUTER_RANK, _OUTER_REGRESSION,
)
from openghg_inversions.postprocessing.contracts import _MARGINALISED_OUTER_FLUX_MASK
from openghg_inversions.postprocessing.outer_flux import _OuterFluxConditioning
from openghg_inversions.observation_error import (
    ObservationCovariance,
    aggregation_error_as_low_rank,
    resolve_aggregation_error,
)
from openghg_inversions.postprocessing.co2_flux_outputs import (
    COUNTRY_FUNCTIONAL_DIM,
    _check_complete_country_scope,
    co2_country_functionals,
)
from openghg_inversions.postprocessing.countries import Countries
from openghg_inversions.postprocessing.inversion_output import _marginalises_outer_flux, trace_group
from openghg_inversions.postprocessing.unresolved_functionals import (
    ObservationCovarianceSolve,
    UnresolvedFunctionalConditioning,
    fixed_ou_solve,
)

from .co2_affine_output import BoundCo2AffineFluxMap
from .co2_preparation import Co2PreparedInputs

__all__ = ["co2_unresolved_conditioning"]

FloatArray = NDArray[np.float64]
SAMPLE_DIMS = ("chain", "draw")
OU_SITE_AMPLITUDE = "ou_site_amplitude"
OU_SITE_INDEX = "ou_site_index"
OU_TAU_HOURS = "ou_tau_hours"
OU_SITE_DIM = "ou_site"
# Likelihoods whose observation covariance is the aggregation error plus one
# diagonal independent variance per draw, recorded through ``epsilon``.
_DIAGONAL_LIKELIHOODS = {
    ("openghg_inversions.models.site_sigma", "add_site_sigma_gaussian_likelihood"),
}
# Minimum relative tolerance when recovering variance from a recorded scale.
_VARIANCE_ROUNDOFF = 1e-8


def _conditioning_record(
    prepared: Co2PreparedInputs, *, noise: str, varies_by_draw: bool, includes_outer: bool
) -> str:
    """Return the JSON account of ``A`` and ``R`` used to condition, for output metadata."""
    return json.dumps(
        {
            "aggregation_error": prepared.aggregation_error_mode,
            "aggregation_error_exact": prepared.aggregation_error_mode == "dense",
            "aggregation_error_rank": prepared.provenance.get("aggregation_error_rank"),
            "noise": noise,
            "includes_outer_flux_covariance": includes_outer,
            "varies_by_draw": varies_by_draw,
        },
        sort_keys=True,
    )


def co2_unresolved_conditioning(
    trace: xr.DataTree,
    prepared: Co2PreparedInputs,
    *,
    bound: BoundCo2AffineFluxMap,
    countries: Countries,
    seed: int = 0,
    outer: _OuterFluxConditioning | None = None,
) -> UnresolvedFunctionalConditioning:
    """Return per-draw conditioning for the prepared country functionals.

    Supported likelihoods are the default additive-sigma and the site-sigma
    likelihoods, whose covariance is ``A + diag(v)`` with ``v`` recovered per
    draw as ``epsilon**2 - diag(A)`` with the reported error variance as a
    lower bound, and both fixed-OU likelihoods (fixed or
    inferred amplitudes, including the cached-sigma recipe), whose
    covariance is rebuilt from the recorded observation error, OU site
    index, time scales and each draw's site amplitudes. Other recorded
    likelihoods raise ``ValueError`` rather than claiming complete outputs.

    Products are restricted to the requested countries. States the
    preparation marginalised into ``A`` (``state_information_marginalised``)
    are declared on the result. The solve's ``description`` is a JSON record
    of the ``A`` (always the exact dense ``A`` here) and noise model used.

    Args:
        trace: Annotated CO2 trace generated from ``prepared``.
        prepared: Prepared artifact with ``country_functionals``.
        bound: Affine reconstruction bound to ``prepared``.
        countries: Requested reporting countries on the map's grid.
        seed: Seed for conditional-covariance draws.
        outer: Fitted outer conditioning, when its covariance was integrated into the likelihood.

    Returns:
        Conditioning for
        :func:`~openghg_inversions.postprocessing.co2_flux_outputs.co2_country_flux_outputs`.

    Raises:
        ValueError: If the artifact has no country functionals or does not
            store the exact ``A``, a requested country or source was not
            prepared, the trace lacks the residual or noise records, or the
            likelihood is unsupported or lacks required outer conditioning.
    """
    products = prepared.country_functionals
    if products is None:
        raise ValueError("Prepared CO2 inputs carry no country functional products.")
    if outer is None:
        _check_complete_country_scope(_marginalises_outer_flux(trace))
    if prepared.aggregation_error_mode != "dense":
        raise ValueError(
            "Complete CO2 country outputs require the exact dense A that the products were computed with; "
            "prepare again with aggregation_error_rank=None."
        )
    source_dim = bound.affine_map.native_dims[0] if len(bound.affine_map.native_dims) == 3 else None
    requested = co2_country_functionals(bound, countries, source_dim=source_dim).indexes[COUNTRY_FUNCTIONAL_DIM]
    products = _select_functionals(products, requested)

    inputs = prepared.inv_inputs
    roles = json.loads(trace.attrs.get("rhime_variable_roles", "{}"))
    residual = outer.residual if outer is not None else _residual(trace, prepared, roles)

    marginalised = inputs.get("state_information_marginalised")
    return UnresolvedFunctionalConditioning(
        products=products,
        residual=residual,
        solve=outer.solve if outer is not None else _observation_solve(trace, prepared, roles),
        reduction_identity=prepared.reduction_identity,
        marginalised=None if marginalised is None else marginalised.astype(bool),
        seed=seed,
    )


def _residual(trace: xr.DataTree, prepared: Co2PreparedInputs, roles: dict[str, str]) -> xr.DataArray:
    """Read each draw's residual against the fitted model mean."""
    observations = prepared.inv_inputs["mf"]
    posterior = trace_group(trace, "posterior")
    model_mean = roles.get("model_mean")
    if model_mean not in posterior:
        raise ValueError("CO2 conditioning requires posterior model_mean draws for residuals.")
    modelled, _ = xr.align(posterior[model_mean], observations, join="exact", copy=False)
    residual = (observations - modelled).transpose(*SAMPLE_DIMS, "nmeasure")
    return residual.rename("residual").assign_attrs(units=observations.attrs["units"])


def _co2_outer_conditioning(trace: xr.DataTree, prepared: Co2PreparedInputs) -> _OuterFluxConditioning:
    """Decode and validate the conditioning record attached to the fitted trace."""
    constants = trace_group(trace, "constant_data") if "constant_data" in trace.children else xr.Dataset()
    names = (_MARGINALISED_OUTER_FLUX_MASK, _OUTER_MEAN, _OUTER_REGRESSION, _OUTER_FACTOR, _OUTER_OBSERVATION_FACTOR)
    if missing := set(names).difference(constants):
        raise ValueError(f"CO2 outer flux conditioning data are missing ({sorted(missing)!r}); refit the inversion.")
    held, mean, regression, factor, observation_factor = (constants[name] for name in names)
    reference = prepared.inv_inputs["alpha_prior_mean"]
    observations = prepared.inv_inputs["mf"]
    state_dim = reference.dims[0]
    other_dim = "outer_conditioning_state"
    roles = json.loads(trace.attrs["rhime_variable_roles"])
    state = trace_group(trace, "posterior")[roles["flux_scale"]]
    expected = ((state_dim,), (state_dim,), (state_dim, other_dim), (state_dim, _OUTER_RANK), ("nmeasure", _OUTER_RANK))
    try:
        if tuple(array.dims for array in (held, mean, regression, factor, observation_factor)) != expected:
            raise ValueError("unexpected dimensions")
        xr.align(held, mean, regression, factor, observation_factor, reference, observations, state, join="exact", copy=False)
        if not np.array_equal(regression[other_dim], np.arange(reference.size)):
            raise ValueError("regression state order differs")
        if not np.isin(held.to_numpy(), [0, 1]).all() or not held.any():
            raise ValueError("invalid outer-state selection")
        held = held.astype(bool)
        mask = held.to_numpy()
        if not all(np.isfinite(a.to_numpy()).all() for a in (mean, regression, factor, observation_factor)):
            raise ValueError("non-finite conditioning values")
        if np.any(factor.to_numpy()[~mask]) or np.any(regression.to_numpy()[~mask]) or np.any(regression.to_numpy()[:, mask]):
            raise ValueError("factors do not match the selected outer states")
        removed = prepared.inv_inputs.get("state_information_marginalised")
        if removed is not None and bool((held & removed.astype(bool)).any()):
            raise ValueError("fit-time selection overlaps preparation-time marginalisation")
    except ValueError as error:
        raise ValueError(f"Incompatible fitted CO2 outer flux conditioning data: {error}; refit the inversion.") from error
    return _OuterFluxConditioning(
        held, mean, regression, factor, observation_factor, _residual(trace, prepared, roles),
        _observation_solve(trace, prepared, roles, outer_factor=observation_factor),
    )


def _select_functionals(products: NativeFunctionalProducts, requested: pd.Index) -> NativeFunctionalProducts:
    """Return the products' rows for ``requested`` functionals, in that order.

    Rows of ``Q`` are independent functionals, so any subset of rows keeps
    exact products: their entries of ``Q m``, ``D`` and ``Q B_perp H.T``, and
    the matching block of ``Q B_perp Q.T``.
    """
    prepared_index = products.functional_mean.indexes[COUNTRY_FUNCTIONAL_DIM]
    if prepared_index.equals(requested) and list(prepared_index.names) == list(requested.names):
        return products
    if list(prepared_index.names) != list(requested.names):
        raise ValueError(
            "Requested country functionals use different levels from the prepared ones "
            f"({list(requested.names)!r} != {list(prepared_index.names)!r})."
        )
    positions = prepared_index.get_indexer(requested)
    if (positions < 0).any():
        missing = [label for label, position in zip(requested, positions, strict=True) if position < 0]
        raise ValueError(
            f"Country functionals were not prepared for {missing[:5]!r}; prepare again with these countries "
            "or report retained-only country totals."
        )
    column_dim = str(products.unresolved_covariance.dims[1])
    rows = {COUNTRY_FUNCTIONAL_DIM: positions}
    return replace(
        products,
        functional_mean=products.functional_mean.isel(rows),
        retained_response=products.retained_response.isel(rows),
        unresolved_observation_covariance=products.unresolved_observation_covariance.isel(rows),
        unresolved_covariance=products.unresolved_covariance.isel({**rows, column_dim: positions}),
    )


def _observation_solve(
    trace: xr.DataTree,
    prepared: Co2PreparedInputs,
    roles: dict[str, str],
    *,
    outer_factor: xr.DataArray | None = None,
) -> ObservationCovarianceSolve:
    """Select the fit's per-draw ``(A + R)^-1`` from its recorded likelihood."""
    aggregation = resolve_aggregation_error(prepared.inv_inputs, prepared.aggregation_error_mode)
    aggregation = aggregation.with_added_factor(outer_factor)
    constant = trace_group(trace, "constant_data") if "constant_data" in trace.children else xr.Dataset()
    if OU_TAU_HOURS in constant:
        return _fixed_ou_solve(trace, prepared, aggregation, constant)
    builder = trace.attrs.get("rhime_likelihood_builder")
    if builder is not None:
        identity = json.loads(builder)
        if (identity.get("module"), identity.get("qualname")) not in _DIAGONAL_LIKELIHOODS:
            raise ValueError(
                f"Complete CO2 country outputs do not support the recorded likelihood {identity!r}; "
                "supported likelihoods are additive_sigma, site_sigma and fixed_ou."
            )
    return _diagonal_solve(trace, prepared, aggregation, roles, constant)


def _fixed_ou_solve(
    trace: xr.DataTree,
    prepared: Co2PreparedInputs,
    aggregation: ObservationCovariance,
    constant: xr.Dataset,
) -> ObservationCovarianceSolve:
    """Rebuild the fit's fixed-OU covariance and use each draw's site amplitudes."""
    observations = prepared.inv_inputs["mf"]
    for name in ("error", OU_SITE_INDEX):
        if name not in constant:
            raise ValueError(f"Complete fixed-OU CO2 outputs require constant_data {name!r}.")
    error, site_index = xr.align(constant["error"], constant[OU_SITE_INDEX], observations, join="exact", copy=False)[:2]
    tau = constant[OU_TAU_HOURS]
    if tau.dims != (OU_SITE_DIM,):
        raise ValueError(f"Recorded {OU_TAU_HOURS!r} must have dimensions ({OU_SITE_DIM!r},).")
    labels = [str(label) for label in tau[OU_SITE_DIM].values]
    tau_hours = _hours(tau)
    factor, aggregation_diagonal = aggregation_error_as_low_rank(aggregation)
    covariance = prepare_fixed_ou_low_rank(
        factor,
        np.square(np.asarray(error.values, dtype=np.float64)) + aggregation_diagonal,
        np.asarray(observations["time"].values),
        np.asarray(site_index.values, dtype=np.int64),
        tau_hours,
        site_labels=labels,
    )
    posterior = trace_group(trace, "posterior")
    if OU_SITE_AMPLITUDE in posterior:
        amplitude = posterior[OU_SITE_AMPLITUDE]
        noise = "observation error + fixed-tau OU at each draw's site amplitudes"
    elif OU_SITE_AMPLITUDE in constant:
        state = posterior[json.loads(trace.attrs["rhime_variable_roles"])["flux_scale"]]
        amplitude = constant[OU_SITE_AMPLITUDE].expand_dims(
            {dim: state[dim].values for dim in SAMPLE_DIMS}
        )
        noise = "observation error + fixed-tau OU at fixed site amplitudes"
    else:
        raise ValueError(f"Complete fixed-OU CO2 outputs require {OU_SITE_AMPLITUDE!r} draws or constants.")
    amplitude = amplitude.assign_coords({OU_SITE_DIM: [str(label) for label in amplitude[OU_SITE_DIM].values]})
    return fixed_ou_solve(
        covariance,
        amplitude,
        site_dim=OU_SITE_DIM,
        observation_index=observations.indexes["nmeasure"],
        site_index=np.asarray(site_index.values, dtype=np.int64),
        description=_conditioning_record(
            prepared, noise=noise, varies_by_draw=bool(OU_SITE_AMPLITUDE in posterior),
            includes_outer=aggregation.includes_added_factor,
        ),
    )


def _hours(tau: xr.DataArray) -> np.ndarray:
    """Return fixed-OU time scales in hours from numeric hours or a decoded timedelta.

    The cached runner records numeric hours with ``units="hours"``; the
    linked runner tags its time scales as ``timedelta64``. Both mean the
    same durations.
    """
    values = np.asarray(tau.values)
    if np.issubdtype(values.dtype, np.timedelta64):
        return (values / np.timedelta64(1, "h")).astype(np.float64)
    units = tau.attrs.get("units", "hours")
    if str(units) not in {"hours", "hour", "h"}:
        raise ValueError(f"Recorded {OU_TAU_HOURS!r} must be in hours, got units {units!r}.")
    return np.asarray(values, dtype=np.float64)


def _diagonal_solve(
    trace: xr.DataTree,
    prepared: Co2PreparedInputs,
    aggregation: ObservationCovariance,
    roles: dict[str, str],
    constant: xr.Dataset,
) -> ObservationCovarianceSolve:
    """Recover each draw's diagonal variance, preserving the reported-error floor."""
    observations = prepared.inv_inputs["mf"]
    posterior = trace_group(trace, "posterior")
    name = roles.get("model_error")
    if name not in posterior:
        raise ValueError("Complete CO2 country outputs require posterior model_error (epsilon) draws.")
    epsilon, _ = xr.align(posterior[name], observations, join="exact", copy=False)
    epsilon = epsilon.transpose(*SAMPLE_DIMS, "nmeasure")
    total = np.square(np.asarray(epsilon.values, dtype=np.float64))
    independent = total - aggregation.marginal_variance[None, None, :]
    reported_error = constant.get("error", prepared.inv_inputs["mf_error"])
    reported_error, _ = xr.align(reported_error, observations, join="exact", copy=False)
    reported_variance = np.square(np.asarray(reported_error.transpose("nmeasure").values, dtype=np.float64))
    # Squaring a saved float32 scale can lose a small but positive variance.
    roundoff = max(_VARIANCE_ROUNDOFF, 4 * np.finfo(epsilon.dtype).eps) * total
    if np.any(independent < reported_variance - roundoff):
        raise ValueError(
            "Recorded epsilon is smaller than the combined prepared aggregation and reported error; "
            "the trace was not generated from this preparation's covariance."
        )
    independent = np.maximum(independent, reported_variance)
    chains = {label: position for position, label in enumerate(epsilon["chain"].values.tolist())}
    draws = {label: position for position, label in enumerate(epsilon["draw"].values.tolist())}
    index = observations.indexes["nmeasure"]
    varies = not np.all(independent == independent[:1, :1])
    description = _conditioning_record(
        prepared,
        noise="diagonal independent variance epsilon**2 - diag(A), bounded below by reported error variance",
        varies_by_draw=bool(varies),
        includes_outer=aggregation.includes_added_factor,
    )
    if not varies:
        factorized = _diagonal_update(aggregation, independent[0, 0])
        return ObservationCovarianceSolve(
            index, lambda rhs, chain, draw: factorized(rhs), varies_by_draw=False, description=description
        )

    def solve(rhs: FloatArray, chain: Hashable, draw: Hashable) -> FloatArray:
        """Solve with this draw's independent variance."""
        try:
            variance = independent[chains[chain], draws[draw]]
        except KeyError as error:
            raise ValueError(f"No epsilon draw for chain {chain!r}, draw {draw!r}.") from error
        return _diagonal_update(aggregation, variance)(rhs)

    return ObservationCovarianceSolve(index, solve, varies_by_draw=True, description=description)


def _diagonal_update(aggregation: ObservationCovariance, variance: FloatArray) -> Callable[[FloatArray], FloatArray]:
    """Factorize ``A + diag(variance)`` once and return its solve.

    Dense ``A`` uses a Cholesky factor. Low-rank ``A = F F.T + diag(d)`` uses
    the Woodbury identity with ``D = d + variance``, at ``O(n k^2)`` cost.
    """
    if aggregation.mode == "dense":
        assert aggregation.covariance is not None
        covariance = np.asarray(aggregation.covariance.values, dtype=np.float64) + np.diag(variance)
        factor = cho_factor(covariance, lower=True)
        return lambda rhs: np.asarray(cho_solve(factor, rhs), dtype=np.float64)
    if aggregation.mode == "low_rank":
        assert aggregation.factor is not None and aggregation.diagonal_variance is not None
        low_rank = np.asarray(aggregation.factor.values, dtype=np.float64)
        diagonal = np.asarray(aggregation.diagonal_variance.values, dtype=np.float64) + variance
    else:
        low_rank = np.empty((variance.size, 0))
        diagonal = aggregation.marginal_variance + variance
    if np.any(diagonal <= 0.0):
        raise ValueError("The diagonal part of A + R must be positive to condition country functionals.")
    weight = 1.0 / diagonal
    weighted = low_rank * weight[:, None]
    capacitance = cho_factor(np.eye(low_rank.shape[1]) + low_rank.T @ weighted, lower=True)

    def solve(rhs: FloatArray) -> FloatArray:
        """Apply the Woodbury inverse."""
        scaled = rhs * weight[:, None] if rhs.ndim == 2 else rhs * weight
        if not low_rank.shape[1]:
            return scaled
        return scaled - weighted @ cho_solve(capacitance, low_rank.T @ scaled)

    return solve
