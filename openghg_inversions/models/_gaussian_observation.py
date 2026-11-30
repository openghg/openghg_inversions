"""Private PyMC mechanics for Gaussian observation distributions.

This module owns the PyMC graph mechanics shared by concrete Gaussian
likelihood components. Error models such as additive sigma and pollution-event
scaling prepare their independent variance and fixed aggregation covariance,
then call :func:`add_gaussian_observation_likelihood` inside the active model.
When the whole covariance is fixed, as for the fixed-error likelihood,
:func:`add_factored_gaussian_observation_likelihood` factors it once at model
construction instead of on every log-density evaluation.
Concrete model components own the scientific covariance and call these private
helpers only after that choice has been made.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import pymc as pm
from pymc.pytensorf import floatX
import pytensor.tensor as pt
import xarray as xr
from pytensor.tensor.variable import TensorVariable

from openghg_inversions.models.components import add_model_data
from openghg_inversions.observation_error import (
    AGGREGATION_ERROR_COVARIANCE,
    DIAGONAL_RESIDUAL_VARIANCE,
    FIXED_OBSERVATION_COVARIANCE,
    LOW_RANK_FACTOR,
    ObservationCovariance,
)


@dataclass(frozen=True)
class RegisteredAggregationError:
    """Fixed observation covariance tensors registered with the active PyMC model."""

    mode: Literal["none", "dense", "low_rank"]
    marginal_variance: TensorVariable
    covariance: TensorVariable | None = None
    factor: TensorVariable | None = None
    diagonal_variance: TensorVariable | None = None


def add_marginal_variance_data(
    aggregation_error: ObservationCovariance | None,
    observations: xr.DataArray,
    *,
    output_dim: str,
) -> TensorVariable:
    """Register the marginal variance of fixed observation covariance with the active model.

    Args:
        aggregation_error: Validated backend-neutral covariance representation,
            or ``None`` for no fixed covariance contribution.
        observations: Observation vector supplying labels for the marginal
            variance.
        output_dim: Observation dimension.

    Returns:
        The registered marginal variance, or a zero constant without fixed
        covariance.
    """
    if aggregation_error is None:
        return pt.constant(floatX(0.0))
    combined = aggregation_error.includes_added_factor
    marginal = xr.DataArray(
        floatX(aggregation_error.marginal_variance),
        dims=(output_dim,),
        coords={output_dim: observations.coords[output_dim]},
        name="fixed_observation_marginal_variance" if combined else "aggregation_error_marginal_variance",
    )
    return add_model_data(marginal)


def add_aggregation_error_data(
    aggregation_error: ObservationCovariance | None,
    observations: xr.DataArray,
    *,
    output_dim: str,
) -> RegisteredAggregationError:
    """Register labelled fixed observation covariance data with the active model.

    Args:
        aggregation_error: Validated backend-neutral covariance representation,
            or ``None`` for no fixed covariance contribution.
        observations: Observation vector supplying labels for the marginal
            variance.
        output_dim: Observation dimension.

    Returns:
        Registered tensors used by the error scale and likelihood graph.
    """
    marginal_variance = add_marginal_variance_data(aggregation_error, observations, output_dim=output_dim)
    if aggregation_error is None:
        return RegisteredAggregationError(mode="none", marginal_variance=marginal_variance)
    combined = aggregation_error.includes_added_factor
    covariance = (
        add_model_data(
            aggregation_error.covariance,
            FIXED_OBSERVATION_COVARIANCE if combined else AGGREGATION_ERROR_COVARIANCE,
        )
        if aggregation_error.covariance is not None
        else None
    )
    factor = (
        add_model_data(aggregation_error.factor, "fixed_observation_factor" if combined else LOW_RANK_FACTOR)
        if aggregation_error.factor is not None
        else None
    )
    diagonal_variance = (
        add_model_data(
            aggregation_error.diagonal_variance,
            "fixed_observation_diagonal_variance" if combined else DIAGONAL_RESIDUAL_VARIANCE,
        )
        if aggregation_error.diagonal_variance is not None
        else None
    )
    return RegisteredAggregationError(
        mode=aggregation_error.mode,
        marginal_variance=marginal_variance,
        covariance=covariance,
        factor=factor,
        diagonal_variance=diagonal_variance,
    )


def _low_rank_gaussian_logp(
    value: TensorVariable,
    mean: TensorVariable,
    factor: TensorVariable,
    diagonal_variance: TensorVariable,
) -> TensorVariable:
    """Evaluate a normalized low-rank-plus-diagonal Gaussian log density.

    Args:
        value: Observation vector.
        mean: Modelled mean vector.
        factor: Low-rank covariance factor with observation rows.
        diagonal_variance: Positive independent variance for each observation.

    Returns:
        Scalar Gaussian log density evaluated through the Woodbury identity.
    """
    whitening_scale = pt.reciprocal(pt.sqrt(diagonal_variance))
    whitened_factor = factor * whitening_scale[:, None]
    core = pt.eye(factor.shape[1], dtype=whitened_factor.dtype) + pt.dot(
        whitened_factor.T,
        whitened_factor,
    )
    return _whitened_low_rank_gaussian_logp(
        value,
        mean,
        whitened_factor,
        whitening_scale,
        pt.linalg.cholesky(core),
    )


def _whitened_low_rank_gaussian_logp(
    value: TensorVariable,
    mean: TensorVariable,
    whitened_factor: TensorVariable,
    whitening_scale: TensorVariable,
    core_cholesky: TensorVariable,
) -> TensorVariable:
    """Evaluate a low-rank-plus-diagonal Gaussian log density from its factors.

    The covariance is ``D + F F^T`` with ``whitening_scale = D^{-1/2}``,
    ``whitened_factor = D^{-1/2} F`` and ``core_cholesky`` the lower Cholesky
    factor of ``I + whitened_factor^T whitened_factor``.

    Args:
        value: Observation vector.
        mean: Modelled mean vector.
        whitened_factor: Low-rank factor scaled by ``whitening_scale`` per row.
        whitening_scale: Reciprocal independent standard deviation.
        core_cholesky: Lower Cholesky factor of the Woodbury core.

    Returns:
        Scalar Gaussian log density.
    """
    whitened_residual = (value - mean) * whitening_scale
    projected = pt.dot(whitened_factor.T, whitened_residual)
    latent_mode = pt.linalg.solve_triangular(
        core_cholesky.T,
        pt.linalg.solve_triangular(core_cholesky, projected, lower=True),
        lower=False,
    )
    # This augmented-residual form avoids subtracting two large, nearly equal
    # quadratic terms when the retained low-rank variance is large.
    conditional_residual = whitened_residual - pt.dot(whitened_factor, latent_mode)
    quadratic = pt.dot(conditional_residual, conditional_residual) + pt.dot(
        latent_mode,
        latent_mode,
    )
    logdet = floatX(2.0) * (
        pt.sum(pt.log(pt.diagonal(core_cholesky))) - pt.sum(pt.log(whitening_scale))
    )
    normalizing_constant = value.shape[0] * floatX(np.log(2.0 * np.pi))
    return -floatX(0.5) * (normalizing_constant + logdet + quadratic)


def _low_rank_gaussian_random(
    mean: np.ndarray,
    factor: np.ndarray,
    diagonal_variance: np.ndarray,
    rng: np.random.Generator | None = None,
    size: int | Sequence[int] | None = None,
) -> np.ndarray:
    """Draw from a low-rank-plus-diagonal Gaussian.

    Args:
        mean: Mean vector over observations.
        factor: Low-rank covariance factor with observation rows.
        diagonal_variance: Positive independent variance for each observation.
        rng: Optional NumPy random-number generator.
        size: Optional leading sample shape.

    Returns:
        Gaussian draws with the requested sample shape followed by the
        observation dimension.
    """
    rng = np.random.default_rng() if rng is None else rng
    sample_shape = () if size is None else (size,) if isinstance(size, int) else tuple(size)
    rank_noise = rng.normal(size=(*sample_shape, factor.shape[1]))
    diagonal_noise = rng.normal(size=(*sample_shape, mean.shape[-1]))
    correlated = np.einsum("...r,nr->...n", rank_noise, factor)
    return mean + correlated + np.sqrt(diagonal_variance) * diagonal_noise


def _whitened_low_rank_gaussian_random(
    mean: np.ndarray,
    whitened_factor: np.ndarray,
    whitening_scale: np.ndarray,
    core_cholesky: np.ndarray,
    rng: np.random.Generator | None = None,
    size: int | Sequence[int] | None = None,
) -> np.ndarray:
    """Draw from a low-rank-plus-diagonal Gaussian given by its whitened factors.

    The arguments match :func:`_whitened_low_rank_gaussian_logp`; the core
    Cholesky factor is not needed to draw.
    """
    return _low_rank_gaussian_random(
        mean,
        whitened_factor / whitening_scale[:, None],
        whitening_scale**-2,
        rng=rng,
        size=size,
    )


def _cholesky_gaussian_logp(
    value: TensorVariable,
    mean: TensorVariable,
    cholesky: TensorVariable,
) -> TensorVariable:
    """Evaluate a normalized Gaussian log density from a fixed covariance factor.

    Args:
        value: Observation vector.
        mean: Modelled mean vector.
        cholesky: Lower Cholesky factor of the covariance.

    Returns:
        Scalar Gaussian log density.
    """
    standardized = pt.linalg.solve_triangular(cholesky, value - mean, lower=True)
    logdet = floatX(2.0) * pt.sum(pt.log(pt.diagonal(cholesky)))
    normalizing_constant = value.shape[0] * floatX(np.log(2.0 * np.pi))
    return -floatX(0.5) * (normalizing_constant + logdet + pt.dot(standardized, standardized))


def _cholesky_gaussian_random(
    mean: np.ndarray,
    cholesky: np.ndarray,
    rng: np.random.Generator | None = None,
    size: int | Sequence[int] | None = None,
) -> np.ndarray:
    """Draw from a Gaussian given the lower Cholesky factor of its covariance.

    Args:
        mean: Mean vector over observations.
        cholesky: Lower Cholesky factor of the covariance.
        rng: Optional NumPy random-number generator.
        size: Optional leading sample shape.

    Returns:
        Gaussian draws with the requested sample shape followed by the
        observation dimension.
    """
    rng = np.random.default_rng() if rng is None else rng
    sample_shape = () if size is None else (size,) if isinstance(size, int) else tuple(size)
    noise = rng.normal(size=(*sample_shape, mean.shape[-1]))
    return mean + np.einsum("...m,nm->...n", noise, cholesky)


def add_factored_gaussian_observation_likelihood(
    *,
    observed: np.ndarray,
    mean: TensorVariable,
    independent_variance: xr.DataArray,
    aggregation_error: ObservationCovariance,
    output_dim: str,
) -> TensorVariable:
    """Add ``y`` for a fully fixed observation covariance, factored once.

    The covariance is the fixed dense or low-rank aggregation covariance plus
    ``diag(independent_variance)``. Because nothing in it is inferred, it is
    factored here in NumPy and only the factors are registered as model data,
    so no factorization runs when the log density or its gradient is
    evaluated. A dense covariance is passed as its lower Cholesky factor,
    ``observation_covariance_cholesky``. A low-rank covariance ``D + F F^T``
    is passed as ``observation_whitening_scale`` (``D^{-1/2}``),
    ``observation_whitened_factor`` (``D^{-1/2} F``) and
    ``observation_woodbury_cholesky``, the Cholesky factor of
    ``I + F^T D^{-1} F``.

    Args:
        observed: Observed concentration vector.
        mean: Completed forward-model concentration.
        independent_variance: Fixed observation-aligned variance independent
            of the aggregation error. It is materialized here.
        aggregation_error: Validated dense or low-rank fixed aggregation
            covariance.
        output_dim: Named observation dimension for the PyMC variable.

    Returns:
        Observed PyMC variable named ``y``.

    Raises:
        ValueError: If a dense total covariance is not positive definite.
    """
    variance = independent_variance.transpose(output_dim).compute()
    variance_values = np.asarray(variance.values, dtype=np.float64)
    if aggregation_error.mode == "dense":
        assert aggregation_error.covariance is not None
        covariance = aggregation_error.covariance.transpose(output_dim, ...).compute()
        total = np.asarray(covariance.values, dtype=np.float64) + np.diag(variance_values)
        try:
            cholesky = np.linalg.cholesky(total)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "The fixed observation covariance (aggregation covariance plus reported "
                "error variance) is not positive definite."
            ) from error
        registered_cholesky = add_model_data(
            covariance.copy(data=floatX(cholesky)),
            "observation_covariance_cholesky",
        )
        return cast(
            TensorVariable,
            pm.CustomDist(
                "y",
                mean,
                registered_cholesky,
                logp=_cholesky_gaussian_logp,
                random=_cholesky_gaussian_random,
                signature="(n),(n,n)->(n)",
                observed=observed,
                dims=output_dim,
            ),
        )

    assert aggregation_error.factor is not None
    assert aggregation_error.diagonal_variance is not None
    factor = aggregation_error.factor.transpose(output_dim, ...).compute()
    diagonal = aggregation_error.diagonal_variance.transpose(output_dim).compute()
    whitening_scale = 1.0 / np.sqrt(np.asarray(diagonal.values, dtype=np.float64) + variance_values)
    whitened_factor = np.asarray(factor.values, dtype=np.float64) * whitening_scale[:, None]
    core_cholesky = np.linalg.cholesky(np.eye(factor.shape[1]) + whitened_factor.T @ whitened_factor)
    rank_dim = str(factor.dims[1])
    core_dims = (rank_dim, f"{rank_dim}_cov")
    core_coords = (
        {dim: factor.coords[rank_dim].values for dim in core_dims} if rank_dim in factor.coords else {}
    )
    registered_scale = add_model_data(
        variance.copy(data=floatX(whitening_scale)),
        "observation_whitening_scale",
    )
    registered_factor = add_model_data(
        factor.copy(data=floatX(whitened_factor)),
        "observation_whitened_factor",
    )
    registered_core = add_model_data(
        xr.DataArray(
            floatX(core_cholesky),
            dims=core_dims,
            coords=core_coords,
        ),
        "observation_woodbury_cholesky",
    )
    return cast(
        TensorVariable,
        pm.CustomDist(
            "y",
            mean,
            registered_factor,
            registered_scale,
            registered_core,
            logp=_whitened_low_rank_gaussian_logp,
            random=_whitened_low_rank_gaussian_random,
            signature="(n),(n,r),(n),(r,r)->(n)",
            observed=observed,
            dims=output_dim,
        ),
    )


def add_gaussian_observation_likelihood(
    *,
    observed: TensorVariable,
    mean: TensorVariable,
    independent_variance: TensorVariable,
    aggregation_error: RegisteredAggregationError,
    output_dim: str,
) -> TensorVariable:
    """Add the canonical Gaussian observation variable ``y``.

    Args:
        observed: Observed concentration vector.
        mean: Completed forward-model concentration.
        independent_variance: Observation-aligned variance independent of the
            fixed aggregation error.
        aggregation_error: Selected dense or low-rank fixed
            aggregation covariance.
        output_dim: Named observation dimension for the PyMC variable.

    Returns:
        Observed PyMC variable named ``y``.
    """
    if aggregation_error.mode == "none":
        return cast(
            TensorVariable,
            pm.Normal("y", mu=mean, sigma=pt.sqrt(independent_variance), observed=observed, dims=output_dim),
        )

    if aggregation_error.mode == "dense":
        assert aggregation_error.covariance is not None
        return cast(
            TensorVariable,
            pm.MvNormal(
                "y",
                mu=mean,
                cov=aggregation_error.covariance + pt.diag(independent_variance),
                observed=observed,
                dims=output_dim,
            ),
        )

    assert aggregation_error.factor is not None
    assert aggregation_error.diagonal_variance is not None
    diagonal = independent_variance + aggregation_error.diagonal_variance
    return cast(
        TensorVariable,
        pm.CustomDist(
            "y",
            mean,
            aggregation_error.factor,
            diagonal,
            logp=_low_rank_gaussian_logp,
            random=_low_rank_gaussian_random,
            signature="(n),(n,r),(n)->(n)",
            observed=observed,
            dims=output_dim,
        ),
    )
