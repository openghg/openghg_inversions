"""Gaussian reconstruction of the outer states integrated out of a CO2 fit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr

from openghg_inversions.models.outer_flux import _OUTER_RANK
from .unresolved_functionals import ObservationCovarianceSolve, _covariance_root, _gaussian_update

_SAMPLE_DIMS = ("chain", "draw")


@dataclass(frozen=True)
class _OuterFluxConditioning:
    """Fitted state moments, observation factor and per-draw likelihood solve."""

    held: xr.DataArray
    mean: xr.DataArray
    regression: xr.DataArray
    factor: xr.DataArray
    observation_factor: xr.DataArray
    residual: xr.DataArray
    solve: ObservationCovarianceSolve

    def conditional_mean(self, state: xr.DataArray) -> xr.DataArray:
        """Restore the fitted prior predictor on held rows of an existing state draw."""
        dim = self.mean.dims[0]
        column = self.regression.dims[1]
        state, _ = xr.align(state, self.mean, join="exact", copy=False)
        delta = (state.astype("float64") - self.mean).transpose(*_SAMPLE_DIMS, dim)
        other = xr.DataArray(
            delta.data, dims=(*_SAMPLE_DIMS, column),
            coords={**{name: delta[name] for name in _SAMPLE_DIMS}, column: self.regression[column]},
        )
        outer_mean = self.mean + xr.dot(self.regression, other, dim=column)
        return xr.where(self.held, outer_mean, state).transpose(*state.dims).assign_attrs(state.attrs)

    def draws(self, state: xr.DataArray, *, posterior: bool, seed: int) -> _OuterFluxDraws:
        """Draw shared outer innovations and average their conditional covariance."""
        mean = self.conditional_mean(state)
        factor = self.observation_factor.to_numpy().astype("float64")
        rank = factor.shape[1]
        identity = np.eye(rank)
        chains, draws = (mean.sizes[name] for name in _SAMPLE_DIMS)
        sample = np.random.default_rng(seed).standard_normal((chains, draws, rank))
        shift = np.zeros_like(sample)
        average = identity
        if posterior and rank:
            residual, _ = xr.align(self.residual, mean, join="exact", copy=False)
            residual_values = residual.transpose(*_SAMPLE_DIMS, "nmeasure").to_numpy()
            average = np.zeros_like(identity)
            root = None
            covariance = identity
            for i, chain in enumerate(mean.chain.values.tolist()):
                for j, draw in enumerate(mean.draw.values.tolist()):
                    need_covariance = root is None or self.solve.varies_by_draw
                    r = residual_values[i, j, :, None]
                    rhs = np.column_stack((r, factor)) if need_covariance else r
                    solution = self.solve.solve(rhs, chain, draw)
                    shift[i, j], updated = _gaussian_update(factor.T, solution, identity if need_covariance else None)
                    if updated is not None:
                        root, _ = _covariance_root(updated, 1.0, 1e-6, "fitted outer conditional covariance")
                        covariance = root @ root.T
                    assert root is not None
                    sample[i, j] = root @ sample[i, j]
                    average += covariance / (chains * draws)
        coords = {dim: mean[dim] for dim in _SAMPLE_DIMS}
        coords[_OUTER_RANK] = self.factor[_OUTER_RANK]
        correction = xr.DataArray(shift, dims=(*_SAMPLE_DIMS, _OUTER_RANK), coords=coords)
        innovation = correction.copy(data=sample)
        means = (mean + xr.dot(correction, self.factor, dim=_OUTER_RANK)).transpose(*mean.dims)
        realised = means + xr.dot(innovation, self.factor, dim=_OUTER_RANK)
        return _OuterFluxDraws(means.assign_attrs(state.attrs), realised.assign_attrs(state.attrs), average)


@dataclass(frozen=True)
class _OuterFluxDraws:
    """Conditional state means, shared samples and mean latent conditional covariance."""

    means: xr.DataArray
    realised: xr.DataArray
    covariance: np.ndarray
