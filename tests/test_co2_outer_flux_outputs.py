"""Joint-Gaussian oracle for the ordinary CO2 outer flux products."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from examples.co2_handoffs import synthetic_inputs
from openghg_inversions.models.outer_flux import _OUTER_RANK
from openghg_inversions.postprocessing.co2_flux_outputs import _summarize_conditioned
from openghg_inversions.postprocessing.outer_flux import _OuterFluxConditioning
from openghg_inversions.postprocessing.unresolved_functionals import ObservationCovarianceSolve
from openghg_inversions.rhime.co2.co2_affine_output import BoundCo2AffineFluxMap


@pytest.mark.parametrize("cross", [0.0, 0.12], ids=["independent", "correlated"])
def test_outer_flux_moments_match_joint_gaussian(tmp_path, cross):
    """Check prior and posterior cell moments and a joint signed source total."""
    _, _, prepared, artifact, _ = synthetic_inputs(tmp_path)
    mean = prepared.inv_inputs.alpha_prior_mean.reset_coords(drop=True)
    region = mean.region
    bound = BoundCo2AffineFluxMap(artifact, mean)
    covariance = np.array([[0.5, cross], [cross, 0.35]])
    h = np.array([[0.7, 0.5], [-0.2, 0.8]])
    noise = np.array([[0.3, 0.04], [0.04, 0.15]])
    observation = np.array([1.5, 0.3])
    obs_cov = noise + h @ covariance @ h.T
    cross_obs = covariance @ h.T
    posterior_mean = mean.values + cross_obs @ np.linalg.solve(obs_cov, observation - h @ mean.values)
    posterior_cov = covariance - cross_obs @ np.linalg.solve(obs_cov, cross_obs.T)
    gain = cross / covariance[0, 0]
    outer_std = np.sqrt(covariance[1, 1] - gain * cross)
    outer_factor = h[:, 1:] * outer_std
    fit_cov = noise + outer_factor @ outer_factor.T

    def state_draws(location, variance):
        inner = location + np.sqrt(variance) * np.array([-1, 1])
        return xr.DataArray(
            np.stack((inner, np.full(2, mean.values[1])), axis=-1)[None],
            dims=("chain", "draw", "region"), coords={"chain": [4], "draw": [7, 9], "region": region},
            attrs={"units": "1"},
        )

    prior = state_draws(mean.values[0], covariance[0, 0])
    posterior = state_draws(posterior_mean[0], posterior_cov[0, 0])
    baseline = np.stack([
        posterior.values[0, :, 0],
        mean.values[1] + gain * (posterior.values[0, :, 0] - mean.values[0]),
    ], axis=-1)
    obs_index = pd.Index(["station-a", "station-b"], name="nmeasure")
    residual = xr.DataArray(
        (observation - baseline @ h.T)[None],
        dims=("chain", "draw", "nmeasure"),
        coords={"chain": posterior.chain, "draw": posterior.draw, "nmeasure": obs_index},
    )
    outer = _OuterFluxConditioning(
        held=mean.copy(data=[False, True]), mean=mean,
        regression=xr.DataArray(
            [[0.0, 0.0], [gain, 0.0]], dims=("region", "outer_conditioning_state"),
            coords={"region": region, "outer_conditioning_state": [0, 1]},
        ),
        factor=xr.DataArray(
            [[0.0], [outer_std]], dims=("region", _OUTER_RANK), coords={"region": region, _OUTER_RANK: [0]},
        ),
        observation_factor=xr.DataArray(
            outer_factor, dims=("nmeasure", _OUTER_RANK), coords={"nmeasure": obs_index, _OUTER_RANK: [0]},
        ),
        residual=residual,
        solve=ObservationCovarianceSolve(obs_index, lambda rhs, *_: np.linalg.solve(fit_cov, rhs), False, "oracle"),
    )
    response = xr.DataArray(
        [[[2.0, 1.0], [1.0, 3.0]], [[0.0, -0.8], [-2.0, -1.0]]],
        dims=("source", "cell", "region"), coords={"source": ["emissions", "uptake"], "region": region},
    ).chunk({"cell": 1})
    reference = xr.zeros_like(response.isel(region=0, drop=True))
    draws = {
        "prior": outer.draws(prior, posterior=False, seed=0),
        "posterior": outer.draws(posterior, posterior=True, seed=1),
    }
    summary = _summarize_conditioned(
        reference, response, bound, outer, draws, prefix="flux", source_dim="source",
        source_to_sector={"emissions": "net", "uptake": "net"},
    ).compute()
    for group, location, cov in (
        ("prior", mean.values, covariance), ("posterior", posterior_mean, posterior_cov),
    ):
        for prefix, weights in (("flux", response.values), ("flux_total", response.values.sum(axis=0))):
            np.testing.assert_allclose(summary[f"{prefix}_{group}_mean"], weights @ (location - mean.values), atol=1e-12)
            expected_variance = np.einsum("...i,ij,...j->...", weights, cov, weights)
            np.testing.assert_allclose(summary[f"{prefix}_{group}_stdev"] ** 2, expected_variance)
        for stat in ("mean", "stdev", "quantile"):
            np.testing.assert_allclose(summary[f"flux_net_{group}_{stat}"], summary[f"flux_total_{group}_{stat}"])
    xr.testing.assert_identical(draws["posterior"].realised.isel(region=0), posterior.isel(region=0))
