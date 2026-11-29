"""Temporal aggregation error for monthly CO2 preparation."""

import numpy as np
import pandas as pd
import xarray as xr

from openghg_inversions.native_covariance import SeparableExponentialCovariance
from openghg_inversions.rhime.co2.temporal_aggregation import (
    _hourly_gram,
    _unblocked_spatial_correlations,
    temporal_aggregation_covariance,
)


def test_temporal_covariance_matches_mass_conserving_native_contrasts():
    """Check cross-site response and the calendar boundary against explicit hourly contrasts."""
    hours = pd.date_range("2019-12-01", "2020-02-01", freq="h", inclusive="left")
    times = pd.DatetimeIndex(["2020-01-01T00", "2020-01-01T01"])
    rng = np.random.default_rng(427)
    flux = rng.normal(size=(len(hours), 1, 2)) * 1e-6
    fields = rng.uniform(size=(2, 1, 2, 2))
    # Reverse site/time label order and share the previous source hour across sites.
    labels = pd.MultiIndex.from_tuples([("B", times[1]), ("A", times[0])], names=("site", "time"))
    grid = {"lat": [0.0], "lon": [0.0, 1.0]}
    data = {}
    for row, (site, time) in enumerate(labels):
        data[site] = xr.Dataset(
            {"fp_temporal_aggregation": (("temporal_source", "time", "lat", "lon", "temporal_lag"),
                                         fields[row:row + 1][None])},
            coords={"temporal_source": ["a"], "temporal_lag_count": ("temporal_source", [2]),
                    "time": [time], "temporal_lag": [0, 1], **grid},
        ).chunk({"time": 1})
    fluxes = {"a": xr.Dataset(
        {"flux": (("time", "lat", "lon"), flux, {"units": "mol / m2 / s"})},
        coords={"time": hours, **grid},
    )}
    template = xr.DataArray(
        np.zeros((2, 2)), dims=("observation", "observation_col"),
        coords={
            **xr.Coordinates.from_pandas_multiindex(labels, "observation"),
            **xr.Coordinates.from_pandas_multiindex(labels.set_names(["site_col", "time_col"]), "observation_col"),
        },
        attrs={"units": "ppm^2"},
    )
    spatial = SeparableExponentialCovariance(fluxes["a"].lat, fluxes["a"].lon, sigma=0.4)
    got = temporal_aggregation_covariance(
        template=template, site_data=data, flux_data=fluxes, spatial=spatial, observation_units="ppm",
    )

    fp = np.zeros((len(hours), 2, 2))
    for row, (_, time) in enumerate(labels):
        for age in range(2):
            fp[hours.get_loc(time - pd.Timedelta(hours=age)), row] = fields[row, 0, :, age]
    spatial_dense = 0.4**2 * np.exp(-np.array([[0, 1], [1, 0]]) / 1.5)
    expected = np.zeros((2, 2))
    for month in (12, 1):
        selected = hours.month == month
        rms_ppm = np.sqrt((flux[selected, 0] ** 2).mean(axis=0)) * 1e6
        # Explicit covariance of independent hourly errors after removing monthly mass.
        n = selected.sum()
        contrast = (np.eye(n) - np.ones((n, n)) / n) @ fp[selected].reshape(n, -1)
        contrast = contrast.reshape(n, 2, 2) * rms_ppm
        np.testing.assert_allclose(contrast.sum(axis=0), 0, atol=1e-13)
        expected += np.einsum("hrc,cd,hsd->rs", contrast, spatial_dense, contrast)
    xr.testing.assert_allclose(got, template.copy(data=expected))


def test_hourly_gram_matches_full_spatial_action_after_cropping():
    """Check the two-axis Cholesky action when the occupied grid is offset."""
    rng = np.random.default_rng(671)
    h = np.zeros((4, 5, 6))
    h[:, 1:4, 2:5] = rng.normal(size=(4, 3, 3))
    response = xr.DataArray(
        h, dims=("row", "lat", "lon"), coords={"lat": [0, .2, .5, .75, 1], "lon": [0, .5, 1, 1.45, 2, 2.5]},
    )
    spatial = SeparableExponentialCovariance(response.lat, response.lon, sigma=0.3, correlation_length=3.0)
    correlations = _unblocked_spatial_correlations(spatial)
    assert correlations is not None
    expected = h.reshape(len(h), -1) @ spatial.apply(response).values.reshape(len(h), -1).T
    np.testing.assert_allclose(_hourly_gram(h, spatial, correlations), expected, rtol=1e-13)


def test_padded_lags_do_not_extend_short_source_months():
    """Only the long source spans December when fields share a padded lag axis."""
    when = pd.Timestamp("2020-01-01T02")
    grid = {"lat": [0.0], "lon": [0.0]}
    labels = pd.MultiIndex.from_tuples([("A", when)], names=("site", "time"))
    template = xr.DataArray(
        [[0.0]], dims=("observation", "observation_col"),
        coords={
            **xr.Coordinates.from_pandas_multiindex(labels, "observation"),
            **xr.Coordinates.from_pandas_multiindex(labels.set_names(["site_col", "time_col"]), "observation_col"),
        },
        attrs={"units": "ppm^2"},
    )
    site = xr.Dataset(
        {"fp_temporal_aggregation": (("temporal_source", "time", "lat", "lon", "temporal_lag"), np.ones((2, 1, 1, 1, 5)))},
        coords={"temporal_source": ["short", "long"], "temporal_lag_count": ("temporal_source", [2, 5]),
                "time": [when], "temporal_lag": np.arange(5), **grid},
    )
    flux = {}
    for source, start in (("short", "2020-01-01"), ("long", "2019-12-01")):
        time = pd.date_range(start, "2020-02-01", freq="h", inclusive="left")
        flux[source] = xr.Dataset(
            {"flux": (("time", "lat", "lon"), np.full((len(time), 1, 1), 1e-6), {"units": "mol m-2 s-1"})},
            coords={"time": time, **grid},
        )
    spatial = SeparableExponentialCovariance(site.lat, site.lon)
    got = temporal_aggregation_covariance(
        template=template, site_data={"A": site}, flux_data=flux, spatial=spatial, observation_units="ppm",
    )
    hours_per_month = 31 * 24
    expected = 7 - (2**2 + 3**2 + 2**2) / hours_per_month
    np.testing.assert_allclose(got.item(), expected)
