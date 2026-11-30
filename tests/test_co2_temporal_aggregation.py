"""Temporal aggregation error for monthly CO2 preparation."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openghg_inversions.native_covariance import (
    ClassMixedExponentialCovariance,
    GeodesicExponentialKernel,
    SeparableExponentialCovariance,
)
from openghg_inversions.rhime.co2 import temporal_aggregation
from openghg_inversions.rhime.co2.temporal_aggregation import (
    _hourly_gram,
    _unblocked_spatial_correlations,
    temporal_aggregation_covariance,
)


@pytest.mark.parametrize(
    "grid",
    [
        {"lat": [0.0], "lon": [0.0, 1.0]},
        {"lat": [0.0], "lon": [0.0, 2.0, 1.0]},
        {"lat": [0.0, 2.0, 1.0], "lon": [0.0]},
    ],
    ids=["ascending", "permuted-longitude", "permuted-latitude"],
)
def test_temporal_covariance_matches_mass_conserving_native_contrasts(grid, monkeypatch, capsys):
    """Check cross-site response and the calendar boundary against explicit hourly contrasts."""
    hours = pd.date_range("2019-12-01", "2020-02-01", freq="h", inclusive="left")
    times = pd.DatetimeIndex(["2020-01-01T00", "2020-01-01T01"])
    rng = np.random.default_rng(427)
    shape = (len(grid["lat"]), len(grid["lon"]))
    ncell = np.prod(shape)
    flux = rng.normal(size=(len(hours), *shape)) * 1e-6
    other_flux = rng.normal(size=flux.shape) * 1e-6
    fields = rng.uniform(size=(2, *shape, 2))
    # Reverse site/time label order and share the previous source hour across sites.
    labels = pd.MultiIndex.from_tuples([("B", times[1]), ("A", times[0])], names=("site", "time"))
    data = {}
    for row, (site, time) in enumerate(labels):
        data[site] = xr.Dataset(
            {"fp_temporal_aggregation": (("temporal_footprint", "time", "lat", "lon", "temporal_lag"),
                                         fields[row:row + 1][None])},
            coords={"temporal_source": ["a", "b"], "temporal_source_footprint": ("temporal_source", [0, 0]),
                    "temporal_lag_count": ("temporal_footprint", [2]), "time": [time], "temporal_lag": [0, 1], **grid},
        ).chunk({"time": 1})
    fluxes = {
        source: xr.Dataset(
            {"flux": (("time", "lat", "lon"), values, {"units": "mol / m2 / s"})},
            coords={"time": hours, **grid},
        )
        for source, values in {"a": flux, "b": other_flux}.items()
    }
    template = xr.DataArray(
        np.zeros((2, 2)), dims=("observation", "observation_col"),
        coords={
            **xr.Coordinates.from_pandas_multiindex(labels, "observation"),
            **xr.Coordinates.from_pandas_multiindex(labels.set_names(["site_col", "time_col"]), "observation_col"),
        },
        attrs={"units": "ppm^2"},
    )
    spatial = SeparableExponentialCovariance(fluxes["a"].lat, fluxes["a"].lon, sigma=0.4)
    footprint_reads = []
    read = temporal_aggregation._read_footprint_block

    def record_read(field, releases):
        footprint_reads.append(pd.Timestamp(field.time.values[releases[0]]))
        return read(field, releases)

    monkeypatch.setattr(temporal_aggregation, "_read_footprint_block", record_read)
    got = temporal_aggregation_covariance(
        template=template, site_data=data, flux_data=fluxes, spatial={"a": spatial, "b": spatial},
        observation_units="ppm",
    )
    assert sorted(footprint_reads) == [times[0], times[0], times[1]]
    timings = capsys.readouterr().out
    assert timings.count("TIMING co2.temporal.footprint_read ") == 2
    assert timings.count("TIMING co2.temporal.hourly_covariance ") == 2

    fp = np.zeros((len(hours), 2, ncell))
    for row, (_, time) in enumerate(labels):
        for age in range(2):
            fp[hours.get_loc(time - pd.Timedelta(hours=age)), row] = fields[row, :, :, age].ravel()
    impulses = xr.DataArray(np.eye(ncell).reshape(ncell, *shape), dims=("cell", "lat", "lon"), coords=grid)
    spatial_dense = spatial.apply(impulses).values.reshape(ncell, ncell)
    expected = np.zeros((2, 2))
    for month in (12, 1):
        selected = hours.month == month
        # Explicit covariance of independent hourly errors after removing monthly mass.
        n = selected.sum()
        contrast = (np.eye(n) - np.ones((n, n)) / n) @ fp[selected].reshape(n, -1)
        for reference_flux in (flux, other_flux):
            rms_ppm = np.sqrt((reference_flux[selected] ** 2).mean(axis=0)).ravel() * 1e6
            scaled = contrast.reshape(n, 2, ncell) * rms_ppm
            np.testing.assert_allclose(scaled.sum(axis=0), 0, atol=1e-13)
            expected += np.einsum("hrc,cd,hsd->rs", scaled, spatial_dense, scaled)
    xr.testing.assert_allclose(got, template.copy(data=expected))


@pytest.mark.parametrize("descending", [False, True])
def test_hourly_gram_matches_full_spatial_action_after_cropping(descending):
    """Check the two-axis Cholesky action when the occupied grid is offset."""
    rng = np.random.default_rng(671)
    h = np.zeros((4, 5, 6))
    h[:, 1:4, 2:5] = rng.normal(size=(4, 3, 3))
    response = xr.DataArray(
        h, dims=("row", "lat", "lon"), coords={"lat": [0, .2, .5, .75, 1], "lon": [0, .5, 1, 1.45, 2, 2.5]},
    )
    if descending:
        response = response.isel(lat=slice(None, None, -1), lon=slice(None, None, -1))
        h = response.values
    spatial = SeparableExponentialCovariance(response.lat, response.lon, sigma=0.3, correlation_length=3.0)
    correlations = _unblocked_spatial_correlations(spatial)
    assert correlations is not None
    expected = h.reshape(len(h), -1) @ spatial.apply(response).values.reshape(len(h), -1).T
    np.testing.assert_allclose(_hourly_gram(h, spatial, correlations), expected, rtol=1e-13)


@pytest.mark.parametrize("invalid_hourly_value", [False, True])
def test_padded_lags_do_not_extend_short_source_months(invalid_hourly_value):
    """Ignore padding beyond the valid lag count and reject nonfinite retained values."""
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
    values = np.ones((2, 1, 1, 1, 5))
    values[0, ..., 2:] = 0.0
    if invalid_hourly_value:
        values[1, ..., 3] = np.nan
    site = xr.Dataset(
        {"fp_temporal_aggregation": (("temporal_footprint", "time", "lat", "lon", "temporal_lag"), values)},
        coords={"temporal_source": ["short", "long"], "temporal_source_footprint": ("temporal_source", [0, 1]),
                "temporal_lag_count": ("temporal_footprint", [2, 5]),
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
    args = dict(
        template=template, site_data={"A": site}, flux_data=flux, spatial={"short": spatial, "long": spatial},
        observation_units="ppm",
    )
    if invalid_hourly_value:
        with pytest.raises(ValueError, match="Temporal footprint response must be finite"):
            temporal_aggregation_covariance(**args)
        return
    got = temporal_aggregation_covariance(**args)
    hours_per_month = 31 * 24
    expected = 7 - (2**2 + 3**2 + 2**2) / hours_per_month
    np.testing.assert_allclose(got.item(), expected)


def test_each_source_innovation_uses_its_own_kernel():
    """Separable and class-mixed geodesic sources each contribute through their own native kernel."""
    grid = {"lat": [50.0, 51.0], "lon": [-1.0, 0.0, 1.0]}
    shape = (2, 3)
    hours = pd.date_range("2020-01-01", "2020-02-01", freq="h", inclusive="left")
    times = pd.DatetimeIndex(["2020-01-10T05", "2020-01-10T06"])
    rng = np.random.default_rng(1091)
    fields = rng.uniform(size=(1, 2, *shape, 2))
    site = xr.Dataset(
        {"fp_temporal_aggregation": (("temporal_footprint", "time", "lat", "lon", "temporal_lag"), fields)},
        coords={"temporal_source": ["ff", "bio"], "temporal_source_footprint": ("temporal_source", [0, 0]),
                "temporal_lag_count": ("temporal_footprint", [2]), "time": times, "temporal_lag": [0, 1], **grid},
    )
    reference = {source: rng.normal(size=(len(hours), *shape)) * 1e-6 for source in ("ff", "bio")}
    fluxes = {
        source: xr.Dataset({"flux": (("time", "lat", "lon"), values, {"units": "mol / m2 / s"})},
                           coords={"time": hours, **grid})
        for source, values in reference.items()
    }
    labels = pd.MultiIndex.from_arrays([["A", "A"], times], names=("site", "time"))
    template = xr.DataArray(
        np.zeros((2, 2)), dims=("observation", "observation_col"),
        coords={
            **xr.Coordinates.from_pandas_multiindex(labels, "observation"),
            **xr.Coordinates.from_pandas_multiindex(labels.set_names(["site_col", "time_col"]), "observation_col"),
        },
        attrs={"units": "ppm^2"},
    )
    latitude, longitude = site.lat, site.lon
    classes = xr.DataArray([[1, 1, 2], [1, 2, 2]], dims=("lat", "lon"), coords=grid)
    spatial = {
        "bio": SeparableExponentialCovariance(latitude, longitude, sigma=0.4, correlation_length=2.0),
        "ff": ClassMixedExponentialCovariance(
            latitude, longitude, class_labels=classes, class_kernels={1: GeodesicExponentialKernel(150.0)},
            sigma=0.3, correlation_length=1.0,
        ),
    }
    got = temporal_aggregation_covariance(
        template=template, site_data={"A": site}, flux_data=fluxes, spatial=spatial, observation_units="ppm",
    )

    ncell = int(np.prod(shape))
    fp = np.zeros((len(hours), 2, ncell))
    for row, time in enumerate(times):
        for age in range(2):
            fp[hours.get_loc(time - pd.Timedelta(hours=age)), row] = fields[0, row, :, :, age].ravel()
    contrast = fp - fp.mean(axis=0)
    impulses = xr.DataArray(np.eye(ncell).reshape(ncell, *shape), dims=("cell", "lat", "lon"), coords=grid)
    expected = np.zeros((2, 2))
    for source, kernel in spatial.items():
        dense = kernel.apply(impulses).values.reshape(ncell, ncell)
        rms_ppm = np.sqrt((reference[source] ** 2).mean(axis=0)).ravel() * 1e6
        scaled = contrast * rms_ppm
        expected += np.einsum("hrc,cd,hsd->rs", scaled, dense, scaled)
    xr.testing.assert_allclose(got, template.copy(data=expected))
