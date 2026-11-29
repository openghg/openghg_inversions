"""Mass-conserving hourly flux uncertainty for monthly CO2 inversions."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
import xarray as xr
from openghg.util._units import cf_ureg
from numba import njit

from openghg_inversions._timing import timed
from openghg_inversions.array_ops import to_dense
from openghg_inversions.native_covariance import SeparableExponentialCovariance


def _monthly_rms(flux: xr.DataArray, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Read one day at a time to scale the stationary hourly errors."""
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    if not hours.isin(flux.indexes["time"]).all():
        raise ValueError(f"Temporal aggregation requires complete hourly flux for {start:%Y-%m}.")
    magnitude = np.zeros((flux.sizes["lat"], flux.sizes["lon"]))
    for day in range(0, len(hours), 24):
        values = np.asarray(to_dense(flux.sel(time=hours[day:day + 24]).transpose("time", "lat", "lon")))
        if not np.isfinite(values).all():
            raise ValueError(f"Temporal aggregation requires finite hourly flux for {start:%Y-%m}.")
        magnitude += np.einsum("tij,tij->ij", values, values, dtype=np.float64)
    return np.sqrt(magnitude / len(hours))


def _read_footprint_block(field: xr.DataArray, releases: np.ndarray) -> tuple[int, np.ndarray]:
    """Read a contiguous time/lat/lon/lag block including the release halo."""
    first = int(releases[0])
    with timed("co2.temporal.footprint_read"):
        block = field.isel(time=slice(first, int(releases[-1]) + 1))
        values = np.asarray(to_dense(block.transpose("time", "lat", "lon", "temporal_lag")))
    return first, values


def _add_gram(
    target: np.ndarray,
    rows: np.ndarray,
    response: np.ndarray,
    spatial: SeparableExponentialCovariance,
    weight: float = 1.0,
) -> None:
    """Accumulate H S H.T using bounded spatial covariance applications."""
    lat, lon = spatial.latitude, spatial.longitude
    flat = response.reshape(len(rows), -1)
    for start in range(0, len(rows), 32):
        block = slice(start, start + 32)
        rhs = xr.DataArray(response[block], dims=("row", "lat", "lon"), coords={"lat": lat, "lon": lon})
        applied = spatial.apply(rhs).values.reshape(len(rows[block]), -1)
        target[np.ix_(rows, rows[block])] += weight * (flat @ applied.T)


def _unblocked_spatial_correlations(
    spatial: SeparableExponentialCovariance,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return adjacent covariances on monotonic axes for the exponential factors."""
    if spatial.class_labels is not None:
        return None
    dy = np.diff(spatial.latitude.values.astype(float))
    dx = np.diff(spatial.longitude.values.astype(float))
    # Products of adjacent correlations equal the target correlation only along a monotonic axis.
    for steps in (dy, dx):
        if not (np.all(steps > 0) or np.all(steps < 0)):
            return None
    return (
        np.exp(-np.abs(dy) / spatial.latitude_correlation_length),
        np.exp(-np.abs(dx) / spatial.longitude_correlation_length),
    )


@njit(cache=True)
def _apply_exponential_factor(response: np.ndarray, rho_y: np.ndarray, rho_x: np.ndarray) -> None:
    """Right-multiply by the two exponential Cholesky factors in place."""
    ny, nx = response.shape[1:]
    y_weight = np.ones(ny)
    x_weight = np.ones(nx)
    y_weight[1:] = np.sqrt(1.0 - rho_y**2)
    x_weight[1:] = np.sqrt(1.0 - rho_x**2)
    for grid in response:
        for y in range(ny):
            for x in range(nx - 2, -1, -1):
                grid[y, x] += rho_x[x] * grid[y, x + 1]
        for y in range(ny - 2, -1, -1):
            for x in range(nx):
                grid[y, x] += rho_y[y] * grid[y + 1, x]
        for y in range(ny):
            for x in range(nx):
                grid[y, x] *= y_weight[y] * x_weight[x]


def _hourly_gram(
    response: np.ndarray,
    spatial: SeparableExponentialCovariance,
    correlations: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Form H S H.T via the separable square root of the occupied grid."""
    if not np.isfinite(response).all():
        raise ValueError("Temporal footprint response must be finite.")
    y, x = np.nonzero(np.any(response, axis=0))
    if not y.size:
        return np.zeros((len(response), len(response)))

    # The kernel of the cropped grid is exactly the corresponding submatrix.
    south, north, west, east = y.min(), y.max(), x.min(), x.max()
    cropped = response[:, south:north + 1, west:east + 1].copy(order="C")
    rho_y, rho_x = correlations
    _apply_exponential_factor(cropped, rho_y[south:north], rho_x[west:east])
    factor = cropped.reshape(len(cropped), -1)
    return spatial.sigma**2 * (factor @ factor.T)


def temporal_aggregation_covariance(
    *,
    template: xr.DataArray,
    site_data: Mapping[str, xr.Dataset],
    flux_data: Mapping[str, xr.Dataset],
    spatial: SeparableExponentialCovariance,
    observation_units: str,
) -> xr.DataArray:
    """Project mass-conserving hourly innovations into CO2 observation space.

    For each cell, source and emission month, raw innovations have fractional
    SD `spatial.sigma` relative to the month's RMS hourly reference flux.
    Sources and emission hours are independent before subtracting the
    calendar-month mean innovation in flux units. The resulting hourly
    perturbations sum to zero in each cell. For each source-month the
    covariance is the sum of the hourly Grams minus the Gram of the summed
    sensitivity divided by the number of hours in the entire month.

    Only the retained resolved footprint ages respond to hourly errors.
    The contraction gathers responses by absolute emission hour, with one day
    of footprint blocks plus the release halo and one month's summed responses
    in memory at a time.
    It does not form a native covariance matrix.

    Args:
        template: Coherent observation covariance whose indexed row and column
            axes carry the same (site, time) observation labels.
        site_data: Aligned site datasets with `fp_temporal_aggregation` from
            :func:`~openghg_inversions.inversion_data.prepare_surface_site`.
        flux_data: Reference flux datasets keyed by source with complete hourly
            records on the native grid for every contributing source month.
        spatial: Spatial covariance of the raw fractional innovations.
        observation_units: Numeric mole-fraction units of the prepared data.

    Returns:
        Dense observation covariance with the template's labels and units.

    Raises:
        ValueError: If the selected site footprints or hourly flux do not cover
            the observations, source months or native grid.
    """
    index = template.get_index(template.dims[0])
    if not isinstance(index, pd.MultiIndex) or set(index.names) != {"site", "time"}:
        raise ValueError("Temporal aggregation requires labelled (site, time) observations.")
    sites = index.get_level_values("site")
    times = pd.DatetimeIndex(index.get_level_values("time"))
    if not times.equals(times.floor("h")):
        raise ValueError("Temporal aggregation requires releases on UTC hour boundaries.")
    native_shape = (spatial.latitude.size, spatial.longitude.size)
    correlations = _unblocked_spatial_correlations(spatial)

    footprints = {}
    for site in sites.unique():
        dataset = site_data[site]
        if "fp_temporal_aggregation" not in dataset:
            raise ValueError(f"Site {site!r} has no hourly operands. Acquire with retain_temporal_footprints=True.")
        rows = np.flatnonzero(sites == site)
        field = dataset.fp_temporal_aggregation.sel(time=times[rows])
        xr.align(field, spatial.latitude, spatial.longitude, join="exact", copy=False)
        hours = times[rows].to_numpy(dtype="datetime64[h]")[:, None]
        emission = hours - field.temporal_lag.values.astype("timedelta64[h]")
        footprints[site] = (rows, field, emission)

    output = np.zeros(template.shape)
    sources = sorted({source for _, field, _ in footprints.values() for source in field.temporal_source.values})
    for source in sources:
        flux = flux_data[source].flux
        xr.align(flux, spatial.latitude, spatial.longitude, join="exact", copy=False)
        site_fields = []
        for rows, field, hours in footprints.values():
            if source in field.temporal_source.values:
                count = int(field.temporal_lag_count.sel(temporal_source=source))
                site_fields.append((
                    rows,
                    field.sel(temporal_source=source, drop=True).isel(temporal_lag=slice(count)),
                    hours[:, :count],
                ))
        months = np.unique(np.concatenate([hours.ravel().astype("datetime64[M]") for _, _, hours in site_fields]))
        units = cf_ureg.Quantity(1, flux.attrs["units"]) * cf_ureg.Quantity(1, "s m2 / mol")
        conversion = units.to(observation_units).magnitude
        for month in months:
            start = pd.Timestamp(month)
            end = start + pd.offsets.MonthBegin()
            with timed("co2.temporal.monthly_flux_rms", source=source, month=str(month)):
                monthly_scale = conversion * _monthly_rms(flux, start, end)
            selected = [
                (rows, field, hours, hours.astype("datetime64[M]") == month)
                for rows, field, hours in site_fields
            ]
            month_rows = np.sort(np.concatenate([rows[mask.any(axis=1)] for rows, _, _, mask in selected]))
            monthly_response = np.zeros((len(month_rows), *native_shape))
            for day in pd.date_range(start, end, freq="D", inclusive="left"):
                day_start = day.to_datetime64().astype("datetime64[h]")
                day_end = day_start + np.timedelta64(24, "h")
                products = []
                for rows, field, hours, mask in selected:
                    releases, lags = np.nonzero(mask & (hours >= day_start) & (hours < day_end))
                    if not len(releases):
                        continue
                    first, values = _read_footprint_block(field, releases)
                    products.append((rows[releases], hours[releases, lags], releases - first, lags, values))
                with timed("co2.temporal.hourly_covariance"):
                    for hour in np.arange(day_start, day_end, dtype="datetime64[h]"):
                        row_parts, response_parts = [], []
                        for rows, stamp, releases, lags, values in products:
                            matched = stamp == hour
                            if matched.any():
                                row_parts.append(rows[matched])
                                response_parts.append(values[releases[matched], :, :, lags[matched]])
                        if not row_parts:
                            continue
                        hourly_rows = np.concatenate(row_parts)
                        response = np.concatenate(response_parts) * monthly_scale
                        np.nan_to_num(response, copy=False, nan=0, posinf=np.inf, neginf=-np.inf)
                        if correlations is None:
                            _add_gram(output, hourly_rows, response, spatial)
                        else:
                            output[np.ix_(hourly_rows, hourly_rows)] += _hourly_gram(response, spatial, correlations)
                        monthly_response[np.searchsorted(month_rows, hourly_rows)] += response
            with timed("co2.temporal.monthly_covariance", source=source, month=str(month)):
                _add_gram(output, month_rows, monthly_response, spatial, weight=-1 / ((end - start) / pd.Timedelta("1h")))
    return template.copy(data=(output + output.T) * 0.5)
