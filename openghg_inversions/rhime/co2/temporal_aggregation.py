"""Mass-conserving hourly flux uncertainty for monthly surface inversions."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from numba import njit
from openghg.util import cf_ureg

from openghg_inversions._timing import log_timing, timed, timer_seconds, timer_start
from openghg_inversions.array_ops import to_dense
from openghg_inversions.native_covariance import SeparableExponentialCovariance
from openghg_inversions.source_covariance import SourceSpatialCovariance


@dataclass(frozen=True)
class TemporalChannel:
    """One channel's retained rows and borrowed hourly transport.

    Attributes:
        observations: Rows with a unique (site, time) index, in joint row order.
        site_data: Site datasets containing retained hourly footprints.
        units: Numerical mole-fraction unit for these rows.
    """

    observations: xr.DataArray
    site_data: Mapping[str, xr.Dataset]
    units: str


@dataclass(frozen=True)
class TemporalSource:
    """Hourly reference inventory and its signed loadings into channels.

    Attributes:
        flux: Reference flux on the native grid for complete emission months.
        channels: Channel name to (local footprint source, signed flux loading).
            The loading is constant in time and space, in tracer flux units
            per reference flux unit. Omitted channels have zero response.
    """

    flux: xr.DataArray
    channels: Mapping[str, tuple[str, float]]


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
    block = field.isel(time=slice(first, int(releases[-1]) + 1))
    values = np.asarray(to_dense(block.transpose("time", "lat", "lon", "temporal_lag")))
    return first, values


def _add_gram(
    target: np.ndarray,
    rows: np.ndarray,
    response: np.ndarray,
    spatial: SourceSpatialCovariance,
    scale: np.ndarray,
    loadings: np.ndarray,
    weight: float = 1.0,
) -> None:
    """Accumulate the spatial Gram with source scales applied in blocks.

    Class-blocked and geodesic kernels apply through their own cached factors,
    so no native matrix is formed beyond those the kernel already holds.
    """
    lat, lon = spatial.latitude, spatial.longitude
    flat = response.reshape(len(rows), -1)
    for start in range(0, len(rows), 32):
        block = slice(start, start + 32)
        rhs = xr.DataArray(response[block] * scale, dims=("row", "lat", "lon"), coords={"lat": lat, "lon": lon})
        applied = spatial.apply(rhs).values
        applied *= scale
        gram = flat @ applied.reshape(len(rows[block]), -1).T
        gram *= loadings[:, None]
        gram *= loadings[None, block]
        target[np.ix_(rows, rows[block])] += weight * gram


def _unblocked_spatial_correlations(
    spatial: SourceSpatialCovariance,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return adjacent covariances on monotonic axes for the exponential factors."""
    if not isinstance(spatial, SeparableExponentialCovariance) or spatial.class_labels is not None:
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
    spatial: SourceSpatialCovariance,
    correlations: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Form H S H.T via the separable square root of the occupied grid."""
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
    spatial: Mapping[str, SourceSpatialCovariance],
    observation_units: str,
) -> xr.DataArray:
    """Project mass-conserving hourly innovations into CO2 observation space.

    For each cell, source and emission month, raw innovations of source `s`
    have spatial covariance `spatial[s]`, whose marginal SD is fractional
    relative to the month's RMS hourly reference flux of that source.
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
        spatial: Spatial covariance of the raw fractional innovations of each
            source, keyed by source on one native grid. Separable kernels
            without class labels use a cropped Cholesky contraction; class-
            blocked and geodesic kernels apply their cached factors.
        observation_units: Numeric mole-fraction units of the prepared data.

    Returns:
        Dense observation covariance with the template's labels and units.

    Raises:
        ValueError: If the selected site footprints or hourly flux are nonfinite
            or do not cover the observations, source months or native grid,
            or a contributing source has no spatial covariance.
    """
    channels = {"co2": TemporalChannel(template, site_data, observation_units)}
    sources = {name: TemporalSource(data.flux, {"co2": (name, 1.0)}) for name, data in flux_data.items()}
    return project_temporal_covariance(template=template, channels=channels, sources=sources, spatial=spatial)


def project_temporal_covariance(
    *,
    template: xr.DataArray,
    channels: Mapping[str, TemporalChannel],
    sources: Mapping[str, TemporalSource],
    spatial: Mapping[str, SourceSpatialCovariance],
) -> xr.DataArray:
    """Project shared or tracer-specific hourly innovations into joint rows.

    The same source innovation drives each of its declared channels. Signed
    constant loadings commute with monthly mean removal, conserving tracer
    mass in each grid cell. Distinct sources have independent innovations.

    Args:
        template: Square output covariance in the supplied channel order.
        channels: Channel inputs in joint row order, each on its own site/time index.
        sources: Reference inventories and channel loadings, keyed by innovation source.
        spatial: Spatial covariance of each fractional source innovation.

    Returns:
        Dense covariance with the template's labels and units.

    Raises:
        ValueError: If labels, source maps, footprint or inventory coverage,
            or spatial kernels are incompatible.
    """
    if not spatial:
        raise ValueError("Temporal aggregation requires a spatial covariance for each source.")
    grid = next(iter(spatial.values()))
    latitude, longitude = grid.latitude, grid.longitude
    native_shape = (latitude.size, longitude.size)
    correlations = {source: _unblocked_spatial_correlations(kernel) for source, kernel in spatial.items()}

    footprints = []
    channel_rows = {}
    offset = 0
    for name, channel in channels.items():
        index = channel.observations.get_index(channel.observations.dims[0])
        if not isinstance(index, pd.MultiIndex) or set(index.names) != {"site", "time"} or not index.is_unique:
            raise ValueError("Temporal aggregation requires unique labelled (site, time) observations per channel.")
        sites = index.get_level_values("site")
        times = pd.DatetimeIndex(index.get_level_values("time"))
        if not times.equals(times.floor("h")):
            raise ValueError("Temporal aggregation requires releases on UTC hour boundaries.")
        local_sources = {source.channels[name][0]: key for key, source in sources.items() if name in source.channels}
        channel_rows[name] = slice(offset, offset + len(index))
        for site in sites.unique():
            dataset = channel.site_data[site]
            if "fp_temporal_aggregation" not in dataset:
                raise ValueError(f"{name} site {site!r} has no hourly operands. Acquire with retain_temporal_footprints=True.")
            rows = np.flatnonzero(sites == site)
            field = dataset.fp_temporal_aggregation.sel(time=times[rows])
            xr.align(field, latitude, longitude, join="exact", copy=False)
            hours = times[rows].to_numpy(dtype="datetime64[h]")[:, None]
            emission = hours - field.temporal_lag.values.astype("timedelta64[h]")
            positions = dataset.temporal_source_footprint.to_series()
            if missing := set(positions.index) - local_sources.keys():
                raise ValueError(f"{name} has unmapped hourly footprint sources {sorted(missing)!r}.")
            footprints.append((rows + offset, field, emission, {local_sources[key]: pos for key, pos in positions.items()}))
        offset += len(index)
    if template.shape != (offset, offset):
        raise ValueError("Temporal aggregation covariance shape must match the supplied channel rows.")

    # Sources with the same footprint at every site can share the release blocks.
    source_groups: dict[tuple[int | None, ...], list[str]] = {}
    for source in sorted({source for _, _, _, positions in footprints for source in positions}):
        signature = tuple(positions.get(source) for _, _, _, positions in footprints)
        source_groups.setdefault(signature, []).append(source)

    output = np.zeros(template.shape)
    for signature, group in source_groups.items():
        site_fields = []
        for (rows, field, hours, _), position in zip(footprints, signature, strict=True):
            if position is not None:
                field = field.isel(temporal_footprint=position)
                count = int(field.temporal_lag_count)
                site_fields.append((rows, field.isel(temporal_lag=slice(count)), hours[:, :count]))
        source_flux = {}
        for source in group:
            if source not in spatial:
                raise ValueError(f"Temporal aggregation has no spatial covariance for source {source!r}.")
            configured = sources[source]
            flux = configured.flux
            xr.align(flux, spatial[source].latitude, spatial[source].longitude, latitude, longitude,
                     join="exact", copy=False)
            units = cf_ureg.Quantity(1, flux.attrs["units"]) * cf_ureg.Quantity(1, "s m2 / mol")
            loadings = np.zeros(offset)
            for name, (_, loading) in configured.channels.items():
                if not np.isfinite(loading) or loading == 0:
                    raise ValueError(f"Temporal loading for {source!r}, {name!r} must be finite and nonzero.")
                loadings[channel_rows[name]] = loading * units.to(channels[name].units).magnitude
            source_flux[source] = (flux, loadings)

        months = np.unique(np.concatenate([hours.ravel().astype("datetime64[M]") for _, _, hours in site_fields]))
        for month in months:
            start = pd.Timestamp(month)
            end = start + pd.offsets.MonthBegin()
            monthly_scales = {}
            for source, (flux, _) in source_flux.items():
                with timed("co2.temporal.monthly_flux_rms", source=source, month=str(month)):
                    monthly_scales[source] = _monthly_rms(flux, start, end)

            selected = [
                (rows, field, hours, hours.astype("datetime64[M]") == month)
                for rows, field, hours in site_fields
            ]
            month_rows = np.sort(np.concatenate([rows[mask.any(axis=1)] for rows, _, _, mask in selected]))
            monthly_response = np.zeros((len(month_rows), *native_shape))
            read_seconds = hourly_seconds = 0.0
            for day in pd.date_range(start, end, freq="D", inclusive="left"):
                day_start = day.to_datetime64().astype("datetime64[h]")
                day_end = day_start + np.timedelta64(24, "h")
                products = []
                for rows, field, hours, mask in selected:
                    releases, lags = np.nonzero(mask & (hours >= day_start) & (hours < day_end))
                    if not len(releases):
                        continue
                    read_start = timer_start()
                    first, values = _read_footprint_block(field, releases)
                    read_seconds += timer_seconds(read_start)
                    products.append((rows[releases], hours[releases, lags], releases - first, lags, values))

                hourly_start = timer_start()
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
                    response = np.concatenate(response_parts)
                    if not np.isfinite(response).all():
                        raise ValueError("Temporal footprint response must be finite.")
                    for source, scale in monthly_scales.items():
                        factors = correlations[source]
                        loadings = source_flux[source][1][hourly_rows]
                        if factors is None:
                            _add_gram(output, hourly_rows, response, spatial[source], scale, loadings)
                        else:
                            gram = _hourly_gram(response * scale, spatial[source], factors)
                            output[np.ix_(hourly_rows, hourly_rows)] += gram * loadings[:, None] * loadings[None, :]
                    monthly_response[np.searchsorted(month_rows, hourly_rows)] += response
                hourly_seconds += timer_seconds(hourly_start)

            log_timing("co2.temporal.footprint_read", read_seconds, sources=group, month=str(month))
            log_timing("co2.temporal.hourly_covariance", hourly_seconds, sources=group, month=str(month))
            weight = -1 / ((end - start) / pd.Timedelta("1h"))
            for source, scale in monthly_scales.items():
                with timed("co2.temporal.monthly_covariance", source=source, month=str(month)):
                    _add_gram(
                        output, month_rows, monthly_response, spatial[source], scale,
                        source_flux[source][1][month_rows], weight,
                    )
    return template.copy(data=(output + output.T) * 0.5)
