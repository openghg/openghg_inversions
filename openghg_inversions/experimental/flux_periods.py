"""Prepare native-grid Verification Games sensitivities by UTC flux period.

The preparer works on borrowed footprint and flux arrays before receptor
aggregation or basis projection. The labelled output carries its schema version.
"""

from collections.abc import Iterator, Sequence
from numbers import Integral
from typing import Literal

import dask
import numpy as np
import pandas as pd
from pint.errors import PintError
from sparse import COO
import xarray as xr

from openghg_inversions.array_ops import to_dense
from openghg_inversions.inversion_data._units import cf_ureg


def _footprint_fields(footprint: xr.Dataset) -> xr.Dataset:
    """Normalise the two VG archive layouts to resolved and optional residual fields."""
    if "srr_time_resolved" in footprint:
        names = {"srr_time_resolved": "fp_time_resolved", "srr_residual": "fp_residual"}
        present = {name: new for name, new in names.items() if name in footprint}
        return footprint[list(present)].rename(
            {**present, "resolution": "H_back", "latitude": "lat", "longitude": "lon"}
        )
    if "fp_time_resolved" in footprint:
        fields = ["fp_time_resolved", "fp_residual"] if "fp_residual" in footprint else ["fp_time_resolved"]
        if "seed_weight" in footprint:
            fields.append("seed_weight")
        return footprint[fields]
    if "fp_HiTRes" in footprint:
        hourly = footprint.fp_HiTRes
        units = hourly.attrs.get("units")
        if not units and "fp" in footprint:
            units = footprint.fp.attrs.get("units")
        return xr.Dataset(
            {
                "fp_time_resolved": hourly.isel(H_back=slice(0, -1)).assign_attrs(units=units),
                "fp_residual": hourly.isel(H_back=-1, drop=True).assign_attrs(units=units),
            }
        )
    raise ValueError("Expected fp_time_resolved, srr_time_resolved or fp_HiTRes footprint fields.")


def _hours(time: xr.DataArray) -> np.ndarray:
    """Read UTC hourly interval starts as integer hours since the Unix epoch."""
    if str(time.attrs.get("label", "left")).lower() not in {"left", "start", "beginning"}:
        raise ValueError("Footprint and flux times must label interval starts.")
    index = time.to_index()
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Footprint and flux times require a datetime index.")
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    if index.hasnans or not index.equals(index.floor("h")):
        raise ValueError("Footprint and flux times must be UTC hour starts.")
    return index.to_numpy(dtype="datetime64[h]").astype(np.int64)


def _lags(lag: xr.DataArray) -> np.ndarray:
    """Read a contiguous resolved footprint lag window starting at hour zero."""
    if np.issubdtype(lag.dtype, np.timedelta64):
        hours = lag.values / np.timedelta64(1, "h")
    else:
        hours = lag.values * _unit_scale(lag.attrs.get("units", "h"), "h")
    expected = np.arange(hours.size)
    if not hours.size or not np.array_equal(hours, expected):
        raise ValueError("Resolved footprint lags must be consecutive hours starting at zero.")
    return expected


def _unit_scale(units: str | None, target: str) -> float:
    """Read the multiplicative factor between declared and calculation units."""
    if not units:
        raise ValueError(f"Expected declared units convertible to {target}.")
    try:
        return float(cf_ureg.Quantity(1, units).to(target).magnitude)
    except PintError as error:
        raise ValueError(f"Expected units convertible to {target}, got {units!r}.") from error


def _period_start(hours: np.ndarray, unit: Literal["D", "M"]) -> np.ndarray:
    """Label integer flux hours by the start of their UTC day or month."""
    return (
        hours.astype("datetime64[h]").astype(f"datetime64[{unit}]").astype("datetime64[h]").astype(np.int64)
    )


def _finite(values: np.ndarray, label: str) -> np.ndarray:
    """Reject nonfinite values, scanning leading-axis slices to bound temporary memory."""
    parts = values if values.ndim > 1 else (values,)
    if not all(np.isfinite(part).all() for part in parts):
        raise ValueError(f"Nonfinite {label} in flux-period preparation.")
    return values


def _resolved_rows(
    footprint: np.ndarray | COO,
    flux: np.ndarray,
    flux_positions: np.ndarray,
    groups: np.ndarray,
    weights: np.ndarray,
    output: np.ndarray,
) -> None:
    """Accumulate resolved footprint × flux products into flux periods.

    The caller has checked that every operand is finite. Sparse footprints are
    contracted only at their stored cells; dense footprints are contracted lag by lag.

    Args:
        footprint: Resolved sensitivities with shape `(release, seed, lag, lat, lon)`,
            dense or as a zero-filled `sparse.COO`.
        flux: Block flux with shape `(hour, lat * lon, source)`, in calculation units.
        flux_positions: Index into the `flux` hour axis for each `(release, lag)`.
        groups: Index into the output flux-period axis for each `(release, lag)`.
        weights: Normalised seed weights with shape `(release, seed)`.
        output: Accumulator with shape `(release, flux_period, lat * lon, source)`,
            updated in place.

    Raises:
        ValueError: A sparse footprint has a nonzero fill value.
    """
    if isinstance(footprint, COO):
        if footprint.fill_value != 0:
            raise ValueError("Sparse footprints must have a zero fill value.")
        row, seed, lag, lat, lon = footprint.coords
        cells = lat * footprint.shape[-1] + lon
        fields = flux[flux_positions[row, lag], cells]
        values = footprint.data * weights[row, seed]
        np.add.at(output, (row, groups[row, lag], cells), values[:, None] * fields)
        return

    for i, (positions, codes) in enumerate(zip(flux_positions, groups, strict=True)):
        field = footprint[i].reshape(weights.shape[1], len(codes), -1)
        field = np.einsum("a,alc->lc", weights[i], field)
        for plane, position, group in zip(field, positions, codes, strict=True):
            output[i, group] += plane[:, None] * flux[position]


def _add_tail(
    output: np.ndarray,
    residual: np.ndarray,
    flux: np.ndarray,
    flux_hours: np.ndarray,
    releases: np.ndarray,
    periods: np.ndarray,
    period_unit: Literal["D", "M"],
    first_lag: int,
    last_lag: int,
    land: np.ndarray,
    decay: np.ndarray,
    calendar: bool,
) -> None:
    """Add the integrated footprint contracted with each flux period's share of the tail flux.

    Tail ages run from `first_lag` to `last_lag` inclusive. The uniform and
    calendar treatments divide by the number of tail hours, so the period
    shares sum to the tail-mean flux. Uniform period sums are kept as running
    window sums over the releases in time order. The caller has checked that
    every operand is finite.

    Args:
        output: Accumulator with shape `(release, flux_period, lat * lon, source)`,
            updated in place.
        residual: Integrated footprint in calculation units, with shape
            `(release, lat * lon)`.
        flux: Block flux with shape `(hour, lat * lon, source)`, in calculation units.
        flux_hours: Sorted integer UTC hours labelling the `flux` hour axis. They
            may contain gaps between release histories, but each release's tail,
            calendar month and exponential flux days are complete.
        releases: Integer UTC release hours, in output row order.
        periods: Sorted integer UTC starts of the block's flux periods.
        period_unit: NumPy calendar unit of the flux periods.
        first_lag: First integrated age in hours, equal to the resolved lag count.
        last_lag: Last integrated age in hours.
        land: Source-axis indices receiving the exponential tail; empty otherwise.
        decay: Normalised weights for UTC days 1, 2, ... before the release day;
            empty unless `land` is set.
        calendar: Whether to apportion the release-month mean flux instead of hourly flux.
    """
    hours = last_lag - first_lag + 1
    period_ends = (
        (periods.astype("datetime64[h]").astype(f"datetime64[{period_unit}]") + 1)
        .astype("datetime64[h]")
        .astype(np.int64)
    )
    running = np.zeros_like(output[0])
    previous_start = previous_stop = np.searchsorted(flux_hours, periods)
    daily_means: dict[int, np.ndarray] = {}
    previous_day = None
    previous_month = None

    for i in np.argsort(releases, kind="stable"):
        release = releases[i]
        start = np.clip(release - last_lag, periods, period_ends)
        stop = np.clip(release - first_lag + 1, periods, period_ends)
        counts = stop - start
        lo, hi = np.searchsorted(flux_hours, [start, stop])

        if calendar:
            month = release.astype("datetime64[h]").astype("datetime64[M]")
            if month != previous_month:
                # Search by hour, since flux_hours uses integer hour labels.
                month_lo, month_hi = np.searchsorted(
                    flux_hours,
                    np.asarray([month, month + 1]).astype("datetime64[h]").astype(np.int64),
                )
                calendar_mean = flux[month_lo:month_hi].mean(axis=0, dtype=np.float64)
                previous_month = month
            tail_flux = counts[:, None, None] * calendar_mean / hours
        else:
            for p, (a, b) in enumerate(zip(lo, hi, strict=True)):
                remove = flux[previous_start[p] : min(previous_stop[p], a)]
                add = flux[max(previous_stop[p], a) : b]
                if remove.size:
                    running[p] -= remove.sum(axis=0, dtype=np.float64)
                if add.size:
                    running[p] += add.sum(axis=0, dtype=np.float64)
                if a == b:
                    running[p].fill(0)
            previous_start, previous_stop = lo, hi
            tail_flux = running / hours

        if land.size:
            day = release // 24 * 24
            if day != previous_day:
                flux_days = day - 24 * np.arange(1, len(decay) + 1)
                aged_land = np.zeros((*tail_flux.shape[:-1], len(land)))
                for weight, flux_day in zip(decay, flux_days, strict=True):
                    if flux_day not in daily_means:
                        a = np.searchsorted(flux_hours, flux_day)
                        daily_means[flux_day] = flux[a : a + 24].mean(axis=0, dtype=np.float64)[:, land]
                    period = _period_start(np.asarray(flux_day), period_unit)
                    aged_land[np.searchsorted(periods, period)] += weight * daily_means[flux_day]
                previous_day = day
            tail_flux[..., land] = aged_land

        output[i] += residual[i, None, :, None] * tail_flux


def prepare_flux_period_rows(
    footprint: xr.Dataset,
    flux: xr.DataArray,
    *,
    period: Literal["day", "month"],
    tail_end_hour: int | None = None,
    tail: Literal["uniform", "exponential", "calendar"] | None = None,
    land_sources: Sequence[str] = (),
    decay_days: float | None = None,
    block_size: int = 8,
) -> Iterator[xr.Dataset]:
    """Yield version 1 native-grid footprint × flux rows grouped by UTC flux period.

    Resolved bins use flux at the release interval start minus the labelled
    lag. An integrated tail is allocated over its inclusive age range, which
    starts immediately after the resolved bins. Each block is an eager
    calculation on a selection of releases and the flux hours they need.

    Note:
        Rows are accumulated in float64 and yielded as float32, which has a
        relative precision of about 6e-8. Peak memory for one block is
        roughly the dense flux slab, `hours × lat × lon × source` at the
        flux itemsize (scaled flux is a second copy), plus the dense
        footprint block, plus `12 × releases × flux_periods × lat × lon ×
        source` bytes for the float64 accumulator and float32 rows. A
        residual adds up to about `32 × flux_periods × lat × lon × source`
        bytes of float64 tail work arrays, and the exponential tail keeps
        `8 × lat × lon × len(land_sources)` bytes for each UTC daily mean
        the block reads. The slab spans every lagged hour of the block's
        releases and, for the calendar tail, their complete release
        months, so it often dominates; smaller `block_size` values reduce
        the slab and the rows.

    Args:
        footprint: Dataset with `fp_time_resolved(time, H_back, lat, lon)` in
            footprint sensitivity units and optional `fp_residual(time, lat, lon)`.
            The VG archive layouts `srr_time_resolved` with optional
            `srr_residual`, and `fp_HiTRes` (final slot is the residual), are
            accepted as supplied.
            A resolved-only ensemble can add a `seed` dimension and must then
            provide nonnegative `seed_weight(time, seed)` (normalised per release).
            An optional `release(time)` coordinate identifies each release.
        flux: Signed, regularly spaced hourly `(time, lat, lon, source)` flux
            on the same grid. Timestamps label UTC interval starts. The flux
            and footprint fields must declare their physical units.
        period: Group flux hours by UTC day or month.
        tail_end_hour: Inclusive maximum integrated age in hours, required
            from the footprint provenance when a residual is present.
        tail: Integrated-tail treatment, required when a residual is present
            and rejected otherwise. The uniform treatment uses hourly flux
            and one common denominator for the complete tail. The calendar
            treatment apportions the release-month mean by tail hour counts
            for reproducing the sum in the archived production product. The
            exponential treatment supports only the 24–720 h archive tail
            and keeps the uniform treatment for sources outside
            `land_sources`. For a land source, the integrated footprint
            multiplies a weighted mean of UTC daily mean flux over the 30
            complete UTC days before the release day, with weight
            proportional to `exp(-(k - 1) / decay_days)` for day `k`. For a
            release starting `h` hours after UTC midnight, those days span
            ages `h + 1` to `h + 720` h rather than the 24–720 h tail: they
            include the final `23 - h` resolved hours and extend `h` hours
            beyond `tail_end_hour`.
        land_sources: Flux source labels to receive the exponential tail.
        decay_days: E-folding time of the exponential tail, in days,
            required for that tail and rejected otherwise.
        block_size: Maximum number of releases in one output block.

    Yields:
        A dataset with float32 `fp_x_flux(time, flux_period, source, lat,
        lon)` in ppm per unit scaling. Flux periods are labelled by their
        UTC starts.
        Release labels and any normalised seed weights accompany the rows.
        A footprint without releases yields no blocks.

    Raises:
        ValueError: The arguments, lag labels, weights, native grids, or flux
            coverage are incompatible, or a block reads nonfinite footprint,
            weight or flux values. Every flux cell in the hours a block reads
            must be finite, whatever the footprint storage.
    """
    if period not in ("day", "month") or tail not in (None, "uniform", "exponential", "calendar"):
        raise ValueError("Expected a day or month period and a uniform, exponential or calendar tail.")
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size < 1:
        raise ValueError("block_size must be a positive integer.")
    block_size = int(block_size)
    period_unit: Literal["D", "M"] = "D" if period == "day" else "M"
    fields = _footprint_fields(footprint)
    resolved = fields.fp_time_resolved
    lag = _lags(resolved.H_back)
    releases = _hours(resolved.time)
    flux_hours = _hours(flux.time)
    if not flux_hours.size:
        raise ValueError("Flux must cover at least one UTC hour.")
    if not np.all(np.diff(flux_hours) == 1):
        raise ValueError("Flux must cover consecutive UTC hours without gaps.")
    for axis in ("lat", "lon"):
        if resolved.sizes[axis] != flux.sizes[axis] or not np.allclose(
            resolved[axis], flux[axis], rtol=0, atol=1e-5
        ):
            raise ValueError(f"Flux and footprint {axis} coordinates must match the native grid.")
    if not flux.get_index("source").is_unique:
        raise ValueError("Flux source labels must be unique.")
    flux = flux.transpose("time", "lat", "lon", "source")
    flux_scale = _unit_scale(flux.attrs.get("units"), "mol / m^2 / s")
    footprint_scale = _unit_scale(resolved.attrs.get("units"), "s m^2 / mol")

    residual = fields.get("fp_residual")
    if residual is None:
        if tail_end_hour is not None or tail is not None or decay_days is not None:
            raise ValueError("Tail options require a residual footprint.")
        last_lag = int(lag[-1])
    else:
        if (
            isinstance(tail_end_hour, bool)
            or not isinstance(tail_end_hour, Integral)
            or tail_end_hour < len(lag)
        ):
            raise ValueError("Supply the inclusive tail_end_hour from the archive provenance.")
        if tail is None:
            raise ValueError("Supply the tail treatment for the residual footprint.")
        last_lag = int(tail_end_hour)
        residual = residual.transpose("time", "lat", "lon")
        residual_scale = _unit_scale(residual.attrs.get("units"), "s m^2 / mol")

    land = flux.get_index("source").get_indexer(pd.Index(land_sources))
    if tail == "exponential":
        if (
            len(lag) != 24
            or last_lag != 720
            or not len(land)
            or np.any(land < 0)
            or len(np.unique(land)) != len(land)
            or decay_days is None
            or not np.isfinite(decay_days)
            or decay_days <= 0
        ):
            raise ValueError(
                "The exponential tail requires ages 24–720 h, unique land sources and positive decay_days."
            )
        decay = np.exp(-np.arange(30) / decay_days)
        decay /= decay.sum()
    else:
        if len(land) or decay_days is not None:
            raise ValueError("land_sources and decay_days apply to the exponential tail.")
        decay = np.empty(0)

    seed_weight = fields.get("seed_weight")
    if "seed" in resolved.dims:
        if seed_weight is None or residual is not None or not resolved.get_index("seed").is_unique:
            raise ValueError("Ensembles require unique seeds, seed_weight and no residual footprint.")
        seed_weight = seed_weight.transpose("time", "seed")
    else:
        if seed_weight is not None:
            raise ValueError("seed_weight requires a seed dimension.")
        resolved = resolved.expand_dims(seed=[0])
    resolved = resolved.transpose("time", "seed", "H_back", "lat", "lon")

    for lo in range(0, len(releases), block_size):
        take = slice(lo, lo + block_size)
        release = releases[take]
        support_start = release - last_lag
        support_stop = release + 1
        if tail == "exponential":
            support_start = release // 24 * 24 - 720
        period_hours = np.unique(
            np.concatenate([np.arange(a, b) for a, b in zip(support_start, support_stop, strict=True)])
        )
        periods = np.unique(_period_start(period_hours, period_unit))
        needed = period_hours
        if tail == "calendar":
            months = release.astype("datetime64[h]").astype("datetime64[M]")
            month_starts = months.astype("datetime64[h]").astype(np.int64)
            month_ends = (months + 1).astype("datetime64[h]").astype(np.int64)
            needed = np.unique(
                np.concatenate(
                    [needed, *[np.arange(a, b) for a, b in zip(month_starts, month_ends, strict=True)]]
                )
            )
        if needed[0] < flux_hours[0] or needed[-1] > flux_hours[-1]:
            raise ValueError(
                "Flux coverage must include all lagged flux hours and complete calendar averaging windows."
            )
        offsets = needed - flux_hours[0]
        indexer = (
            slice(offsets[0], offsets[-1] + 1) if len(offsets) == offsets[-1] - offsets[0] + 1 else offsets
        )

        operands = [resolved.isel(time=take), to_dense(flux.isel(time=indexer))]
        if residual is not None:
            operands.append(to_dense(residual.isel(time=take)))
        if seed_weight is not None:
            operands.append(seed_weight.isel(time=take))
        materialised = dask.compute(*operands)
        young, flux_data = (value.data for value in materialised[:2])
        _finite(young.data if isinstance(young, COO) else young, "footprint")
        if flux_scale != 1:
            flux_data = flux_data * flux_scale
        flux_data = _finite(flux_data.reshape(len(needed), -1, flux.sizes["source"]), "flux")
        weights = np.ones((len(release), 1))
        if seed_weight is not None:
            weights = _finite(materialised[-1].to_numpy().astype(float), "seed weights")
            sums = weights.sum(axis=1)
            if np.any(weights < 0) or not np.isfinite(sums).all() or np.any(sums <= 0):
                raise ValueError("Each release needs nonnegative seed weights with a positive sum.")
            weights = weights / sums[:, None]
        lagged_hours = release[:, None] - lag
        positions = np.searchsorted(needed, lagged_hours)
        groups = np.searchsorted(periods, _period_start(lagged_hours, period_unit))
        nlat, nlon, nsource = flux.sizes["lat"], flux.sizes["lon"], flux.sizes["source"]
        output = np.zeros((len(release), len(periods), nlat * nlon, nsource))
        _resolved_rows(young, flux_data, positions, groups, weights, output)
        output *= footprint_scale
        if residual is not None:
            old = _finite(materialised[2].to_numpy().reshape(len(release), -1), "residual footprint")
            _add_tail(
                output,
                old * residual_scale,
                flux_data,
                needed,
                release,
                periods,
                period_unit,
                len(lag),
                last_lag,
                land,
                decay,
                tail == "calendar",
            )
        output *= 1e6
        rows = output.reshape(len(release), len(periods), nlat, nlon, nsource).transpose(0, 1, 4, 2, 3)
        rows = rows.astype(np.float32)
        del output
        coords = {
            "time": release.astype("datetime64[h]"),
            "flux_period": periods.astype("datetime64[h]"),
            "source": flux.source,
            "lat": resolved.lat,
            "lon": resolved.lon,
        }
        if "release" in resolved.coords:
            coords["release"] = ("time", resolved.release.isel(time=take).values)
        block = xr.Dataset(
            {
                "fp_x_flux": (
                    ("time", "flux_period", "source", "lat", "lon"),
                    rows,
                    {"units": "ppm"},
                )
            },
            coords=coords,
            attrs={"schema_version": 1, "period": period, "resolved_hours": len(lag)},
        )
        if residual is not None:
            block.attrs.update(tail=tail, tail_end_hour=last_lag)
        if seed_weight is not None:
            block = block.assign_coords(seed=resolved.seed)
            block["seed_weight"] = (("time", "seed"), weights)
        yield block
