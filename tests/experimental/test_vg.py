"""Check the scientific and execution contracts of the VG source-period preparer."""

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from sparse import COO
import xarray as xr

from openghg_inversions.experimental.vg import prepare_source_period_rows

_FLUX_UNITS = "mol m-2 s-1"
_FOOTPRINT_UNITS = "ppm s m^2 / mol"


def _flux(time: pd.DatetimeIndex, values: np.ndarray, sources=("GPP", "ocean")) -> xr.DataArray:
    """Build two signed flux channels on a single native cell."""
    return xr.DataArray(
        np.broadcast_to(values[:, None, None, None], (len(time), 1, 1, len(sources))),
        dims=("time", "lat", "lon", "source"),
        coords={"time": time, "lat": [1.0], "lon": [2.0], "source": list(sources)},
        attrs={"units": _FLUX_UNITS},
    )


def test_resolved_split_preserves_order_seeds_and_blocks():
    """Exercise lazy sparse seed data, unequal weights and an exact UTC month boundary."""
    clock = pd.date_range("2021-04-30 22:00", "2021-05-01 01:00", freq="h")
    flux = _flux(clock, np.array([-1, -2, -3, -4]), sources=("GPP",))
    fields = np.array([[1, 2, 3], [5, 0, 7]], dtype=float)
    sparse_fields = COO.from_numpy(np.broadcast_to(fields[None, :, :, None, None], (2, 2, 3, 1, 1)))
    fp = xr.Dataset(
        {
            "fp_time_resolved": (
                ("time", "seed", "H_back", "lat", "lon"),
                da.from_array(sparse_fields, chunks=(1, 2, 3, 1, 1)),
                {"units": _FOOTPRINT_UNITS},
            ),
            "seed_weight": (("time", "seed"), [[3, 1], [1, 3]]),
        },
        coords={
            "time": clock[[3, 2]],
            "H_back": [0, 1, 2],
            "release": ("time", ["later", "earlier"]),
            "lat": flux.lat,
            "lon": flux.lon,
            "seed": ["first", "second"],
        },
    )
    expected = np.array([[-8, -12.5], [-7, -12]])
    for period in ("day", "month"):
        (together,) = prepare_source_period_rows(fp, flux, period=period, block_size=2)
        pieces = list(prepare_source_period_rows(fp, flux, period=period, block_size=1))
        xr.testing.assert_identical(together, xr.concat(pieces, dim="time", join="exact"))
        np.testing.assert_array_equal(together.release, ["later", "earlier"])
        np.testing.assert_array_equal(together.seed_weight, [[0.75, 0.25], [0.25, 0.75]])
        np.testing.assert_allclose(together.fp_x_flux.to_numpy().reshape(2, 2), expected, rtol=0, atol=1e-13)
        assert together.attrs["schema_version"] == 1


def _integrated_case() -> tuple[xr.Dataset, xr.DataArray]:
    """Put impulses just outside and at the integrated age endpoints."""
    clock = pd.date_range("2021-04-01 23:00", "2021-05-31 23:00", freq="h")
    values = np.zeros(len(clock))
    stamps = ["2021-04-01 23:00", "2021-04-02 00:00", "2021-05-01 00:00", "2021-05-01 01:00", "2021-05-02"]
    values[clock.get_indexer(pd.to_datetime(stamps, format="mixed"))] = [900, 697, 2 * 697, 3 * 697, 3]
    flux = _flux(clock, values)
    lags = np.zeros((1, 24, 1, 1))
    lags[:, 0] = 2
    fp = xr.Dataset(
        {
            "fp_time_resolved": (("time", "H_back", "lat", "lon"), lags, {"units": _FOOTPRINT_UNITS}),
            "fp_residual": (("time", "lat", "lon"), np.ones((1, 1, 1)), {"units": _FOOTPRINT_UNITS}),
        },
        coords={
            "time": [pd.Timestamp("2021-05-02")],
            "H_back": np.arange(24),
            "lat": flux.lat,
            "lon": flux.lon,
        },
    )
    return fp, flux


def test_uniform_tail_and_archive_calendar_replay():
    """The production replay uses the full release month and both tail endpoints are included."""
    fp, flux = _integrated_case()
    (uniform,) = prepare_source_period_rows(fp, flux, period="month", tail_end_hour=720)
    np.testing.assert_allclose(uniform.fp_x_flux.values.squeeze(), [[1, 1], [8, 8]], rtol=0, atol=1e-13)
    legacy = xr.Dataset(
        {
            "fp_HiTRes": xr.concat(
                [fp.fp_time_resolved, fp.fp_residual.expand_dims(H_back=[24])], dim="H_back"
            ).assign_attrs(units=_FOOTPRINT_UNITS)
        }
    )
    (archive,) = prepare_source_period_rows(legacy, flux, period="month", tail="calendar", tail_end_hour=720)
    average = (5 * 697 + 3) / (31 * 24)
    np.testing.assert_allclose(
        archive.fp_x_flux.values.squeeze(),
        [[696 * average / 697] * 2, [6 + average / 697] * 2],
        rtol=0,
        atol=1e-13,
    )


def test_exponential_tail_replaces_only_land():
    """The land profile uses complete prior UTC days and one normalisation across months."""
    fp, flux = _integrated_case()
    (result,) = prepare_source_period_rows(
        fp,
        flux,
        period="month",
        tail="exponential",
        tail_end_hour=720,
        land_sources=("GPP",),
    )
    weights = np.exp(-np.arange(30) / 5)
    weights /= weights.sum()
    expected = [[weights[-1] * 697 / 24, 1], [6 + weights[0] * 5 * 697 / 24, 8]]
    np.testing.assert_allclose(result.fp_x_flux.values.squeeze(), expected, rtol=0, atol=1e-13)


def test_missing_flux_halo_fails_clearly():
    """The release grid cannot stand in for missing source-hour flux history."""
    fp, flux = _integrated_case()
    with pytest.raises(ValueError, match="Flux coverage"):
        list(prepare_source_period_rows(fp, flux.isel(time=slice(2, None)), period="day", tail_end_hour=720))


def test_widely_separated_releases_emit_only_their_source_periods():
    """A release block does not read flux or introduce source days between disjoint histories."""
    clock = pd.date_range("2021-04-29", "2021-07-01", freq="h")
    values = np.full(len(clock), np.nan)
    values[[0, -1]] = [2, 4]
    flux = _flux(clock, values)
    fp = xr.Dataset(
        {
            "fp_time_resolved": (
                ("time", "H_back", "lat", "lon"),
                np.ones((2, 1, 1, 1)),
                {"units": _FOOTPRINT_UNITS},
            )
        },
        coords={"time": clock[[0, -1]], "H_back": [0], "lat": flux.lat, "lon": flux.lon},
    )
    (block,) = prepare_source_period_rows(fp, flux, period="day", block_size=2)
    np.testing.assert_array_equal(block.source_period, clock[[0, -1]])
    np.testing.assert_allclose(
        block.fp_x_flux.values.squeeze(), [[[2, 2], [0, 0]], [[0, 0], [4, 4]]], rtol=0, atol=1e-13
    )
