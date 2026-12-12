"""Check the scientific and execution contracts of the VG flux-period preparer."""

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from sparse import COO
import xarray as xr

from openghg_inversions.experimental.flux_periods import prepare_flux_period_rows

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
        (together,) = prepare_flux_period_rows(fp, flux, period=period, block_size=2)
        pieces = list(prepare_flux_period_rows(fp, flux, period=period, block_size=1))
        xr.testing.assert_identical(together, xr.concat(pieces, dim="time", join="exact"))
        np.testing.assert_array_equal(together.release, ["later", "earlier"])
        np.testing.assert_array_equal(together.seed_weight, [[0.75, 0.25], [0.25, 0.75]])
        np.testing.assert_allclose(
            together.fp_x_flux.to_numpy().reshape(2, 2), expected, rtol=1e-6, atol=1e-12
        )
        assert together.attrs["schema_version"] == 1
        assert together.fp_x_flux.dtype == np.float32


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
    (uniform,) = prepare_flux_period_rows(fp, flux, period="month", tail="uniform", tail_end_hour=720)
    np.testing.assert_allclose(uniform.fp_x_flux.values.squeeze(), [[1, 1], [8, 8]], rtol=1e-6, atol=1e-12)
    legacy = xr.Dataset(
        {
            "fp_HiTRes": xr.concat(
                [fp.fp_time_resolved, fp.fp_residual.expand_dims(H_back=[24])], dim="H_back"
            ).assign_attrs(units=_FOOTPRINT_UNITS)
        }
    )
    (archive,) = prepare_flux_period_rows(legacy, flux, period="month", tail="calendar", tail_end_hour=720)
    average = (5 * 697 + 3) / (31 * 24)
    np.testing.assert_allclose(
        archive.fp_x_flux.values.squeeze(),
        [[696 * average / 697] * 2, [6 + average / 697] * 2],
        rtol=1e-6,
        atol=1e-12,
    )


def test_exponential_tail_replaces_only_land():
    """The land profile uses complete prior UTC days and one normalisation across months."""
    fp, flux = _integrated_case()
    (result,) = prepare_flux_period_rows(
        fp,
        flux,
        period="month",
        tail="exponential",
        tail_end_hour=720,
        land_sources=("GPP",),
        decay_days=5.0,
    )
    weights = np.exp(-np.arange(30) / 5)
    weights /= weights.sum()
    expected = [[weights[-1] * 697 / 24, 1], [6 + weights[0] * 5 * 697 / 24, 8]]
    np.testing.assert_allclose(result.fp_x_flux.values.squeeze(), expected, rtol=1e-6, atol=1e-12)


def test_missing_flux_halo_fails_clearly():
    """The release grid cannot stand in for missing flux history."""
    fp, flux = _integrated_case()
    with pytest.raises(ValueError, match="Flux coverage"):
        list(
            prepare_flux_period_rows(
                fp, flux.isel(time=slice(2, None)), period="day", tail="uniform", tail_end_hour=720
            )
        )


def test_widely_separated_releases_emit_only_their_flux_periods():
    """A release block does not read flux or introduce flux days between disjoint histories."""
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
    (block,) = prepare_flux_period_rows(fp, flux, period="day", block_size=2)
    np.testing.assert_array_equal(block.flux_period, clock[[0, -1]])
    np.testing.assert_allclose(
        block.fp_x_flux.values.squeeze(), [[[2, 2], [0, 0]], [[0, 0], [4, 4]]], rtol=1e-6, atol=1e-12
    )


def _single_cell_footprint(fields: np.ndarray, time: pd.DatetimeIndex, flux: xr.DataArray) -> xr.Dataset:
    """Wrap `(time, H_back, lat, lon)` resolved fields as a native footprint."""
    return xr.Dataset(
        {"fp_time_resolved": (("time", "H_back", "lat", "lon"), fields, {"units": _FOOTPRINT_UNITS})},
        coords={"time": time, "H_back": np.arange(fields.shape[1]), "lat": flux.lat, "lon": flux.lon},
    )


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_nonfinite_flux_outside_footprint_support_fails_for_any_storage(storage):
    """Footprint storage does not decide whether masked flux cells are accepted."""
    clock = pd.date_range("2021-05-01", periods=4, freq="h")
    flux = xr.DataArray(
        np.ones((4, 1, 2, 1)),
        dims=("time", "lat", "lon", "source"),
        coords={"time": clock, "lat": [1.0], "lon": [2.0, 3.0], "source": ["GPP"]},
        attrs={"units": _FLUX_UNITS},
    )
    flux[:, 0, 1] = np.nan
    fields = np.zeros((1, 2, 1, 2))
    fields[..., 0] = 1
    fp = _single_cell_footprint(fields, clock[[3]], flux)
    if storage == "sparse":
        fp["fp_time_resolved"] = fp.fp_time_resolved.copy(data=COO.from_numpy(fields))
    with pytest.raises(ValueError, match="Nonfinite flux"):
        list(prepare_flux_period_rows(fp, flux, period="day"))


def test_archive_layouts_match_native_fields():
    """The srr and HiTRes layouts give the native-field rows, with or without a residual."""
    fp, flux = _integrated_case()
    srr = fp.rename(
        {
            "fp_time_resolved": "srr_time_resolved",
            "fp_residual": "srr_residual",
            "H_back": "resolution",
            "lat": "latitude",
            "lon": "longitude",
        }
    )
    (native,) = prepare_flux_period_rows(fp, flux, period="month", tail="uniform", tail_end_hour=720)
    (archive,) = prepare_flux_period_rows(srr, flux, period="month", tail="uniform", tail_end_hour=720)
    xr.testing.assert_identical(archive, native)

    (resolved,) = prepare_flux_period_rows(fp.drop_vars("fp_residual"), flux, period="day")
    (srr_resolved,) = prepare_flux_period_rows(srr.drop_vars("srr_residual"), flux, period="day")
    xr.testing.assert_identical(srr_resolved, resolved)

    hourly = xr.concat([fp.fp_time_resolved, fp.fp_residual.expand_dims(H_back=[24])], dim="H_back")
    hourly = hourly.transpose("lat", "lon", "time", "H_back").copy(deep=False)
    hourly.attrs = {}
    legacy = xr.Dataset({"fp_HiTRes": hourly, "fp": fp.fp_residual})
    (hitres,) = prepare_flux_period_rows(legacy, flux, period="month", tail="uniform", tail_end_hour=720)
    xr.testing.assert_identical(hitres, native)


def test_exponential_day_periods_match_direct_sum():
    """Day periods receive each aged land day and the uniform non-land tail hour by hour."""
    clock = pd.date_range("2021-04-01", "2021-05-31 23:00", freq="h")
    rng = np.random.default_rng(3)
    values = rng.normal(size=(len(clock), 1, 1, 2))
    flux = xr.DataArray(
        values,
        dims=("time", "lat", "lon", "source"),
        coords={"time": clock, "lat": [1.0], "lon": [2.0], "source": ["GPP", "ocean"]},
        attrs={"units": _FLUX_UNITS},
    )
    releases = pd.DatetimeIndex(["2021-05-10 13:00", "2021-05-20"])
    fp = _single_cell_footprint(np.zeros((2, 24, 1, 1)), releases, flux)
    fp["fp_residual"] = (("time", "lat", "lon"), [[[2.0]], [[3.0]]], {"units": _FOOTPRINT_UNITS})
    (result,) = prepare_flux_period_rows(
        fp, flux, period="day", tail="exponential", tail_end_hour=720, land_sources=("GPP",), decay_days=5.0
    )

    weights = np.exp(-np.arange(30) / 5)
    weights /= weights.sum()
    for row, (release, residual) in enumerate(zip(releases, [2.0, 3.0], strict=True)):
        expected = pd.DataFrame(0.0, index=result.flux_period.to_index(), columns=["GPP", "ocean"])
        for age in range(24, 721):
            hour = release - pd.Timedelta(hours=age)
            expected.loc[hour.floor("D"), "ocean"] += residual * values[clock.get_loc(hour), 0, 0, 1] / 697
        for day, weight in enumerate(weights, start=1):
            flux_day = release.floor("D") - pd.Timedelta(days=day)
            start = clock.get_loc(flux_day)
            expected.loc[flux_day, "GPP"] += residual * weight * values[start : start + 24, 0, 0, 0].mean()
        np.testing.assert_allclose(
            result.fp_x_flux.isel(time=row).squeeze(("lat", "lon")).transpose("flux_period", "source"),
            expected.to_numpy(),
            rtol=1e-6,
            atol=1e-9,
        )


def test_numpy_integers_and_empty_footprints():
    """NumPy integer options are accepted, and a footprint without releases yields nothing."""
    fp, flux = _integrated_case()
    (expected,) = prepare_flux_period_rows(fp, flux, period="month", tail="uniform", tail_end_hour=720)
    (actual,) = prepare_flux_period_rows(
        fp, flux, period="month", tail="uniform", tail_end_hour=np.int64(720), block_size=np.int64(2)
    )
    xr.testing.assert_identical(actual, expected)
    assert actual.attrs["tail_end_hour"] == 720 and type(actual.attrs["tail_end_hour"]) is int
    assert (
        list(
            prepare_flux_period_rows(
                fp.isel(time=slice(0, 0)), flux, period="day", tail="uniform", tail_end_hour=720
            )
        )
        == []
    )


def test_tail_options_are_explicit():
    """A residual needs a named tail, and tail options are rejected where they do not apply."""
    fp, flux = _integrated_case()
    resolved = fp.drop_vars("fp_residual")
    cases = [
        (fp, {"tail_end_hour": 720}, "Supply the tail treatment"),
        (
            fp,
            {"tail_end_hour": 720, "tail": "exponential", "land_sources": ("GPP",)},
            "positive decay_days",
        ),
        (fp, {"tail_end_hour": 720, "tail": "uniform", "decay_days": 5.0}, "apply to the exponential"),
        (resolved, {"tail": "uniform"}, "require a residual"),
        (resolved, {"decay_days": 5.0}, "require a residual"),
    ]
    for footprint, options, message in cases:
        with pytest.raises(ValueError, match=message):
            list(prepare_flux_period_rows(footprint, flux, period="day", **options))


def test_calendar_tail_matches_openghg_kernel():
    """Calendar rows summed over flux periods match OpenGHG's resolved and monthly-mean product."""
    pytest.importorskip("numba")
    fp_x_flux = pytest.importorskip("openghg.analyse").fp_x_flux_time_resolved_numba
    clock = pd.date_range("2021-03-31", "2021-05-31 23:00", freq="h")
    rng = np.random.default_rng(11)
    flux = xr.DataArray(
        rng.normal(size=(len(clock), 2, 3, 2)),
        dims=("time", "lat", "lon", "source"),
        coords={"time": clock, "lat": [1.0, 2.0], "lon": [3.0, 4.0, 5.0], "source": ["GPP", "ocean"]},
        attrs={"units": _FLUX_UNITS},
    )
    # Irregular releases on both sides of a month boundary use OpenGHG's indexed kernel.
    releases = pd.DatetimeIndex(
        ["2021-04-30 20:00", "2021-04-30 23:00", "2021-05-01 00:00", "2021-05-01 05:00", "2021-05-03 12:00"]
    )
    fp = xr.Dataset(
        {
            "fp_time_resolved": (
                ("time", "H_back", "lat", "lon"),
                rng.uniform(size=(len(releases), 24, 2, 3)),
                {"units": _FOOTPRINT_UNITS},
            ),
            "fp_residual": (
                ("time", "lat", "lon"),
                rng.uniform(size=(len(releases), 2, 3)),
                {"units": _FOOTPRINT_UNITS},
            ),
        },
        coords={"time": releases, "H_back": np.arange(24), "lat": flux.lat, "lon": flux.lon},
    )
    blocks = prepare_flux_period_rows(
        fp, flux, period="day", tail="calendar", tail_end_hour=720, block_size=2
    )
    actual = xr.concat([block.fp_x_flux.sum("flux_period") for block in blocks], dim="time")
    # OpenGHG applies no unit conversion, so ppm footprints give ppm products.
    expected = fp_x_flux(fp, flux, cast_float32=False, fillna_zero=False).compute()
    assert expected.attrs["kernel"] == "numba_indexed"
    xr.testing.assert_allclose(
        actual.astype(float).drop_vars("time"),
        expected.transpose(*actual.dims).drop_vars("time"),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_array_equal(actual.time, expected.time)
