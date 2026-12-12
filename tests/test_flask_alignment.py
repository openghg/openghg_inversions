"""Flask overlap weights apply to native products after time-resolved convolution."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openghg_inversions.inversion_data import prepare_surface_site
from openghg_inversions.inversion_data.o2n2_preparation import DeltaO2N2Preparation, N2Station
from tests.test_delta_o2n2_surface import _flask_obs
from tests.test_surface_acquisition import boundary_inputs, inputs as inputs, resolved_inputs


@pytest.mark.parametrize("hours", [[0], [5], [0, 2, 5]])
def test_resolved_flasks_select_products_after_regular_convolution(inputs, hours):
    """A single fill or irregularly spaced fills must match the corresponding hourly products."""
    _, fp, flux = resolved_inputs(inputs)
    times = pd.date_range("2020-01-01", periods=6, freq="h")
    fp = fp.isel(time=[0] * len(times)).assign_coords(time=times)
    factors = xr.DataArray(np.arange(1, 7), dims="time", coords={"time": times})
    fp["fp_time_resolved"] = (fp.fp_time_resolved * factors).assign_attrs(fp.fp_time_resolved.attrs)
    starts = times[hours] + pd.Timedelta(minutes=5)
    obs = _flask_obs(starts, starts + pd.Timedelta(minutes=10), np.full(len(hours), 400.0))

    site = prepare_surface_site(
        obs, fp, {"land": flux}, species="co2", transport={"land": "time_resolved"}, sampling="flask",
    )

    # Two resolved lags scaled by release number and residual weight 5, each seeing 2 ppm.
    np.testing.assert_allclose(site.mf_mod, 2 * (2 * factors.values[hours] + 5))
    assert site.footprint_weight.dims == ("time", "footprint_time")
    np.testing.assert_array_equal(site.footprint_time, times[hours].values)
    np.testing.assert_array_equal(site.footprint_weight, np.eye(len(hours)))


def test_single_resolved_delta_flask_needs_boundary_only_at_fill(inputs):
    """A neighbouring release required by convolution must not require additional N2 data."""
    _, fp, flux = resolved_inputs(inputs)
    fp, boundary = boundary_inputs(fp)
    for direction in "nesw":
        boundary[f"vmr_{direction}"] = xr.full_like(boundary[f"vmr_{direction}"], 209460.0)
    n2 = xr.DataArray([780840.0], dims="time", coords={"time": fp.time[:1]}, attrs={"units": "ppm"})
    delta = DeltaO2N2Preparation(
        n2=N2Station(n2, source="fixture"), mass_tolerance=1e-9, reference_ratio=209460 / 780840,
        reference_ratio_source="fixture", reference_scale="test",
    )
    obs = _flask_obs(["2020-01-01 00:05"], ["2020-01-01 00:15"], [0.0]).rename(co2="o2")
    obs.o2.attrs["units"] = "per meg"
    obs.attrs["scale"] = "test"

    site = prepare_surface_site(
        obs, fp, {"land": flux}, species="o2", transport={"land": "time_resolved"},
        boundary_data=boundary, delta_o2_n2=delta, sampling="flask",
    )

    np.testing.assert_allclose(site.bc_mod, 0.0, atol=1e-8)
    np.testing.assert_allclose(site.mf_mod, [14.0 * 1e6 / 209460])


@pytest.mark.parametrize("frequency, offset", [("30min", "0min"), ("h", "30min")])
def test_reject_flask_source_on_different_release_grid(inputs, frequency, offset):
    """A source cannot reuse overlap weights for different footprint intervals."""
    _, fp, flux = inputs
    source_times = pd.date_range("2020-01-01", periods=3, freq=frequency) + pd.Timedelta(offset)
    source_fp = fp.assign_coords(time=source_times)
    obs = _flask_obs(["2020-01-01 00:30"], ["2020-01-01 01:00"], [410.0])
    with pytest.raises(ValueError, match="land.*flask"):
        prepare_surface_site(
            obs, {"land": source_fp}, {"land": flux}, species="co2", transport={"land": "integrated"},
            site_footprint_data=fp, sampling="flask",
        )
