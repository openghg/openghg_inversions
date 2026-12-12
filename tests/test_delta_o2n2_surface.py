"""Per-meg delta(O2/N2) and flask rows in explicit surface preparation (#1137).

The reference values follow the OPE-86 Verification Games prototype
(``verification_games.o2n2_delta``): boundary O2 and N2 are mixed as a ratio of
particle-weighted, jointly mass-normalised means, delta is formed from the
mixed parcel, and regional O2 amounts are scaled by
``k_O = 1e6 (R_b / R) / x_O2_b``.
"""

import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openghg_inversions.inversion_data import prepare_surface_site, surface
from openghg_inversions.inversion_data.o2n2 import DeltaO2N2Declaration
from openghg_inversions.inversion_data.o2n2_preparation import (
    DeltaO2N2Preparation,
    DeltaScaleConversion,
    N2Curtain,
    N2MassBalance,
    N2Station,
)

R_CORSO = 0.20946 / 0.78084
TIMES = pd.date_range("2021-07-01 12:00", periods=4, freq="h")
LAT = [50.0, 51.0]
LON = [0.0, 1.0]
HEIGHT = [500.0, 1500.0]


def _curtains(rng, base, spread, units="mol/mol"):
    """Make directional hourly boundary fields with independent cell perturbations."""
    bc = xr.Dataset(coords={"lat": LAT, "lon": LON, "height": HEIGHT, "time": TIMES}, attrs={"time_period": "1 hour"})
    for direction in "nesw":
        edge = "lon" if direction in "ns" else "lat"
        values = base + spread * rng.standard_normal((2, 2, len(TIMES)))
        bc[f"vmr_{direction}"] = xr.DataArray(values, dims=("height", edge, "time")).assign_attrs(units=units)
    return bc


@pytest.fixture
def delta_inputs():
    """Build a four-release site with O₂ and N₂ curtains and two flux sources."""
    rng = np.random.default_rng(1137)
    weights = rng.uniform(0.1, 1.0, (4, 2, 2, len(TIMES)))
    weights /= weights.sum(axis=(0, 1, 2), keepdims=True)
    fp = xr.Dataset(
        {"fp": (("lat", "lon", "time"), rng.uniform(0.5, 2.0, (2, 2, len(TIMES))), {"units": "s m2 / mol"})},
        coords={"lat": LAT, "lon": LON, "height": HEIGHT, "time": TIMES},
        attrs={"model": "NAME"},
    )
    for i, direction in enumerate("nesw"):
        edge = "lon" if direction in "ns" else "lat"
        fp[f"particle_locations_{direction}"] = xr.DataArray(
            weights[i], dims=("height", edge, "time"), attrs={"units": "1"}
        )
    o2 = _curtains(rng, 0.2093, 2e-6)
    n2 = _curtains(rng, 0.78084, 3e-6)
    flux = {
        "land": xr.Dataset(
            {"flux": (("lat", "lon", "time"), rng.uniform(-3e-6, 1e-6, (2, 2, len(TIMES))), {"units": "mol / m2 / s"})},
            coords={"lat": LAT, "lon": LON, "time": TIMES},
        ),
        "ocean_n2": xr.Dataset(
            {"flux": (("lat", "lon", "time"), rng.uniform(0, 1e-6, (2, 2, len(TIMES))), {"units": "mol / m2 / s"})},
            coords={"lat": LAT, "lon": LON, "time": TIMES},
        ),
    }
    obs = xr.Dataset(
        {
            "o2": ("time", -700.0 + rng.standard_normal(len(TIMES)), {"units": "per meg"}),
            "o2_variability": ("time", np.full(len(TIMES), 5.0), {"units": "per meg"}),
        },
        coords={"time": TIMES},
        attrs={"platform": "surface", "sampling_period": 3600, "calibration_scale": "SIO2017"},
    )
    return obs, fp, flux, o2, n2


def _options(n2_curtains, **kwargs):
    """Apply individual overrides to the test reference scale and N₂ policy."""
    values = {
        "n2": N2Curtain(n2_curtains, "test TM5 N2 curtains"),
        "mass_tolerance": 1e-9,
        "reference_ratio": R_CORSO,
        "reference_ratio_source": "CORSO TM5 producer convention 0.20946/0.78084",
        "reference_scale": "SIO2017",
        "n2_sources": ("ocean_n2",),
    }
    values.update(kwargs)
    return DeltaO2N2Preparation(**values)


def _prepare(obs, fp, flux, o2, options, **kwargs):
    """Prepare integrated δ rows on the fixture grid."""
    return prepare_surface_site(
        obs, fp, flux, species="o2", transport={source: "integrated" for source in flux},
        boundary_data=o2, delta_o2_n2=options, **kwargs,
    )


def _prototype_boundary(fp, curtain):
    """OPE-86 ``curtain_boundary_mean``: joint normalised particle-weighted mean (ppm)."""
    weighted = sum(
        (fp[f"particle_locations_{d}"] * curtain[f"vmr_{d}"] * 1e6).sum(("height", "lon" if d in "ns" else "lat"))
        for d in "nesw"
    )
    mass = sum(fp[f"particle_locations_{d}"].sum(("height", "lon" if d in "ns" else "lat")) for d in "nesw")
    return (weighted / mass).values


def test_boundary_delta_gain_and_sensitivity_match_prototype(delta_inputs):
    obs, fp, flux, o2, n2 = delta_inputs
    site = _prepare(obs, fp, flux, o2, _options(n2))
    o2_b, n2_b = _prototype_boundary(fp, o2), _prototype_boundary(fp, n2)
    ratio = (o2_b / n2_b) / R_CORSO
    np.testing.assert_allclose(site.o2_boundary, o2_b, rtol=1e-12)
    np.testing.assert_allclose(site.n2_boundary, n2_b, rtol=1e-12)
    np.testing.assert_allclose(site.delta_boundary, 1e6 * (ratio - 1), rtol=0, atol=1e-8)
    np.testing.assert_allclose(site.bc_mod, site.delta_boundary, rtol=0, atol=1e-8)
    np.testing.assert_allclose(site.o2_per_meg_gain, 1e6 * ratio / o2_b, rtol=1e-12)
    np.testing.assert_allclose(site.n2_per_meg_gain, -1e6 * ratio / n2_b, rtol=1e-12)
    # Regional responses: amount (ppm) per source times that tracer's gain, applied once.
    for source, gain in (("land", site.o2_per_meg_gain), ("ocean_n2", site.n2_per_meg_gain)):
        amount = (fp.fp * flux[source].flux).sum(("lat", "lon")) * 1e6
        np.testing.assert_allclose(site.mf_mod_sectoral.sel(source=source), gain * amount, rtol=1e-10)
    assert site.mf.attrs["units"] == site.mf_mod.attrs["units"] == site.bc_n.attrs["units"] == "per meg"
    # The linearisation is checked against the exact delta of the same prior.
    q_o2 = (fp.fp * flux["land"].flux).sum(("lat", "lon")).values * 1e6
    q_n2 = (fp.fp * flux["ocean_n2"].flux).sum(("lat", "lon")).values * 1e6
    exact = 1e6 * (((o2_b + q_o2) / (n2_b + q_n2)) / R_CORSO - 1)
    np.testing.assert_allclose(site.mf_mod_exact, exact, rtol=0, atol=1e-8)
    assert float(abs(site.mf_mod + site.bc_mod - site.mf_mod_exact).max()) < 0.01


@pytest.fixture
def lagged_inputs(delta_inputs):
    """Put each boundary field one hour before its matching release."""
    obs, fp, flux, o2, n2 = delta_inputs
    for direction in "nesw":
        fp[f"mean_age_particles_{direction}"] = xr.ones_like(
            fp[f"particle_locations_{direction}"]
        ).assign_attrs(units="hours")
    previous = TIMES - pd.Timedelta("1h")
    return obs, fp, flux, o2.assign_coords(time=previous), n2.assign_coords(time=previous)


def test_mean_age_lags_both_curtains_before_forming_delta(lagged_inputs):
    """Lag N₂ along with O₂, even when the N₂ change is only one part per million."""
    obs, fp, flux, lagged_o2, lagged_n2 = lagged_inputs
    lagged = _prepare(obs, fp, flux, lagged_o2, _options(lagged_n2), bc_time_method="mean_age")
    expected_o2 = _prototype_boundary(fp, lagged_o2.assign_coords(time=TIMES))
    expected_n2 = _prototype_boundary(fp, lagged_n2.assign_coords(time=TIMES))
    np.testing.assert_allclose(lagged.o2_boundary, expected_o2, rtol=1e-12)
    np.testing.assert_allclose(lagged.n2_boundary, expected_n2, rtol=1e-12)
    np.testing.assert_allclose(
        lagged.bc_mod, 1e6 * (expected_o2 / expected_n2 / R_CORSO - 1), rtol=0, atol=1e-8,
    )


@pytest.mark.parametrize("policy", ["station", "mass_balance"])
@pytest.mark.parametrize("declared", [None, "release_time"])
def test_mean_age_rejects_unlagged_boundary_series(lagged_inputs, policy, declared):
    """A release-indexed series cannot acquire a cell-wise lag after mixing."""
    obs, fp, flux, o2, n2 = lagged_inputs
    series = xr.DataArray(np.full(len(TIMES), 410.0), coords={"time": TIMES}, attrs={"units": "ppm"})
    if declared is not None:
        series = series.assign_attrs(bc_time_method=declared)
    composition = {"o2": 0.20946, "n2": 0.78084, "co2": 400e-6}
    supplied = N2Station(series, "station") if policy == "station" else N2MassBalance(series, composition, "test")
    with pytest.raises(ValueError, match="bc_time_method.*mean_age"):
        _prepare(obs, fp, flux, o2, _options(n2, n2=supplied), bc_time_method="mean_age")


def test_supplied_boundary_series_reuse_the_same_lag_once(lagged_inputs):
    """Reuse pre-mixed N₂ and CO₂ on the release axis without a second time shift."""
    obs, fp, flux, o2, n2 = lagged_inputs
    mixed = _prepare(obs, fp, flux, o2, _options(n2), bc_time_method="mean_age")
    station = N2Station(mixed.n2_boundary, "mixed N2 curtain")
    reused = _prepare(obs, fp, flux, o2, _options(n2, n2=station), bc_time_method="mean_age")
    xr.testing.assert_allclose(reused.delta_boundary, mixed.delta_boundary)
    assert mixed.n2_boundary.attrs["bc_time_method"] == mixed.o2_boundary.attrs["bc_time_method"] == "mean_age"

    co2_obs = xr.Dataset({"co2": ("time", np.full(len(TIMES), 410.), {"units": "ppm"})},
                         coords={"time": TIMES}, attrs=obs.attrs)
    co2 = _curtains(np.random.default_rng(77), 410e-6, 1e-6).assign_coords(time=o2.time)
    carbon = prepare_surface_site(
        co2_obs, fp, {"land": flux["land"]}, species="co2", transport={"land": "integrated"},
        boundary_data=co2, bc_time_method="mean_age", boundary_representation="centered",
        boundary_reference=410., boundary_reference_units="ppm", boundary_mass_tolerance=1e-9,
    )
    expected_co2 = _prototype_boundary(fp, co2.assign_coords(time=TIMES))
    np.testing.assert_allclose(carbon.bc_mod, expected_co2)
    composition = {"o2": 0.20946, "n2": 0.78084, "co2": 400e-6}
    policy = N2MassBalance(carbon.bc_mod, composition, "mixed CO2 curtain")
    balanced = _prepare(obs, fp, flux, o2, _options(n2, n2=policy), bc_time_method="mean_age")
    share = composition["n2"] / (1 - composition["o2"] - composition["co2"])
    np.testing.assert_allclose(balanced.n2_boundary, share * (1e6 - mixed.o2_boundary - expected_co2))


def test_declaration_is_written_by_preparation_and_round_trips(delta_inputs):
    obs, fp, flux, o2, n2 = delta_inputs
    site = _prepare(obs, fp, flux, o2, _options(n2))
    declaration = DeltaO2N2Declaration.from_attrs(site.mf.attrs, units=site.mf.attrs["units"])
    assert declaration == DeltaO2N2Declaration(
        reference_ratio=R_CORSO,
        reference_ratio_source="CORSO TM5 producer convention 0.20946/0.78084",
        n2_policy="curtain: test TM5 N2 curtains",
        scale="SIO2017",
    )
    assert DeltaO2N2Declaration.from_attrs(site.attrs, units="per meg") == declaration
    observable = json.loads(site.attrs["o2_observable"])
    assert DeltaO2N2Declaration.from_provenance({"o2_observable": observable}) == declaration
    record = json.loads(site.attrs["delta_preparation"])
    assert record["observation_scale"] == "SIO2017" and record["scale_conversion"] is None
    assert json.loads(site.attrs["delta_preparation_n2_sources"]) == ["ocean_n2"]


def test_cell_terms_sum_to_boundary_delta_in_both_representations(delta_inputs):
    obs, fp, flux, o2, n2 = delta_inputs
    ordinary = _prepare(obs, fp, flux, o2, _options(n2))
    centered = _prepare(
        obs, fp, flux, o2, _options(n2), boundary_representation="centered",
        boundary_reference=-750.0, boundary_reference_units="per meg",
    )
    for direction in "nesw":
        np.testing.assert_allclose(
            centered[f"bc_anomaly_{direction}"] + centered.bc_reference * centered[f"bc_mass_{direction}"],
            ordinary[f"bc_{direction}"], rtol=0, atol=1e-9,
        )
    np.testing.assert_allclose(centered.bc_mod, ordinary.bc_mod, rtol=0, atol=1e-9)
    assert centered.attrs["boundary_representation"] == "centered-v1"
    assert centered.bc_reference.attrs["units"] == "per meg"
    # A perturbed O2 curtain cell moves delta by k_O times its mass-weighted change.
    bumped = o2.copy()
    bumped["vmr_n"] = (o2.vmr_n + 1e-6 * (o2.lon == LON[0])).assign_attrs(o2.vmr_n.attrs)
    moved = _prepare(obs, fp, flux, bumped, _options(n2))
    expected = ordinary.o2_per_meg_gain * fp.particle_locations_n.sel(lon=LON[0]).sum("height")
    np.testing.assert_allclose(moved.bc_mod - ordinary.bc_mod, expected, rtol=1e-4)


def test_n2_policies(delta_inputs):
    obs, fp, flux, o2, n2 = delta_inputs
    curtain = _prepare(obs, fp, flux, o2, _options(n2))
    series = curtain.n2_boundary.assign_attrs(units="ppm").reset_coords(drop=True)
    station = _prepare(obs, fp, flux, o2, _options(n2, n2=N2Station(series, "mixed curtain N2 at the site")))
    np.testing.assert_allclose(station.delta_boundary, curtain.delta_boundary, rtol=0, atol=1e-8)
    np.testing.assert_allclose(station.mf_mod, curtain.mf_mod, rtol=1e-12)
    np.testing.assert_allclose(station.bc_mod, curtain.bc_mod, rtol=0, atol=1e-8)
    assert "station" in station.mf.attrs["delta_o2_n2_n2_policy"]

    composition = {"o2": 0.20946, "n2": 0.78084, "co2": 400e-6}
    co2 = xr.DataArray(np.full(len(TIMES), 410.0), dims="time", coords={"time": TIMES}, attrs={"units": "ppm"})
    balance = _prepare(obs, fp, flux, o2, _options(n2, n2=N2MassBalance(co2, composition, "test composition")))
    assert json.loads(balance.attrs["delta_preparation"])["reference_composition"] == composition
    with pytest.raises(ValueError, match="summing to at most one"):
        N2MassBalance(co2, dict(composition, n2=0.8), "invalid composition")
    share = composition["n2"] / (1 - composition["o2"] - composition["co2"])
    np.testing.assert_allclose(balance.n2_boundary, share * (1e6 - balance.o2_boundary - 410.0), rtol=1e-12)
    with pytest.raises(ValueError, match="cover every footprint release"):
        _prepare(obs, fp, flux, o2, _options(n2, n2=N2Station(series.isel(time=slice(1, None)), "short")))


def test_scale_conversion_is_applied_to_observations_and_errors(delta_inputs):
    obs, fp, flux, o2, n2 = delta_inputs
    obs.o2.attrs["scale"] = "SIO2017"
    obs.o2_variability.attrs["calibration_scale"] = "SIO2017"
    conversion = DeltaScaleConversion("SIO2017", "TM5", slope=1.001, offset=-43.0, source="test")
    site = _prepare(obs, fp, flux, o2, _options(n2, reference_scale="TM5", scale_conversion=conversion))
    np.testing.assert_allclose(site.mf, obs.o2 * 1.001 - 43.0)
    np.testing.assert_allclose(site.mf_variability, obs.o2_variability * 1.001)
    assert site.mf.attrs["delta_o2_n2_scale"] == "TM5"
    assert site.attrs["calibration_scale"] == site.mf.attrs["scale"] == "TM5"
    assert site.mf_variability.attrs["calibration_scale"] == "TM5"
    assert obs.attrs["calibration_scale"] == obs.o2.attrs["scale"] == "SIO2017"
    assert site.attrs["delta_preparation_original_scale"] == "SIO2017"


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan])
def test_station_parcel_must_be_positive_and_finite(delta_inputs, value):
    """Check the denominator when a lazy station block is consumed."""
    obs, fp, flux, o2, n2 = delta_inputs
    series = xr.DataArray(np.full(len(TIMES), value), coords={"time": TIMES}, attrs={"units": "ppm"})
    station = N2Station(series.chunk(time=2), "test series")
    site = _prepare(obs, fp, flux, o2, _options(n2, n2=station))
    assert site.delta_boundary.chunks is not None
    with pytest.raises(ValueError, match="N2 mole fractions"):
        site.delta_boundary.compute()


def test_delta_curtains_stay_lazy_and_skip_unused_times(delta_inputs):
    """No initial centring read may force a curtain or inspect an unused time."""
    from dask.callbacks import Callback

    obs, fp, flux, o2, n2 = delta_inputs
    earlier = o2.isel(time=[0]).assign_coords(time=[TIMES[0] - pd.Timedelta("1h")]) * np.nan
    curtain = xr.concat([o2, earlier], dim="time").sortby("time").chunk(time=1)
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        site = _prepare(obs, fp, flux, curtain, _options(n2))
    assert not tasks
    assert np.isfinite(site.delta_boundary.compute()).all()


def test_delta_metadata_compares_numerical_ratios_and_rejects_conflicts(delta_inputs):
    """A NetCDF scalar agrees with an equal Python float on the same scale."""
    obs, fp, flux, o2, n2 = delta_inputs
    o2 = o2.assign_attrs(delta_o2_n2_reference_ratio=np.float64(R_CORSO))
    _prepare(obs, fp, flux, o2, _options(n2))
    obs.o2.attrs["delta_o2_n2_reference_ratio"] = 0.25
    with pytest.raises(ValueError, match="Conflicting delta"):
        _prepare(obs, fp, flux, o2, _options(n2))


def test_delta_reference_must_be_finite(delta_inputs):
    """A nonfinite centre cannot define a recoverable boundary."""
    obs, fp, flux, o2, n2 = delta_inputs
    with pytest.raises(ValueError, match="finite"):
        _prepare(obs, fp, flux, o2, _options(n2), boundary_representation="centered",
                 boundary_reference=np.nan, boundary_reference_units="per meg")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"options": {"reference_ratio": None, "reference_ratio_source": None}}, "reference ratio R"),
        ({"options": {"reference_scale": None}}, "Declare the delta scale"),
        ({"options": {"reference_scale": "TM5"}}, "supply a DeltaScaleConversion"),
        ({"options": {"observation_scale": "SIO2023"}}, "Conflicting observation calibration scales"),
        ({"obs_attrs": {"delta_o2_n2_scale": "SIO2023"}}, "Conflicting observation calibration scales"),
        ({"obs_attrs": {"calibration_scale": None}}, "calibration scale"),
        ({"obs_attrs": {"observable": "mole_fraction"}}, "observable 'mole_fraction'"),
        ({"obs_units": "ppm"}, "must be in per meg"),
        ({"bc_attrs": {"delta_o2_n2_reference_ratio": 0.2681}}, "Conflicting delta"),
        ({"options": {"n2_sources": ("missing",)}}, "n2_sources must name flux sources"),
    ],
)
def test_missing_or_mismatched_declarations_fail_before_arrays(delta_inputs, monkeypatch, change, match):
    obs, fp, flux, o2, n2 = delta_inputs
    obs = obs.copy()
    obs.attrs.update({k: v for k, v in change.get("obs_attrs", {}).items() if v is not None})
    for key, value in change.get("obs_attrs", {}).items():
        if value is None:
            obs.attrs.pop(key)
    if "obs_units" in change:
        obs["o2"].attrs["units"] = change["obs_units"]
    o2 = o2.assign_attrs(**change.get("bc_attrs", {}))

    def fail():
        raise AssertionError("arrays were aligned before the declaration was checked")

    monkeypatch.setattr(surface, "_surface_operations", fail)
    with pytest.raises(ValueError, match=match):
        _prepare(obs, fp, flux, o2, _options(n2, **change.get("options", {})))


def test_reference_ratio_from_boundary_metadata(delta_inputs):
    obs, fp, flux, o2, n2 = delta_inputs
    o2 = o2.assign_attrs(
        delta_o2_n2_reference_ratio=R_CORSO, delta_o2_n2_reference_ratio_source="product metadata",
        delta_o2_n2_reference_scale="SIO2017",
    )
    site = _prepare(obs, fp, flux, o2, _options(n2, reference_ratio=None, reference_ratio_source=None, reference_scale=None))
    assert site.mf.attrs["delta_o2_n2_reference_ratio_source"] == "product metadata"


def test_undeclared_per_meg_observations_are_rejected(delta_inputs):
    obs, fp, flux, _, _ = delta_inputs
    with pytest.raises(ValueError, match="ratio anomaly units"):
        prepare_surface_site(obs, fp, flux, species="o2", transport={s: "integrated" for s in flux})


def _flask_obs(starts, ends, values):
    """Build discrete observations with explicit fill bounds."""
    return xr.Dataset(
        {
            "co2": ("time", values, {"units": "ppm"}),
            "fill_start": ("time", pd.DatetimeIndex(starts).values),
            "fill_end": ("time", pd.DatetimeIndex(ends).values),
        },
        coords={"time": pd.DatetimeIndex(starts).values},
        attrs={"platform": "surface-flask"},
    )


def test_flask_rows_use_midpoint_labels_and_overlap_weights(delta_inputs):
    _, fp, flux, _, _ = delta_inputs
    obs = _flask_obs(
        ["2021-07-01 12:30", "2021-07-01 13:59:59", "2021-07-01 15:10"],
        ["2021-07-01 13:30", "2021-07-01 15:00:00", "2021-07-01 15:10"],
        [410.0, 411.0, 412.0],
    )
    site = prepare_surface_site(
        obs, fp, {"land": flux["land"]}, species="co2", transport={"land": "integrated"}, sampling="flask",
    )
    # 12:30-13:30 has midpoint 13:00; 13:59:59-15:00 has midpoint 14:29:59.5; 15:10 is instantaneous.
    np.testing.assert_array_equal(site.time.values, pd.DatetimeIndex(["2021-07-01 13:00", "2021-07-01 14:00", "2021-07-01 15:00"]).values)
    hourly = (fp.fp * flux["land"].flux).sum(("lat", "lon")).values * 1e6
    expected = [0.5 * hourly[0] + 0.5 * hourly[1], (hourly[1] + 3600 * hourly[2]) / 3601, hourly[3]]
    np.testing.assert_allclose(site.mf_mod, expected, rtol=1e-12)
    np.testing.assert_allclose(site.mf, [410.0, 411.0, 412.0])
    np.testing.assert_allclose(site.footprint_weight.sum("footprint_time"), 1.0)
    fp00 = fp.fp.isel(lat=0, lon=0).values
    np.testing.assert_allclose(
        site.fp.isel(lat=0, lon=0), [0.5 * fp00[0] + 0.5 * fp00[1], (fp00[1] + 3600 * fp00[2]) / 3601, fp00[3]],
        rtol=1e-12,
    )
    assert site.attrs["sampling"] == "flask"


def test_flask_rows_reject_shared_labels_and_missing_coverage(delta_inputs):
    _, fp, flux, _, _ = delta_inputs
    shared = _flask_obs(["2021-07-01 12:10", "2021-07-01 12:40"], ["2021-07-01 12:11", "2021-07-01 12:41"], [1.0, 2.0])
    with pytest.raises(ValueError, match="share a footprint interval"):
        prepare_surface_site(shared, fp, {"land": flux["land"]}, species="co2", transport={"land": "integrated"}, sampling="flask")
    late = _flask_obs(["2021-07-01 15:30"], ["2021-07-01 16:30"], [1.0])
    with pytest.raises(ValueError, match="coverage"):
        prepare_surface_site(late, fp, {"land": flux["land"]}, species="co2", transport={"land": "integrated"}, sampling="flask")
    with pytest.raises(ValueError, match="flask platform"):
        prepare_surface_site(
            shared.assign_attrs(platform="surface-insitu"), fp, {"land": flux["land"]}, species="co2",
            transport={"land": "integrated"}, sampling="flask",
        )


def test_flask_delta_rows_weight_gains_on_native_releases(delta_inputs):
    _, fp, flux, o2, n2 = delta_inputs
    obs = _flask_obs(["2021-07-01 12:30"], ["2021-07-01 13:30"], [-700.0]).rename(co2="o2")
    obs["o2"].attrs["units"] = "per meg"
    obs.attrs["scale"] = "SIO2017"
    site = _prepare(obs, fp, flux, o2, _options(n2), sampling="flask")
    hourly = _prepare(
        xr.Dataset({"o2": ("time", np.zeros(len(TIMES)), {"units": "per meg"})}, coords={"time": TIMES},
                   attrs={"platform": "surface", "sampling_period": 3600, "scale": "SIO2017"}),
        fp, flux, o2, _options(n2),
    )
    for name in ("mf_mod", "bc_mod", "mf_mod_exact", "delta_boundary"):
        np.testing.assert_allclose(site[name].values, hourly[name].isel(time=[0, 1]).mean("time").values, rtol=1e-12)


def test_delta_site_prepares_linked_inputs_with_per_meg_boundary(delta_inputs):
    """Acceptance: per-meg O2 rows, boundary and declaration flow into Co2O2PreparedInputs."""
    import pymc as pm

    from boundary_test_utils import bound_linked_model_arguments
    from openghg_inversions.models import StateActivity
    from openghg_inversions.rhime.co2 import build_co2_o2_model, prepare_co2_o2_inputs
    from test_rhime_co2_o2 import _independent_error, _inputs

    obs, fp, flux, o2, n2 = delta_inputs
    site = _prepare(obs, fp, flux, o2, _options(n2)).isel(time=slice(0, 3))
    inputs = _inputs()
    labels = inputs["o2_observations"]["o2_measure"]
    rows = {"o2_measure": labels}
    inputs["o2_observations"] = xr.DataArray(site.mf.values, dims="o2_measure", coords=rows, attrs=site.mf.attrs)
    inputs["o2_prior_forward_mean"] = xr.DataArray(site.mf_mod.values, dims="o2_measure", coords=rows)
    totals = xr.concat(
        [site[f"bc_{d}"].sum([dim for dim in site[f"bc_{d}"].dims if dim != "time"]) for d in "nesw"],
        dim=xr.IndexVariable("boundary", list("nesw")),
    )
    inputs["boundary_sensitivity"] = {
        "o2": xr.DataArray(totals.transpose("time", "boundary").values, dims=("o2_measure", "boundary"),
                           coords={**rows, "boundary": list("nesw")}, attrs={"units": "per meg"}),
    }
    prepared = prepare_co2_o2_inputs(**inputs)
    record = prepared.provenance["o2_observable"]
    assert record["reference_ratio"] == R_CORSO and record["scale"] == "SIO2017"
    assert record["n2_policy"] == "curtain: test TM5 N2 curtains"
    assert prepared.boundary_sensitivity["o2"].attrs["units"] == "per meg"
    tree = prepared.to_datatree()
    type(prepared).from_datatree(tree)
    tree["o2_boundary/boundary_sensitivity"].attrs["units"] = "ppm"
    with pytest.raises(ValueError, match="o2 boundary sensitivity units"):
        type(prepared).from_datatree(tree)
    units = prepared.observations["observation_units"].values
    assert sorted(set(units.tolist())) == ["per meg", "ppm"]

    model = build_co2_o2_model(**bound_linked_model_arguments({
        "observations": prepared.observations,
        "fixed_prior_contribution": prepared.fixed_prior_contribution,
        "co2_sensitivity": prepared.co2_sensitivity,
        "o2_sensitivity": prepared.o2_sensitivity,
        "aggregation_error": prepared.aggregation_error,
        "retained_prior": prepared.retained_prior,
        "independent_error_sd": _independent_error(prepared),
        "boundary_sensitivity": prepared.boundary_sensitivity,
        "state_activity": StateActivity(active=False),
    }))
    scale, boundary = pm.draw([model["o2_bc"], model["boundary_concentration"]], draws=2, random_seed=1137)
    is_o2 = prepared.observations["species"].values == "o2"
    regional = prepared.fixed_prior_contribution.values[is_o2] + xr.dot(
        prepared.o2_sensitivity, prepared.retained_prior.mean, dim=prepared.retained_prior.state_dim,
    ).values
    np.testing.assert_allclose(regional + totals.sum("boundary").values, site.mf_mod + site.bc_mod, atol=1e-8)
    np.testing.assert_array_equal(boundary[:, ~is_o2], 0.0)
    np.testing.assert_allclose(boundary[:, is_o2], scale @ totals.transpose("boundary", "time").values, rtol=1e-5)


def test_flask_rows_with_time_resolved_transport_match_hourly_products():
    from tests.test_surface_acquisition import resolved_inputs

    times = pd.date_range("2020-01-01", periods=3, freq="h")
    obs = xr.Dataset(
        {"co2": ("time", [400.0, 401.0, 402.0], {"units": "ppm"})}, coords={"time": times},
        attrs={"platform": "surface", "sampling_period": 3600},
    )
    fp = xr.Dataset(
        {"fp": (("lat", "lon", "time"), np.ones((1, 1, 3)), {"units": "s m2 / mol"})},
        coords={"lat": [0.0], "lon": [0.0], "time": times}, attrs={"model": "NAME"},
    )
    obs, fp, flux = resolved_inputs((obs, fp, None))
    fp["fp_time_resolved"] = (fp.fp_time_resolved * xr.DataArray([1.0, 2.0, 4.0], dims="time", coords={"time": fp.time})).assign_attrs(fp.fp_time_resolved.attrs)
    hourly = prepare_surface_site(obs, fp, {"a": flux}, species="co2", transport={"a": "time_resolved"})
    # 00:30-01:30 sits across two hours; 02:00-02:01 is in one. Hour 01 is shared by the first fill only.
    flask = _flask_obs(["2020-01-01 00:30", "2020-01-01 02:00"], ["2020-01-01 01:30", "2020-01-01 02:01"], [400.0, 401.0])
    site = prepare_surface_site(flask, fp, {"a": flux}, species="co2", transport={"a": "time_resolved"}, sampling="flask")
    expected = [hourly.mf_mod.isel(time=[0, 1]).mean().item(), hourly.mf_mod.isel(time=2).item()]
    np.testing.assert_allclose(site.mf_mod.compute(), expected, rtol=1e-6)
