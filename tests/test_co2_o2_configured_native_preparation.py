"""Configured linked CO2/O2 preparation from native responses (#1051, B2).

Offline synthetic surface data for both tracers on a 3 x 4 grid: CO2 and O2
each have GPP, TER, FF and ocean flux sources (O2 land fluxes are signed
O2 fluxes), observed at one site on different times. Configuration maps the
shared land sources and the two independent ocean sources onto five native
sources.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytest
import xarray as xr

from openghg_inversions.basis.basis_functions import basis_functions_from_flat_basis
from openghg_inversions.cli import main
from openghg_inversions.native_covariance import SeparableExponentialCovariance
from openghg_inversions.inversion_data import MergedData, SiteOptions
from openghg_inversions.inversion_data.surface import prepare_surface_site
from openghg_inversions.rhime.co2 import co2_o2_handoffs as handoffs
from openghg_inversions.rhime.co2.co2_native_preparation import NATIVE_SOURCE_DIM
from openghg_inversions.rhime.co2.co2_o2_configuration import Co2O2PreparationConfig, load_co2_o2_params
from openghg_inversions.rhime.co2.co2_o2_native_preparation import (
    LinkedNativeChannel,
    prepare_multisource_native_co2_o2_inputs,
)
from openghg_inversions.rhime.co2.co2_o2_runner import build_rhime_co2_o2
from openghg_inversions.rhime.co2.temporal_aggregation import temporal_aggregation_covariance

WINDOW = {"start_date": "2020-01-16", "end_date": "2020-01-17", "domain": "TOY"}
LAT = [49.0, 50.0, 51.0]
LON = [-3.0, -2.0, -1.0, 0.0]
NATIVE = ("gpp", "ter", "ff", "co2_ocean", "o2_ocean")
# Native source -> (sector, scope, CO2 flux source, O2 flux source).
STATES = {
    "gpp": ("gpp", "shared", "co2_gpp", "o2_gpp"),
    "ter": ("ter", "shared", "co2_ter", "o2_ter"),
    "ff": ("ff", "shared", "co2_ff", "o2_ff"),
    "co2_ocean": ("ocean", "co2", "co2_ocean", None),
    "o2_ocean": ("ocean", "o2", None, "o2_ocean"),
}
RATIO = {"gpp": -1.1, "ter": -1.1, "ff": -1.4}
TIMES = {"co2": pd.date_range("2020-01-16", periods=8, freq="3h"),
         "o2": pd.date_range("2020-01-16T01:30", periods=6, freq="3h")}


def _channel_data(channel: str) -> MergedData:
    rng = np.random.default_rng({"co2": 1, "o2": 2}[channel])
    times = TIMES[channel]
    grid = {"lat": LAT, "lon": LON}
    shape = (len(LAT), len(LON))
    obs = xr.Dataset(
        {
            channel: ("time", (402.0 if channel == "co2" else 5.0) + rng.normal(0.0, 1.0, len(times)), {"units": "ppm"}),
            f"{channel}_repeatability": ("time", np.full(len(times), 0.3), {"units": "ppm"}),
            f"{channel}_variability": ("time", np.full(len(times), 0.2), {"units": "ppm"}),
        },
        coords={"time": times},
        attrs={"platform": "surface", "sampling_period": 10800, "scale": "WMO"},
    )
    fp = xr.Dataset(
        {"fp": (("lat", "lon", "time"), rng.uniform(0.2, 3.0, (*shape, len(times))), {"units": "s m2 / mol"})},
        coords={**grid, "time": times, "height": [10.0]},
        attrs={"model": "NAME", "met_model": "toy"},
    )
    fp["release_lon"] = xr.DataArray(np.zeros(len(times)), dims="time")
    fp["release_lat"] = xr.DataArray(np.full(len(times), 50.0), dims="time")
    base = np.random.default_rng(7)
    patterns = {"gpp": -base.uniform(0.5, 1.5, shape), "ter": base.uniform(0.3, 1.2, shape),
                "ff": base.uniform(0.5, 2.0, shape)}
    ocean = {"co2": -base.uniform(0.2, 0.8, shape), "o2": base.uniform(0.5, 1.5, shape)}
    # The O2:CO2 ratio varies in space, as in a native paired O2 flux.
    ratio_field = np.random.default_rng(11).uniform(0.6, 1.4, shape)
    values = {f"{channel}_{sector}": pattern * (1.0 if channel == "co2" else RATIO[sector] * ratio_field)
              for sector, pattern in patterns.items()}
    values[f"{channel}_ocean"] = ocean[channel]
    fluxes = {
        source: xr.Dataset(
            {"flux": (("lat", "lon", "time"), np.repeat(value[..., None], len(times), axis=2) * 1e-6,
                      {"units": "mol / m2 / s"})},
            coords={**grid, "time": times},
        )
        for source, value in values.items()
    }
    bc = xr.Dataset(coords={**grid, "height": [10.0], "time": [pd.Timestamp("2020-01-01")]},
                    attrs={"time_period": "1 month"})
    reference = 400.0 if channel == "co2" else 5.0
    for direction, offset in zip("nesw", [0.1, -0.2, 0.3, 0.0], strict=True):
        side = "lon" if direction in "ns" else "lat"
        fp[f"particle_locations_{direction}"] = xr.DataArray(
            np.full((1, fp.sizes[side], len(times)), 0.25 / fp.sizes[side]), dims=("height", side, "time"),
            attrs={"units": "1"},
        )
        bc[f"vmr_{direction}"] = xr.DataArray(
            np.full((1, fp.sizes[side], 1), reference + offset), dims=("height", side, "time"), attrs={"units": "ppm"},
        )
    site = prepare_surface_site(
        obs, fp, fluxes, species=channel, transport=dict.fromkeys(fluxes, "integrated"), boundary_data=bc,
        boundary_representation="centered", boundary_reference=reference, boundary_reference_units="ppm",
        boundary_mass_tolerance=1e-6,
    )
    return MergedData(
        site_data={"TOY": site}, flux_data=fluxes, boundary_data=bc,
        site_options=SiteOptions.from_inputs(sites=["TOY"], averaging_period="3h"),
    )


@pytest.fixture(scope="module")
def merged() -> dict[str, MergedData]:
    return {channel: _channel_data(channel) for channel in ("co2", "o2")}


def _partition() -> xr.DataArray:
    land = np.array([[1, 1, 2, 2], [1, 1, 2, 2], [3, 3, 3, 2]])
    ocean = np.array([[1, 1, 1, 2], [1, 1, 2, 2], [1, 2, 2, 2]])
    return xr.DataArray(
        np.stack([land, land, land, ocean, ocean]), dims=("source", "lat", "lon"),
        coords={"source": list(NATIVE), "lat": LAT, "lon": LON}, name="basis",
    )


@pytest.fixture(scope="module")
def partition_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("linked") / "partition.nc"
    _partition().to_dataset().to_netcdf(path)
    return path


def _flux_sources(channel: str) -> list[str]:
    sources = [STATES[native][2 if channel == "co2" else 3] for native in NATIVE]
    return [source for source in sources if source is not None]


def _acquisition(channel: str) -> dict:
    sources = _flux_sources(channel)
    return {
        "sites": ["TOY"], "averaging_period": "3h",
        "surface_transport": dict.fromkeys(sources, "integrated"),
        "boundary_reference": 400.0 if channel == "co2" else 5.0, "boundary_reference_units": "ppm",
        "boundary_mass_tolerance": 1e-6,
    }


def _source_states(flux_tracer: str | None = None) -> dict:
    states = {}
    for native, (sector, scope, co2, o2) in STATES.items():
        table = {"source": sector, "tracer_scope": scope}
        if co2 is not None:
            table["co2_flux_source"] = co2
        if o2 is not None:
            table["o2_flux_source"] = o2
        if flux_tracer is not None and scope == "shared":
            table["flux_tracer"] = flux_tracer
        states[native] = table
    return states


def _native_prior(restriction: str = "bucket", **marginals: str) -> dict:
    sigma = {"gpp": 0.5, "ter": 0.4, "ff": 0.3, "co2_ocean": 0.6, "o2_ocean": 0.8}
    lengths = {"latitude_correlation_length": 1.5, "longitude_correlation_length": 2.0}
    return {
        "restriction": restriction, "gpp_ter_correlation": 0.6, "gpp_source": "gpp", "ter_source": "ter",
        "sources": {source: {"sigma": value, "mean": 1.0, **lengths,
                             **({"marginal": marginals[source]} if source in marginals else {})}
                    for source, value in sigma.items()},
    }


def _request(partition_path: Path, *, restriction: str = "bucket", flux_tracer: str | None = None, **extra) -> dict:
    return {
        "format_version": 1, "recipe": "co2_o2",
        "data": {
            **WINDOW,
            **{channel: {"flux_sources": _flux_sources(channel)} for channel in ("co2", "o2")},
            "acquisition": {channel: _acquisition(channel) for channel in ("co2", "o2")},
            "preparation": {
                "basis": {"partition_path": str(partition_path)},
                "native_prior": extra.pop("native_prior", _native_prior(restriction)),
                "source_states": _source_states(flux_tracer),
                **extra,
            },
        },
        "channels": {"co2": {"units": "ppm"}, "o2": {"units": "ppm"}},
    }


def _prepare(tmp_path: Path, request: dict, merged: dict[str, MergedData], name: str = "prepare") -> handoffs.Co2O2Preparation:
    arguments = Co2O2PreparationConfig.from_params(load_co2_o2_params(params=request), require_source=True)
    manifest = handoffs.prepare(**arguments.preparation_arguments(), merged_data=merged, output_dir=tmp_path / name)
    return handoffs.load_preparation(manifest)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_configuration_parses_each_channel_and_source_state(partition_path: Path) -> None:
    config = Co2O2PreparationConfig.from_params(load_co2_o2_params(params=_request(partition_path)), require_source=True)
    native = config.native
    assert native is not None and config.prepared_path is None
    assert native.flux_sources("co2") == {"co2_gpp": "gpp", "co2_ter": "ter", "co2_ff": "ff", "co2_ocean": "co2_ocean"}
    assert native.flux_sources("o2") == {"o2_gpp": "gpp", "o2_ter": "ter", "o2_ff": "ff", "o2_ocean": "o2_ocean"}
    assert native.source_states["o2_ocean"].tracer_scope == "o2"
    assert native.native_prior.sources["o2_ocean"].sigma == 0.8
    assert native.acquisition["o2"]["reference"] == 5.0
    assert native.filters == {} and native.averaging_error == {}


def test_channel_preparation_choices_sit_under_data_preparation(partition_path: Path) -> None:
    request = _request(partition_path, o2={"filters": ["daytime9to5"], "averaging_error": False, "use_bc": False})
    native = Co2O2PreparationConfig.from_params(load_co2_o2_params(params=request), require_source=True).native
    assert native.filters == {"o2": ["daytime9to5"]} and native.averaging_error == {"o2": False}
    assert not native.acquisition["o2"]["use_bc"] and native.acquisition["co2"]["use_bc"]


def test_old_prepared_inputs_table_is_rejected_with_the_data_layout(partition_path: Path) -> None:
    request = _request(partition_path)
    request["prepared_inputs"] = request.pop("data")
    with pytest.raises(ValueError, match=r"config\.prepared_inputs.*uses \[data\]"):
        load_co2_o2_params(params=request)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r["data"]["preparation"]["source_states"]["co2_ocean"].update(o2_flux_source="o2_ocean"),
         r"o2_flux_source is not allowed"),
        (lambda r: r["data"]["preparation"]["source_states"]["ff"].pop("o2_flux_source"),
         r"o2_flux_source is required"),
        (lambda r: r["data"]["preparation"]["source_states"]["co2_ocean"].update(flux_tracer="co2"),
         r"flux_tracer applies only to shared"),
        (lambda r: r["data"]["preparation"]["source_states"]["ff"].update(co2_flux_source="co2_gpp"),
         r"map each co2 flux source .* exactly once"),
        (lambda r: r["data"]["preparation"]["source_states"].pop("o2_ocean"),
         r"source_states must name exactly the native sources"),
        (lambda r: r["data"]["preparation"].update(aggregation_error_rank=256), r"aggregation_error_rank is not available"),
        (lambda r: r["data"]["preparation"]["basis"].pop("partition_path"),
         r"requires data.preparation.basis.partition_path"),
        (lambda r: r["data"].update(path="saved.nc"), r"remove the build options"),
    ],
)
def test_configuration_rejects_inconsistent_choices(partition_path: Path, change, message) -> None:
    request = _request(partition_path)
    change(request)
    with pytest.raises(ValueError, match=message):
        Co2O2PreparationConfig.from_params(load_co2_o2_params(params=request), require_source=True)


def test_configured_native_rejects_delta_o2_n2_before_preparation(partition_path: Path) -> None:
    request = _request(partition_path)
    request["channels"]["o2"] = {"observable": "delta_o2_n2", "units": "per meg"}
    with pytest.raises(ValueError, match="Configured native preparation requires O2 mole fractions"):
        Co2O2PreparationConfig.from_params(load_co2_o2_params(params=request), require_source=True)


def test_flux_weighting_tracer_is_accepted_when_set(partition_path: Path) -> None:
    request = _request(partition_path, restriction="absolute_flux_weighted_mean", flux_tracer="o2")
    config = Co2O2PreparationConfig.from_params(load_co2_o2_params(params=request), require_source=True)
    assert config.native.source_states["gpp"].flux_tracer == "o2"


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("representation", ["ordinary", "centered"])
def test_configured_preparation_saves_both_channels(
    tmp_path: Path, partition_path: Path, merged: dict[str, MergedData], representation: str,
) -> None:
    request = _request(partition_path, boundary_representation=representation)
    preparation = _prepare(tmp_path, request, merged)
    prepared = preparation.prepared
    species = prepared.observations["species"].values
    assert (species == "co2").sum() == len(TIMES["co2"]) and (species == "o2").sum() == len(TIMES["o2"])
    assert set(prepared.observations["observation_units"].values) == {"ppm"}
    assert prepared.independent_error_sd is not None
    index = prepared.retained_prior.mean.indexes["region"]
    assert set(zip(index.get_level_values("source"), index.get_level_values("tracer_scope"), strict=True)) == {
        (sector, scope) for sector, scope, _, _ in STATES.values()
    }
    if representation == "centered":
        assert set(prepared.boundary_operands) == {"co2", "o2"} and not prepared.boundary_sensitivity
    else:
        assert set(prepared.boundary_sensitivity) == {"co2", "o2"} and not prepared.boundary_operands
    record = prepared.provenance["native_preparation"]
    assert record["flux_sources"]["o2"]["o2_ocean"] == "o2_ocean"
    assert record["boundary_representation"] == {"co2": representation, "o2": representation}
    assert (preparation.start_date, preparation.end_date, preparation.domain) == (
        WINDOW["start_date"], WINDOW["end_date"], WINDOW["domain"],
    )


def test_configured_preparation_matches_the_direct_linked_reduction(
    tmp_path: Path, partition_path: Path, merged: dict[str, MergedData],
) -> None:
    """The configured route gathers the same responses the Python core reduces."""
    prepared = _prepare(tmp_path, _request(partition_path), merged).prepared
    channels = {}
    for channel, data in merged.items():
        site = data.site_data["TOY"]
        dim = f"{channel}_measure"
        index = pd.MultiIndex.from_arrays([["TOY"] * len(TIMES[channel]), TIMES[channel]], names=("site", "time"))
        coords = xr.Coordinates.from_pandas_multiindex(index, dim)
        renamed = {flux: native for native, (_, _, co2, o2) in STATES.items()
                   for flux in ((co2 if channel == "co2" else o2),) if flux is not None}
        response = (site.fp_x_flux_sectoral.sel(source=list(renamed)).transpose("time", "source", "lat", "lon")
                    .rename(time=dim, source=NATIVE_SOURCE_DIM).drop_vars(dim)
                    .assign_coords({**coords, NATIVE_SOURCE_DIM: list(renamed.values())}))
        observations = xr.DataArray(site.mf.values, dims=(dim,), coords=coords)
        channels[channel] = LinkedNativeChannel(observations, response, "ppm")
    flux = xr.concat(
        [merged["co2" if STATES[n][1] != "o2" else "o2"].flux_data[STATES[n][2] or STATES[n][3]].flux
         .mean("time").expand_dims(source=[n]) for n in NATIVE], dim="source",
    )
    direct = prepare_multisource_native_co2_o2_inputs(
        co2=channels["co2"], o2=channels["o2"],
        basis=basis_functions_from_flat_basis(flux=flux, basis_flat={n: _partition().sel(source=n, drop=True)
                                                                      for n in NATIVE}),
        prior=Co2O2PreparationConfig.from_params(load_co2_o2_params(params=_request(partition_path)),
                                                 require_source=True).native.native_prior,
        source_states={n: STATES[n][:2] for n in NATIVE},
    )
    np.testing.assert_allclose(prepared.retained_prior.arithmetic_covariance.values,
                               direct.retained_prior.arithmetic_covariance.values, rtol=1e-10)
    np.testing.assert_allclose(prepared.co2_sensitivity.values, direct.co2_sensitivity.values, rtol=1e-10)
    np.testing.assert_allclose(prepared.o2_sensitivity.values, direct.o2_sensitivity.values, rtol=1e-10)
    np.testing.assert_allclose(prepared.aggregation_error.covariance.values,
                               direct.aggregation_error.covariance.values, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(prepared.observations.values, direct.observations.values)


def test_flux_tracer_selects_the_weighting_flux(tmp_path: Path, partition_path: Path, merged) -> None:
    results = {
        tracer: _prepare(tmp_path, _request(partition_path, restriction="absolute_flux_weighted_mean",
                                            flux_tracer=tracer), merged, name=tracer).prepared
        for tracer in ("co2", "o2")
    }
    scope = results["co2"].retained_prior.mean["tracer_scope"].values
    shared = scope == "shared"
    covariance = {tracer: result.retained_prior.arithmetic_covariance.values for tracer, result in results.items()}
    # The ocean states are weighted by their own tracer's flux either way; shared states follow flux_tracer.
    np.testing.assert_allclose(covariance["co2"][np.ix_(~shared, ~shared)], covariance["o2"][np.ix_(~shared, ~shared)])
    assert not np.allclose(covariance["co2"][np.ix_(shared, shared)], covariance["o2"][np.ix_(shared, shared)])
    assert results["o2"].provenance["native_preparation"]["source_state_options"]["gpp"]["flux_tracer"] == "o2"


def test_shared_sources_are_weighted_by_co2_by_default(tmp_path: Path, partition_path: Path, merged) -> None:
    """Omitting flux_tracer weights shared sources by their CO2 flux and records that choice."""
    request = _request(partition_path, restriction="absolute_flux_weighted_mean")
    config = Co2O2PreparationConfig.from_params(load_co2_o2_params(params=request), require_source=True)
    states = config.native.source_states
    assert {name: state.flux_tracer for name, state in states.items()} == {
        name: ("co2" if state.tracer_scope == "shared" else None) for name, state in states.items()
    }
    default = _prepare(tmp_path, request, merged, name="default").prepared
    explicit = _prepare(
        tmp_path, _request(partition_path, restriction="absolute_flux_weighted_mean", flux_tracer="co2"), merged,
        name="explicit",
    ).prepared
    np.testing.assert_array_equal(
        default.retained_prior.arithmetic_covariance.values, explicit.retained_prior.arithmetic_covariance.values
    )


def test_configured_marginals_build_the_linked_model(tmp_path: Path, partition_path: Path, merged) -> None:
    request = _request(partition_path, native_prior=_native_prior(gpp="weibull", ter="weibull"))
    prepared = _prepare(tmp_path, request, merged).prepared
    sector = prepared.retained_prior.mean["source"].values
    np.testing.assert_array_equal(prepared.retained_prior.marginal.values,
                                  np.where(np.isin(sector, ["gpp", "ter"]), "weibull", "lognormal"))
    with pytensor.config.change_flags(floatX="float64"):
        built = build_rhime_co2_o2(prepared_inputs=prepared)
        with built.model:
            draws = pm.sample_prior_predictive(draws=20, random_seed=1051, var_names=["flux_scaling"])
    assert np.isfinite(draws.prior["flux_scaling"].values).all()
    assert built.output_contract.metadata["prior_marginals"]["weibull"] == 6  # three regions each


def test_cli_temporal_preparation_matches_dense_joint_reference(tmp_path, partition_path, merged, monkeypatch):
    """Check fresh acquisition wiring and the saved sum against explicit hourly contrasts."""
    hours = pd.date_range("2020-01-01", "2020-02-01", freq="h", inclusive="left")
    stdev = 0.2
    request = _request(partition_path, temporal_aggregation_stdev=stdev)
    preparation = request["data"]["preparation"]
    for source, ratio in RATIO.items():
        preparation["source_states"][source]["temporal_o2_loading"] = ratio
    transport = {}
    hourly_fields = {}
    calls = []
    for name, data in merged.items():
        options = request["data"]["acquisition"][name]
        options["surface_transport"] = dict.fromkeys(data.flux_data, "time_resolved")
        options["time_resolved"] = True
        if name == "o2":
            options["fp_species"] = "co2"
        site = data.site_data["TOY"]
        # Both tracers use site TOY at midnight, with unequal and staggered rows thereafter.
        times = TIMES["co2"] if name == "co2" else pd.DatetimeIndex(
            [pd.Timestamp("2020-01-16") + pd.Timedelta(hours=h) for h in (0, 1, 4, 7, 10, 13)]
        )
        site = site.assign_coords(time=times)
        values = np.random.default_rng(8 if name == "co2" else 9).uniform(0.5, 2, (len(times), len(LAT), len(LON)))
        site["fp_temporal_aggregation"] = (
            ("temporal_footprint", "time", "lat", "lon", "temporal_lag"), values[None, ..., None],
        )
        site = site.assign_coords(
            temporal_source=list(data.flux_data),
            temporal_source_footprint=("temporal_source", [0] * len(data.flux_data)),
            temporal_lag_count=("temporal_footprint", [1]), temporal_lag=[0],
        )
        flux_data = {key: value.assign_coords(time=times) for key, value in data.flux_data.items()}
        temporal_flux = {key: value.isel(time=0, drop=True).expand_dims(time=hours) for key, value in flux_data.items()}
        transport[name] = replace(data, site_data={"TOY": site}, flux_data=flux_data, temporal_flux_data=temporal_flux)
        response = np.zeros((len(hours), len(times), len(LAT), len(LON)))
        response[hours.get_indexer(times), np.arange(len(times))] = values
        hourly_fields[name] = response.reshape(len(hours), len(times), -1)

    def acquire(*, species, retain_temporal_footprints, **options):
        """Return retained hourly inputs at the real configuration/acquisition boundary."""
        calls.append((species, retain_temporal_footprints, options.get("fp_species")))
        return transport[species]

    monkeypatch.setattr(MergedData, "from_options", staticmethod(acquire))
    params = tmp_path / "linked.json"
    params.write_text(json.dumps(request))
    main(["prepare", "--model", "co2_o2", "--params-file", str(params), "--output-dir", str(tmp_path / "hourly")])
    assert calls == [("co2", True, None), ("o2", True, "co2")]
    got = handoffs.load_preparation(tmp_path / "hourly" / "prepare-manifest.json").prepared
    assert got.provenance["native_preparation"]["temporal_aggregation_stdev"] == stdev
    baseline = _prepare(tmp_path, _request(partition_path), transport, "spatial").prepared
    temporal = got.aggregation_error.covariance.values - baseline.aggregation_error.covariance.values

    lat, lon = np.meshgrid(LAT, LON, indexing="ij")
    lat, lon = lat.ravel(), lon.ravel()
    kernel = stdev**2 * np.exp(-abs(lat[:, None] - lat) / 1.5 - abs(lon[:, None] - lon) / 2)
    co2_count = hourly_fields["co2"].shape[1]
    expected = np.zeros_like(temporal)
    for source, (_, scope, co2_name, o2_name) in STATES.items():
        channel = "o2" if scope == "o2" else "co2"
        inventory = transport[channel].temporal_flux_data[co2_name or o2_name].flux
        scale = abs(inventory.isel(time=0).transpose("lat", "lon").values.ravel()) * 1e6
        responses = np.concatenate(
            (hourly_fields["co2"] * (scope != "o2"), hourly_fields["o2"] * RATIO.get(source, scope == "o2")), axis=1,
        )
        centered = (responses - responses.mean(axis=0)) * scale
        contribution = np.einsum("hrc,cd,hsd->rs", centered, kernel, centered, optimize=True)
        if scope != "shared":
            np.testing.assert_array_equal(contribution[:co2_count, co2_count:], 0.0)
        expected += contribution
    np.testing.assert_allclose(temporal, expected, atol=1e-12)
    assert temporal[0, co2_count] < 0  # shared releases and signed O₂ loadings
    assert temporal[1, co2_count + 1] > 0  # disjoint emission hours are coupled by monthly centering

    row = baseline.observations.isel(observation=slice(co2_count)).indexes["observation"].droplevel("species")
    template = xr.DataArray(
        np.zeros((co2_count, co2_count)), dims=("obs", "col"),
        coords={
            **xr.Coordinates.from_pandas_multiindex(row, "obs"),
            **xr.Coordinates.from_pandas_multiindex(row.set_names(["site_col", "time_col"]), "col"),
        },
    )
    co2_flux = transport["co2"].temporal_flux_data
    kernel_action = SeparableExponentialCovariance(
        transport["co2"].site_data["TOY"].lat, transport["co2"].site_data["TOY"].lon, sigma=stdev,
        latitude_correlation_length=1.5, longitude_correlation_length=2,
    )
    co2_only = temporal_aggregation_covariance(
        template=template, site_data=transport["co2"].site_data, flux_data=co2_flux,
        spatial=dict.fromkeys(co2_flux, kernel_action), observation_units="ppm",
    )
    np.testing.assert_allclose(temporal[:co2_count, :co2_count], co2_only, atol=1e-12)


def test_linked_prior_weighting_excludes_prewindow_transport(tmp_path, partition_path, merged):
    """Extra transport history leaves the window-weighted retained prior unchanged."""
    request = _request(partition_path, restriction="absolute_flux_weighted_mean")
    original = _prepare(tmp_path, request, merged, "original").prepared
    earlier = pd.Timestamp(WINDOW["start_date"]) - pd.Timedelta(hours=3)
    extended = {}
    for name, data in merged.items():
        flux = {}
        for source, inventory in data.flux_data.items():
            first = inventory.isel(time=[0]).assign_coords(time=[pd.Timestamp(WINDOW["start_date"])])
            history = first.assign_coords(time=[earlier])
            history["flux"] = (-1e3 * history.flux * history.lon).assign_attrs(inventory.flux.attrs)
            flux[source] = xr.concat(
                [history, first, inventory.sel(time=inventory.time > first.time.values[0])], "time",
            )
        extended[name] = replace(data, flux_data=flux)
    prepared = _prepare(tmp_path, request, extended, "history").prepared
    xr.testing.assert_allclose(prepared.retained_prior.arithmetic_covariance, original.retained_prior.arithmetic_covariance)
