"""Configured per-source native priors: configuration, joint reduction and staged handoffs.

The synthetic case has three signed sources (FF, GPP, TER) on a 3 x 4 grid
with two native classes and independent sources. GPP and TER share one
class-blocked separable kernel; FF uses a geodesic kernel in one class and
the separable kernel in the other. Every prepared product is checked against
a dense reference assembled here from the defining formulas.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from examples.surface_centered_pilot import acquire_supplied
from openghg_inversions.inversion_data import MergedData, SiteOptions
from openghg_inversions.native_covariance import DEFAULT_EARTH_RADIUS_KM
from openghg_inversions.rhime.co2 import handoffs
from openghg_inversions.rhime.co2.co2_affine_output import load_and_bind_affine_flux_map
from openghg_inversions.rhime.co2.configuration import (
    Co2ModelConfig,
    Co2MultiSourceNativePrior,
    Co2NativePreparationConfig,
    Co2NativePrior,
    Co2PreparationConfig,
)
from openghg_inversions.rhime.co2.execution import load_co2_params, run_co2
from openghg_inversions.utils import areagrid

WINDOW = {"start_date": "2020-01-16", "end_date": "2020-01-17", "domain": "TOY"}
SOURCES = ("ff", "gpp", "ter")  # surface acquisition orders sources by label
LAT = [49.0, 50.0, 51.0]
LON = [-3.0, -2.0, -1.0, 0.0]
SIGMA = {"ff": 0.3, "gpp": 0.5, "ter": 0.4}
MEAN = {"ff": 1.0, "gpp": 1.2, "ter": 0.9}
BIO_LENGTHS = (1.5, 2.5)  # latitude, longitude in degrees
FF_LENGTHS = (1.0, 1.0)
FF_GEODESIC_KM = 150.0


def _surface_inputs() -> tuple[xr.Dataset, xr.Dataset, dict[str, xr.Dataset], xr.Dataset]:
    """Eight releases on a 3 x 4 grid with three signed flux sources."""
    rng = np.random.default_rng(20261113)
    times = pd.date_range("2020-01-16", periods=8, freq="3h")
    grid = {"lat": LAT, "lon": LON}
    shape = (len(LAT), len(LON))
    obs = xr.Dataset(
        {
            "co2": ("time", 402.0 + rng.normal(0.0, 1.0, len(times)), {"units": "ppm"}),
            "co2_repeatability": ("time", np.full(len(times), 0.3), {"units": "ppm"}),
            "co2_variability": ("time", np.full(len(times), 0.2), {"units": "ppm"}),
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
    patterns = {
        "ff": rng.uniform(0.5, 2.0, shape),
        "gpp": -rng.uniform(0.5, 1.5, shape),
        "ter": rng.uniform(0.3, 1.2, shape),
    }
    fluxes = {
        source: xr.Dataset(
            {"flux": (("lat", "lon", "time"), np.repeat(values[..., None], len(times), axis=2) * 1e-6,
                      {"units": "mol / m2 / s"})},
            coords={**grid, "time": times},
        )
        for source, values in patterns.items()
    }
    bc = xr.Dataset(coords={**grid, "height": [10.0], "time": [pd.Timestamp("2020-01-01")]},
                    attrs={"time_period": "1 month"})
    for direction, concentration in zip("nesw", [400.1, 399.8, 400.3, 400.0], strict=True):
        side = "lon" if direction in "ns" else "lat"
        fp[f"particle_locations_{direction}"] = xr.DataArray(
            np.full((1, fp.sizes[side], len(times)), 0.25 / fp.sizes[side]), dims=("height", side, "time"),
            attrs={"units": "1"},
        )
        bc[f"vmr_{direction}"] = xr.DataArray(
            np.full((1, fp.sizes[side], 1), concentration), dims=("height", side, "time"), attrs={"units": "ppm"},
        )
    return obs, fp, fluxes, bc


@pytest.fixture(scope="module")
def merged() -> MergedData:
    """Offline three-source surface acquisition with centered boundary operands."""
    obs, fp, fluxes, bc = _surface_inputs()
    return MergedData(
        site_data={"TOY": acquire_supplied(obs, fp, fluxes, bc)}, flux_data=fluxes, boundary_data=bc,
        site_options=SiteOptions.from_inputs(sites=["TOY"], averaging_period="3h"),
    )


def _partition() -> xr.DataArray:
    """Source-specific regions: FF has three, GPP and TER two each."""
    ff = np.array([[1, 1, 2, 2], [1, 3, 3, 2], [3, 3, 3, 2]])
    bio = np.array([[1, 1, 1, 2], [1, 1, 2, 2], [1, 2, 2, 2]])
    return xr.DataArray(
        np.stack([ff, bio, bio]), dims=("source", "lat", "lon"),
        coords={"source": list(SOURCES), "lat": LAT, "lon": LON}, name="basis",
    )


def _classes() -> xr.DataArray:
    """Two native classes shared by all sources (west 'land' 1, east 'sea' 2)."""
    return xr.DataArray(
        np.array([[1, 1, 1, 2], [1, 1, 2, 2], [1, 1, 2, 2]], dtype=np.int64), dims=("lat", "lon"),
        coords={"lat": LAT, "lon": LON}, name="class_labels",
    )


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Partition, class labels and retained-region files."""
    root = tmp_path_factory.mktemp("multisource")
    paths = {"partition": root / "partition.nc", "classes": root / "classes.nc", "retained": root / "retained.json"}
    _partition().to_dataset().to_netcdf(paths["partition"])
    _classes().to_dataset().to_netcdf(paths["classes"])
    paths["retained"].write_text(json.dumps({"ff": [1, 3], "gpp": [1, 2], "ter": [2]}))
    return paths


def _native_prior(files: dict[str, Path], restriction: str = "bucket", **extra: object) -> dict:
    """The per-source native prior table of the synthetic case."""
    bio = {"latitude_correlation_length": BIO_LENGTHS[0], "longitude_correlation_length": BIO_LENGTHS[1]}
    return {
        "restriction": restriction,
        "class_labels_path": str(files["classes"]),
        "sources": {
            "gpp": {"sigma": SIGMA["gpp"], "mean": MEAN["gpp"], **bio},
            "ter": {"sigma": SIGMA["ter"], "mean": MEAN["ter"], **bio},
            "ff": {
                "sigma": SIGMA["ff"], "mean": MEAN["ff"],
                "latitude_correlation_length": FF_LENGTHS[0], "longitude_correlation_length": FF_LENGTHS[1],
                "geodesic_correlation_length_km": {"1": FF_GEODESIC_KM},
            },
        },
        **extra,
    }


def _request(files: dict[str, Path], native_prior: dict) -> dict:
    """A complete configured CO2 request building a per-source preparation."""
    return {
        "format_version": 1, "recipe": "co2",
        "data": {
            **WINDOW,
            "flux_sources": list(SOURCES),
            "acquisition": {
                "sites": ["TOY"], "averaging_period": "3h",
                "surface_transport": dict.fromkeys(SOURCES, "integrated"),
                "boundary_reference": 400.0, "boundary_reference_units": "ppm", "boundary_mass_tolerance": 1e-6,
            },
            "preparation": {
                "basis": {"partition_path": str(files["partition"])},
                "native_prior": native_prior,
                "aggregation_error_rank": "exact",
            },
        },
        "likelihood": {"kind": "additive_sigma", "no_model_error": True, "fixed_model_mismatch": 0.0},
    }


def _prepare(tmp_path: Path, config: dict, merged: MergedData, name: str) -> Path:
    """Run the configured staged prepare and return its manifest."""
    arguments = Co2PreparationConfig.from_params(load_co2_params(params=config), require_source=True)
    return handoffs.prepare(**arguments.preparation_arguments(), merged_data=merged, output_dir=tmp_path / name)


# ---------------------------------------------------------------------------
# Dense reference
# ---------------------------------------------------------------------------


def _separable(lengths: tuple[float, float], classes: np.ndarray) -> np.ndarray:
    lat, lon = np.meshgrid(LAT, LON, indexing="ij")
    lat, lon = lat.ravel(), lon.ravel()
    kernel = np.exp(-np.abs(lat[:, None] - lat[None]) / lengths[0] - np.abs(lon[:, None] - lon[None]) / lengths[1])
    return kernel * (classes.ravel()[:, None] == classes.ravel()[None])


def _geodesic(length_km: float) -> np.ndarray:
    lat, lon = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing="ij")
    lat, lon = lat.ravel(), lon.ravel()
    haversine = (np.sin((lat[:, None] - lat[None]) / 2) ** 2
                 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2)
    return np.exp(-2 * DEFAULT_EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(haversine, 0, 1))) / length_km)


def _dense_b() -> np.ndarray:
    """Dense native covariance over (source, cell) in acquisition source order."""
    classes = _classes().values
    land = classes.ravel() == 1
    bio = _separable(BIO_LENGTHS, classes)
    ff = _separable(FF_LENGTHS, classes)
    ff[np.ix_(land, land)] = _geodesic(FF_GEODESIC_KM)[np.ix_(land, land)]
    kernels = {"ff": ff, "gpp": bio, "ter": bio}
    n = classes.size
    b = np.zeros((3 * n, 3 * n))
    for i, s in enumerate(SOURCES):
        b[i * n:(i + 1) * n, i * n:(i + 1) * n] = SIGMA[s] ** 2 * kernels[s]
    return b


def _dense_reference(
    merged: MergedData, prepared, restriction: str, partition: xr.DataArray | None = None,
) -> dict[str, np.ndarray]:
    """C_alpha, H_alpha, A and the intercept from the defining dense formulas."""
    inputs = prepared.inv_inputs
    states = inputs.indexes["region"]
    times = inputs.indexes["nmeasure"].get_level_values("time")
    site = merged.site_data["TOY"]
    h = (site.fp_x_flux_sectoral.sel(time=times, source=list(SOURCES))
         .transpose("time", "source", "lat", "lon").values.reshape(len(times), -1))
    b = _dense_b()
    if partition is None:
        partition = _partition()
    if "source" not in partition.dims:
        partition = partition.expand_dims(source=list(SOURCES))
    n = len(LAT) * len(LON)
    pi = np.zeros((len(states), 3 * n))
    flux = {s: merged.flux_data[s].flux.isel(time=0).values.ravel() for s in SOURCES}
    area = areagrid(np.asarray(LAT), np.asarray(LON)).ravel()
    for row, (source, region) in enumerate(states):
        i = SOURCES.index(source)
        layer = partition.sel(source=source).values.ravel()
        cells = layer == np.unique(layer)[region]
        weights = cells * (np.abs(flux[source]) * area if restriction != "bucket" else 1.0)
        pi[row, i * n:(i + 1) * n] = weights
    if restriction == "bucket":
        u = pi.T
        binv_u = np.linalg.solve(b, u)
        pi = np.linalg.solve(u.T @ binv_u, binv_u.T)
    else:
        pi /= pi.sum(axis=1, keepdims=True)
    m = np.concatenate([np.full(n, MEAN[s]) for s in SOURCES])
    c = pi @ b @ pi.T
    lift = b @ pi.T @ np.linalg.inv(c)
    h_alpha = h @ lift
    return {
        "C": c, "H": h_alpha, "A": h @ b @ h.T - h_alpha @ c @ h_alpha.T,
        "intercept": h @ m - h_alpha @ pi @ m, "mean": pi @ m, "lift": lift,
    }


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_multisource_configuration_round_trips(files: dict[str, Path]) -> None:
    calibrated = _native_prior(files, "absolute_flux_weighted_mean",
                               retained_regions_path=str(files["retained"]),
                               calibration={"targets_path": str(files["partition"]), "statistic": "median", "cancellation_floor": 0.0})
    del calibrated["sources"]["gpp"]["sigma"], calibrated["sources"]["ter"]["sigma"]
    for table in (_native_prior(files), calibrated):
        config = Co2PreparationConfig.from_params(_request(files, table), require_source=True)
        prior = config.native.native_prior
        assert isinstance(prior, Co2MultiSourceNativePrior)
        assert Co2MultiSourceNativePrior.from_params(prior.to_params()) == prior
        again = Co2PreparationConfig.from_params(_request(files, prior.to_params()), require_source=True)
        assert again.native.native_prior == prior
    assert prior.sources["gpp"].sigma is None and prior.calibration.statistic == "median"
    assert prior.sources["ff"].geodesic_correlation_length_km == {"1": FF_GEODESIC_KM}
    single = Co2PreparationConfig.from_params(_request(files, {"stdev": 0.2}), require_source=True)
    assert single.native.native_prior == Co2NativePrior(stdev=0.2)


@pytest.mark.parametrize("change,message", [
    ({"stdev": 0.5}, "belongs to the single-field prior"),
    ({"restriction": "nearest"}, "restriction must be one of"),
    ({"retained_regions_path": "r.json"}, "requires restriction = 'absolute_flux_weighted_mean'"),
    ({"ff": None}, "exactly the configured flux_sources"),
    ({"ter": {"mean": 1.0, "latitude_correlation_length": BIO_LENGTHS[0],
              "longitude_correlation_length": BIO_LENGTHS[1]}}, "sources.ter.sigma is required"),
    ({"ff": {"sigma": 0.3, "colour": "red"}}, "Unknown configuration option"),
    ({"calibration": {"targets_path": "t.nc", "statistic": "geometric-mean", "cancellation_floor": 0.0}}, "no source to calibrate"),
    ({"ter": {"latitude_correlation_length": BIO_LENGTHS[0], "longitude_correlation_length": BIO_LENGTHS[1]},
      "calibration": {"targets_path": "t.nc", "statistic": "median"}}, "calibration.cancellation_floor"),
    ({"ter": {"latitude_correlation_length": BIO_LENGTHS[0], "longitude_correlation_length": BIO_LENGTHS[1]},
      "calibration": {"targets_path": "t.nc", "statistic": "median", "cancellation_floor": 1.5}},
     "cancellation_floor must be between 0 and 1"),
    ({"class_labels_path": None}, "requires data.preparation.native_prior.class_labels_path"),
])
def test_multisource_configuration_rejects_inconsistent_options(
    files: dict[str, Path], change: dict, message: str,
) -> None:
    table = _native_prior(files)
    for key, value in change.items():
        if key in SOURCES and value is None:
            del table["sources"][key]
        elif key in SOURCES:
            table["sources"][key] = value
        elif value is None:
            del table[key]
        else:
            table[key] = value
    with pytest.raises((TypeError, ValueError), match=message):
        Co2PreparationConfig.from_params(_request(files, table), require_source=True)


@pytest.mark.parametrize("direct", [False, True])
def test_multisource_configuration_rejects_temporal_aggregation(files: dict[str, Path], direct: bool) -> None:
    """Both the parser and direct Python configuration reject the unsupported term."""
    request = _request(files, _native_prior(files))
    if direct:
        native = Co2PreparationConfig.from_params(request, require_source=True).native
        with pytest.raises(ValueError, match="temporal_aggregation_stdev is not yet available with per-source"):
            dataclasses.replace(native, temporal_aggregation_stdev=0.1)
        return
    request["data"]["preparation"]["temporal_aggregation_stdev"] = 0.1
    with pytest.raises(ValueError, match="temporal_aggregation_stdev is not yet available with per-source"):
        Co2PreparationConfig.from_params(request, require_source=True)


def test_native_preparation_parser_needs_flux_sources_only_for_per_source_priors(files: dict[str, Path]) -> None:
    def preparation(native_prior: dict) -> dict:
        """A fresh preparation table; the parser consumes it."""
        return {"basis": {"partition_path": str(files["partition"])}, "native_prior": native_prior}

    shared = Co2NativePreparationConfig.from_params(preparation({"stdev": 0.2}), domain="TOY", use_bc=True)
    assert shared.native_prior == Co2NativePrior(stdev=0.2)
    with pytest.raises(ValueError, match="sources requires the configured flux_sources"):
        Co2NativePreparationConfig.from_params(preparation(_native_prior(files)), domain="TOY", use_bc=True)


def test_single_field_options_reject_multisource_keys(files: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="requires per-source priors"):
        Co2PreparationConfig.from_params(_request(files, {"stdev": 0.2, "restriction": "bucket"}))


@pytest.mark.parametrize("template", ["co2.toml", "co2_fixed_ou.toml"])
@pytest.mark.parametrize("example", ["E-r07", "geodesic"])
def test_template_multisource_examples_parse(template: str, example: str) -> None:
    import tomllib

    from openghg_inversions.rhime.co2 import co2_config_templates

    lines = co2_config_templates()[template].read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"# Per-source native priors ({example}"))
    block = []
    for line in lines[start + 1:]:
        if not line.startswith("#"):
            break
        block.append(line.removeprefix("#").removeprefix(" "))
    prior = Co2MultiSourceNativePrior.from_params(tomllib.loads("\n".join(block))["data"]["preparation"]["native_prior"])
    gpp, ter = prior.sources["co2_BASE_GPP"], prior.sources["co2_BASE_TER"]
    if example == "E-r07":
        assert prior.calibration is not None and gpp.sigma is None and ter.sigma is None
        assert (gpp.latitude_correlation_length, gpp.longitude_correlation_length) == (3.0, 6.0)
        assert (ter.latitude_correlation_length, ter.longitude_correlation_length) == (3.0, 6.0)
        ff = prior.sources["co2_BASE_FF"]
        assert (ff.latitude_correlation_length, ff.longitude_correlation_length) == (1.0, 2.5)
    else:
        assert gpp.geodesic_correlation_length_km == {"1": 500.0}
        assert prior.sources["co2_BASE_FF"].geodesic_correlation_length_km == {"1": 200.0}


# ---------------------------------------------------------------------------
# Joint reduction against the dense reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("restriction", ["bucket", "absolute_flux_weighted_mean"])
def test_multisource_prepare_matches_dense_reference(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], restriction: str,
) -> None:
    manifest = _prepare(tmp_path, _request(files, _native_prior(files, restriction)), merged, restriction)
    prepared = handoffs.load_preparation(manifest).prepared
    inputs = prepared.inv_inputs
    assert list(inputs.indexes["region"].names) == ["source", "region_in_source"]
    # Bucket states number each source's partition labels from zero.
    assert list(inputs.indexes["region"]) == [("ff", 0), ("ff", 1), ("ff", 2), ("gpp", 0), ("gpp", 1),
                                              ("ter", 0), ("ter", 1)]
    # Outer-flux fixed_sources selects by this state label of the prepared prior.
    assert inputs.alpha_prior_mean.source.dims == ("region",)
    expected = _dense_reference(merged, prepared, restriction)
    covariance = inputs.alpha_prior_covariance.values
    np.testing.assert_allclose(covariance, expected["C"], rtol=1e-9, atol=1e-12)
    # Sources are independent: every cross-source block of C_alpha is zero.
    source = inputs.source.values
    assert np.abs(covariance[source[:, None] != source[None, :]]).max() < 1e-14
    np.testing.assert_allclose(inputs.H.values, expected["H"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(inputs.aggregation_error_covariance.values, expected["A"], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(inputs.fixed_prior_contribution.values, expected["intercept"], rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(inputs.alpha_prior_mean.values, expected["mean"], rtol=1e-12)

    record = prepared.provenance["native_preparation"]
    assert record["native_source_priors"]["type"] == "IndependentSourceCovariance"
    assert record["native_source_priors"]["sources"]["ff"]["kernel"] == "class_mixed_geodesic_exponential"
    assert record["native_source_priors"]["sources"]["gpp"]["sigma"] == SIGMA["gpp"]
    assert record["restriction"] == restriction
    assert Co2MultiSourceNativePrior.from_params(record["native_prior"]) == Co2MultiSourceNativePrior.from_params(
        _native_prior(files, restriction))

    folder = manifest.parent
    bound = load_and_bind_affine_flux_map(folder / "affine-flux-map.nc", folder / "prepared-inputs.nc")
    assert bound.artifact.source_provenance["native_prior"]["restriction"] == restriction
    # The affine map evaluates E[x | alpha] = m + U_* (alpha - Pi m) for the retained state.
    alpha = (xr.ones_like(inputs.alpha_prior_mean) * 1.3).assign_attrs(units="1")
    native = bound.state_to_native(alpha).transpose("native_source", "lat", "lon").values.ravel()
    m = np.concatenate([np.full(len(LAT) * len(LON), MEAN[s]) for s in SOURCES])
    np.testing.assert_allclose(native, m + expected["lift"] @ (1.3 - expected["mean"]), rtol=1e-8, atol=1e-10)


def _with_sectoral_response(merged: MergedData, scale: float, units: str | None) -> MergedData:
    """Re-express the sectoral response with the given scale and units (None drops them)."""
    site = merged.site_data["TOY"]
    response = site.fp_x_flux_sectoral * scale
    response.attrs = {key: value for key, value in site.fp_x_flux_sectoral.attrs.items() if key != "units"}
    if units is not None:
        response.attrs["units"] = units
    return dataclasses.replace(merged, site_data={"TOY": site.assign(fp_x_flux_sectoral=response)})


def test_sectoral_response_units_must_share_the_observation_scale(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    # Physically identical, but concatenation would keep one site's scale for every row.
    ppb = _with_sectoral_response(merged, 1e3, "1e-9")
    with pytest.raises(ValueError, match="fp_x_flux_sectoral.attrs.units must have the same numeric scale"):
        _prepare(tmp_path, _request(files, _native_prior(files)), ppb, "ppb")


def test_sectoral_response_without_units_inherits_observation_units(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    unitless = _with_sectoral_response(merged, 1.0, None)
    manifest = _prepare(tmp_path, _request(files, _native_prior(files)), unitless, "unitless")
    assert handoffs.load_preparation(manifest).prepared.inv_inputs.H.attrs["units"] == "1e-06"


@pytest.mark.parametrize("restriction", ["bucket", "absolute_flux_weighted_mean"])
def test_reduced_products_do_not_inherit_operand_metadata(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], restriction: str,
) -> None:
    # Newer xarray (2026.9; not 2025.9) keeps the first operand's attrs through
    # dot and arithmetic by default. Pi's Boolean provenance flags then reached the
    # prepared artifact, which NetCDF cannot store; keep_attrs=True reproduces
    # that default on older xarray.
    with xr.set_options(keep_attrs=True):
        manifest = _prepare(tmp_path, _request(files, _native_prior(files, restriction)), merged, restriction)
    inputs = handoffs.load_preparation(manifest).prepared.inv_inputs
    assert dict(inputs.alpha_prior_mean.attrs) == {"mathematical_name": "Pi m", "units": "1"}
    covariance_attrs = dict(inputs.alpha_prior_covariance.attrs)
    assert set(covariance_attrs) == {
        "mathematical_name", "units", "estimated_reciprocal_condition_number", "condition_number_norm",
    }
    assert covariance_attrs["mathematical_name"] == "C_alpha"
    assert dict(inputs.H.attrs) == {"mathematical_name": "H_alpha", "definition": "H U_*", "units": "1e-06"}
    assert dict(inputs.fixed_prior_contribution.attrs) == {
        "mathematical_name": "H m - H_alpha Pi m", "units": "1e-06",
    }


def test_multisource_resources_are_protected_from_outputs(files: dict[str, Path], tmp_path: Path) -> None:
    """Class, region and calibration files join the consumed paths the output guards protect."""
    targets = tmp_path / "targets.nc"
    table = _native_prior(files, "absolute_flux_weighted_mean", retained_regions_path=str(files["retained"]),
                          calibration={"targets_path": str(targets), "statistic": "geometric-mean", "cancellation_floor": 0.0})
    del table["sources"]["gpp"]["sigma"]
    native = Co2PreparationConfig.from_params(load_co2_params(params=_request(files, table))).native
    assert native is not None
    assert set(native.resource_paths()) == {
        files[name].resolve() for name in ("partition", "classes", "retained")
    } | {targets.resolve()}


@pytest.mark.parametrize("reversed_selection", [False, True])
def test_retained_regions_marginalize_the_others(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
    reversed_selection: bool,
) -> None:
    """Retained states keep their regions' identities, whatever order a caller selects them in."""
    if reversed_selection:
        from openghg_inversions.rhime.co2.co2_native_preparation import MultiSourceNativeResources

        load = MultiSourceNativeResources.load

        def reversed_load(prior):
            """Pass the loaded selections to the public constructor in reverse order."""
            loaded = load(prior)
            selection = {source: tuple(reversed(labels)) for source, labels in loaded.retained_regions.items()}
            return MultiSourceNativeResources(loaded.class_labels, selection, loaded.calibration_targets)

        monkeypatch.setattr(MultiSourceNativeResources, "load", staticmethod(reversed_load))
    table = _native_prior(files, "absolute_flux_weighted_mean", retained_regions_path=str(files["retained"]))
    prepared = handoffs.load_preparation(_prepare(tmp_path, _request(files, table), merged, "retained")).prepared
    inputs = prepared.inv_inputs
    assert list(inputs.indexes["region"]) == [("ff", 0), ("ff", 2), ("gpp", 0), ("gpp", 1), ("ter", 1)]
    expected = _dense_reference(merged, prepared, "absolute_flux_weighted_mean")
    np.testing.assert_allclose(inputs.alpha_prior_covariance.values, expected["C"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(inputs.H.values, expected["H"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(inputs.aggregation_error_covariance.values, expected["A"], rtol=1e-7, atol=1e-10)
    assert prepared.provenance["native_preparation"]["native_source_priors"]["sources"]["ter"]["retained_states"] == 1


def test_flux_before_the_window_does_not_change_the_prior(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    """Transport-support intervals ending at the window start do not enter the prior flux mean."""
    def with_earlier_interval(dataset: xr.Dataset) -> xr.Dataset:
        """Prepend a very different flux interval ending at the window start."""
        # A spatial pattern: a uniform rescaling would leave normalized restriction weights unchanged.
        pattern = xr.DataArray(np.arange(1.0, 13.0).reshape(3, 4) ** 2, dims=("lat", "lon"))
        earlier = (dataset.isel(time=[0]) * pattern).assign_coords(time=[pd.Timestamp("2020-01-15T21:00")])
        earlier.flux.attrs = dataset.flux.attrs
        return xr.concat([earlier, dataset], dim="time")

    extended = dataclasses.replace(
        merged, flux_data={source: with_earlier_interval(data) for source, data in merged.flux_data.items()},
    )
    table = _native_prior(files, "absolute_flux_weighted_mean")
    covariances = [
        handoffs.load_preparation(_prepare(tmp_path, _request(files, table), data, name)).prepared
        .inv_inputs.alpha_prior_covariance.values
        for data, name in ((merged, "window"), (extended, "extended"))
    ]
    np.testing.assert_allclose(covariances[1], covariances[0], rtol=1e-12, atol=0)


def test_partial_inventory_intervals_are_weighted_by_overlap(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    """A four-hour window uses three hours of one slice and one hour of the next."""
    pattern = xr.DataArray(np.arange(1.0, 13.0).reshape(3, 4) ** 2, dims=("lat", "lon"))
    fluxes = {source: data.isel(time=slice(0, 2)) for source, data in merged.flux_data.items()}
    gpp = fluxes["gpp"].flux
    first = gpp.isel(time=0, drop=True)
    second = gpp.isel(time=1, drop=True) * pattern
    changing = xr.concat([first, second], dim=gpp.time).assign_attrs(gpp.attrs)
    weighted = ((3 * first + second) / 4).expand_dims(time=gpp.time).assign_attrs(gpp.attrs)
    site_data = {"TOY": merged.site_data["TOY"].isel(time=slice(0, 2))}
    config = _request(files, _native_prior(files, "absolute_flux_weighted_mean"))
    config["data"]["end_date"] = "2020-01-16T04:00:00"
    covariances = []
    for name, flux in (("changing", changing), ("weighted", weighted)):
        candidate = dataclasses.replace(
            merged, site_data=site_data, flux_data={**fluxes, "gpp": flux.to_dataset(name="flux")},
        )
        manifest = _prepare(tmp_path, config, candidate, name)
        covariances.append(handoffs.load_preparation(manifest).prepared.inv_inputs.alpha_prior_covariance.values)
    np.testing.assert_allclose(covariances[0], covariances[1], rtol=1e-12, atol=0)


def test_inventory_dataset_cadence_prevents_extrapolation_across_a_gap(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    """A source's dataset-level monthly cadence leaves a missing month uncovered."""
    times = pd.to_datetime(["2020-01-01", "2020-03-01"])
    fluxes = {
        source: ds.isel(time=slice(0, 2)).assign_coords(time=times)
        for source, ds in merged.flux_data.items()
    }
    fluxes["gpp"] = fluxes["gpp"].assign_attrs(time_period="monthly")
    site = merged.site_data["TOY"]
    site = site.assign_coords(time=site.time + np.timedelta64(31, "D"))
    candidate = dataclasses.replace(merged, site_data={"TOY": site}, flux_data=fluxes)
    config = _request(files, _native_prior(files, "absolute_flux_weighted_mean"))
    config["data"].update(start_date="2020-02-01", end_date="2020-03-01")
    with pytest.raises(ValueError, match=r"No prior flux interval overlaps.*source\(s\) \['gpp'\]"):
        _prepare(tmp_path, config, candidate, "missing-month")


@pytest.mark.parametrize("geodesic", [False, True])
def test_calibrated_amplitudes_meet_the_geometric_mean_anchor(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], geodesic: bool,
) -> None:
    """Each source is calibrated against the kernel it is given, geodesic classes included."""
    classes = _classes()
    weights = xr.DataArray(
        np.stack([(classes.values == 1) * 1.0, (classes.values == 2) * 1.0]) * areagrid(
            np.asarray(LAT), np.asarray(LON))[None],
        dims=("functional", "lat", "lon"), coords={"functional": ["west", "east"], "lat": LAT, "lon": LON},
    )
    # Relative targets; GPP and TER fluxes have one sign, so the scale is |total|.
    target = xr.DataArray([[0.5, 0.3], [0.4, 0.6]], dims=("source", "functional"),
                          coords={"source": ["gpp", "ter"], "functional": ["west", "east"]})
    path = tmp_path / "targets.nc"
    xr.Dataset({"functional_weights": weights, "target_relative_sd": target}).to_netcdf(path)
    table = _native_prior(files, calibration={"targets_path": str(path), "statistic": "geometric-mean", "cancellation_floor": 0.0})
    del table["sources"]["gpp"]["sigma"], table["sources"]["ter"]["sigma"]
    kernel = _separable(BIO_LENGTHS, classes.values)
    if geodesic:
        for source in ("gpp", "ter"):
            table["sources"][source]["geodesic_correlation_length_km"] = {"1": 250.0}
        land = classes.values.ravel() == 1
        kernel[np.ix_(land, land)] = _geodesic(250.0)[np.ix_(land, land)]
    prepared = handoffs.load_preparation(_prepare(tmp_path, _request(files, table), merged, "calibrated")).prepared
    record = prepared.provenance["native_preparation"]
    for source in ("gpp", "ter"):
        q = weights.values.reshape(2, -1) * merged.flux_data[source].flux.isel(time=0).values.ravel()
        unit_sd = np.sqrt(np.einsum("fi,ij,fj->f", q, kernel, q))
        target_sd = target.sel(source=source).values * np.abs(q.sum(axis=1))
        sigma = float(np.exp(np.mean(np.log(target_sd / unit_sd))))
        assert record["native_source_priors"]["sources"][source]["sigma"] == pytest.approx(sigma, rel=1e-10)
        assert record["native_source_priors"]["sources"][source]["sigma_origin"] == "calibrated"
        assert record["calibration"]["sources"][source]["sigma"] == pytest.approx(sigma, rel=1e-10)
    assert record["native_source_priors"]["sources"]["ff"]["sigma_origin"] == "configured"


def test_diagnostic_only_calibration_targets_are_saved_as_null(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    """A missing target is diagnostic-only; its NaN ratio is saved as null beside its status."""
    weights = xr.DataArray(
        np.stack([(_classes().values == label) * 1.0 for label in (1, 2)]) * areagrid(
            np.asarray(LAT), np.asarray(LON))[None],
        dims=("functional", "lat", "lon"), coords={"functional": ["west", "east"], "lat": LAT, "lon": LON},
    )
    target = xr.DataArray([[0.5, np.nan]], dims=("source", "functional"),
                          coords={"source": ["gpp"], "functional": ["west", "east"]})
    path = tmp_path / "targets.nc"
    xr.Dataset({"functional_weights": weights, "target_relative_sd": target}).to_netcdf(path)
    table = _native_prior(files, calibration={"targets_path": str(path), "statistic": "median", "cancellation_floor": 0.0})
    del table["sources"]["gpp"]["sigma"]
    prepared = handoffs.load_preparation(_prepare(tmp_path, _request(files, table), merged, "diagnostic")).prepared
    record = prepared.provenance["native_preparation"]["calibration"]["sources"]["gpp"]
    assert record["functionals"] == ["west", "east"]
    assert record["status"][1] == "diagnostic"
    assert record["achieved_to_target_ratio"][0] == pytest.approx(1.0)
    assert record["achieved_to_target_ratio"][1] is None
    # The diagnostic-only country still reports the SD the fitted prior implies.
    assert record["target_sd"][1] is None and record["achieved_sd"][1] > 0.0
    assert record["achieved_sd"][0] == pytest.approx(record["target_sd"][0])


def test_source_labelled_functional_weights_are_selected_per_source(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    """Each source is calibrated with its own weights from a source-labelled targets file."""
    classes = _classes()
    area = areagrid(np.asarray(LAT), np.asarray(LON))[None]
    west_east = np.stack([(classes.values == 1) * 1.0, (classes.values == 2) * 1.0]) * area
    by_row = np.stack([np.isin(np.arange(3), [0])[:, None] * np.ones((3, 4)),
                       np.isin(np.arange(3), [1, 2])[:, None] * np.ones((3, 4))]) * area
    weights = xr.DataArray(
        np.stack([west_east, by_row]), dims=("source", "functional", "lat", "lon"),
        coords={"source": ["gpp", "ter"], "functional": ["a", "b"], "lat": LAT, "lon": LON},
    )
    target = xr.DataArray([[0.5, 0.3], [0.4, 0.6]], dims=("source", "functional"),
                          coords={"source": ["gpp", "ter"], "functional": ["a", "b"]})
    path = tmp_path / "targets.nc"
    xr.Dataset({"functional_weights": weights, "target_relative_sd": target}).to_netcdf(path)
    table = _native_prior(files, calibration={"targets_path": str(path), "statistic": "geometric-mean", "cancellation_floor": 0.0})
    del table["sources"]["gpp"]["sigma"], table["sources"]["ter"]["sigma"]
    prepared = handoffs.load_preparation(_prepare(tmp_path, _request(files, table), merged, "per-source")).prepared
    record = prepared.provenance["native_preparation"]["native_source_priors"]["sources"]
    kernel = _separable(BIO_LENGTHS, classes.values)
    for source in ("gpp", "ter"):
        q = weights.sel(source=source).values.reshape(2, -1) * merged.flux_data[source].flux.isel(time=0).values.ravel()
        unit_sd = np.sqrt(np.einsum("fi,ij,fj->f", q, kernel, q))
        target_sd = target.sel(source=source).values * np.abs(q.sum(axis=1))
        sigma = float(np.exp(np.mean(np.log(target_sd / unit_sd))))
        assert record[source]["sigma"] == pytest.approx(sigma, rel=1e-10)


def test_multisource_preparation_samples_through_the_runner(
    merged: MergedData, files: dict[str, Path],
) -> None:
    config = _request(files, _native_prior(files))
    config["sampling"] = {"draws": 20, "tune": 20, "chains": 1, "progressbar": False, "random_seed": 3}
    config["outputs"] = {"output_format": "none"}
    result = run_co2(params=config, merged_data=merged)
    posterior = result.idata["posterior"]
    assert posterior.sizes["draw"] == 20
    state = next(name for name in posterior.data_vars if "region" in posterior[name].dims)
    assert posterior[state].sizes["region"] == 7


def test_single_field_route_matches_the_direct_reduction(tmp_path: Path) -> None:
    """The shared prior agrees with direct reduction to floating-point precision."""
    from examples.surface_centered_pilot import surface_inputs
    from openghg_inversions.basis import PreserveBucketProlongation, prepare_basis
    from openghg_inversions.coherent_reduction import reduce_native_gaussian
    from openghg_inversions.inversion_data import select_boundary_representation
    from openghg_inversions.inversion_data.observation_errors import prepare_observation_errors
    from openghg_inversions.native_covariance import SeparableExponentialCovariance
    from openghg_inversions.native_flux import resolve_runtime_flux
    from openghg_inversions.rhime.co2 import prepare_co2_inputs
    from openghg_inversions.rhime.preparation import (
        assemble_inputs, build_sensitivities, filter_observations, resolve_basis_inputs,
    )

    obs, fp, fluxes, bc = surface_inputs()
    pilot = MergedData(
        site_data={"TOY": acquire_supplied(obs, fp, fluxes, bc)}, flux_data=fluxes, boundary_data=bc,
        site_options=SiteOptions.from_inputs(sites=["TOY"], averaging_period="3h"),
    )
    partition = tmp_path / "partition.nc"
    xr.ones_like(fluxes["fossil"].flux.isel(time=0, drop=True), dtype=int).rename("basis").to_dataset().to_netcdf(
        partition)
    config = _request({"partition": partition}, {"stdev": 0.2, "mean": 1.1, "correlation_length": 1.0})
    config["data"]["flux_sources"] = ["biosphere", "fossil"]
    config["data"]["acquisition"]["surface_transport"] = {"biosphere": "integrated", "fossil": "integrated"}
    resolved = Co2PreparationConfig.from_params(load_co2_params(params=config), require_source=True)
    prepared = handoffs.load_preparation(
        handoffs.prepare(**resolved.preparation_arguments(), merged_data=pilot, output_dir=tmp_path / "p")
    ).prepared

    native = resolved.native
    site_data = select_boundary_representation(pilot.site_data, "ordinary")
    filtered, site_options = filter_observations(site_data, pilot.site_options, filters=None)
    filtered = prepare_observation_errors(filtered, averaging_error=True)
    basis = prepare_basis(
        site_data=filtered, runtime_flux=resolve_runtime_flux(pilot.flux_data, explicit_surface=True),
        domain="TOY", start_date=WINDOW["start_date"],
        basis_algorithm=native.basis.basis_algorithm, nbasis=native.basis.nbasis,
        fix_outer_regions=False, **resolve_basis_inputs(native.basis),
    )
    canonical = assemble_inputs(
        build_sensitivities(filtered, basis, flux_sources=("biosphere", "fossil"), multisector=False),
        basis, site_options=site_options, domain="TOY", start_date=WINDOW["start_date"], use_bc=True,
    )
    sensitivity = (
        filtered["TOY"].fp_x_flux.reset_coords(drop=True).rename(time="observation")
        .drop_vars("observation").assign_coords(
            xr.Coordinates.from_pandas_multiindex(canonical.inv_inputs.indexes["nmeasure"], "observation")
        ).assign_attrs(units=canonical.inv_inputs.mf.attrs["units"])
    )
    mean = xr.full_like(sensitivity.isel(observation=0, drop=True), 1.1).assign_attrs(units="1")
    reduction = reduce_native_gaussian(
        covariance=SeparableExponentialCovariance(sensitivity.lat, sensitivity.lon, sigma=0.2, correlation_length=1.0),
        strategy=PreserveBucketProlongation(basis.operator.basis_matrix), state_dim=basis.operator.meta.state_dim,
        native_mean=mean, native_sensitivity=sensitivity, observation_dim="observation",
    )
    direct = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=None)
    for name in ("H", "alpha_prior_mean", "alpha_prior_covariance", "fixed_prior_contribution",
                 "aggregation_error_covariance"):
        np.testing.assert_allclose(
            prepared.inv_inputs[name].values, direct.inv_inputs[name].values, rtol=1e-14, atol=1e-15,
        )
    for name in ("mf", "mf_error", "H_bc"):
        np.testing.assert_array_equal(prepared.inv_inputs[name].values, direct.inv_inputs[name].values)
    assert prepared.provenance["native_preparation"]["native_prior"] == {
        "stdev": 0.2, "mean": 1.1, "correlation_length": 1.0,
        "latitude_correlation_length": None, "longitude_correlation_length": None,
    }


# ---------------------------------------------------------------------------
# Review follow-ups: shared kernels, zero-flux regions, shared and generated bases
# ---------------------------------------------------------------------------


def _dense_action(covariance) -> np.ndarray:
    """Materialize a multisource covariance action on the synthetic grid."""
    n = len(LAT) * len(LON)
    identity = xr.DataArray(
        np.eye(3 * n).reshape(3, len(LAT), len(LON), 3 * n), dims=("native_source", "lat", "lon", "column"),
        coords={"native_source": list(SOURCES), "lat": LAT, "lon": LON},
    )
    return covariance.apply(identity).transpose("native_source", "lat", "lon", "column").values.reshape(3 * n, 3 * n)


def _geodesic_biosphere_prior(files: dict[str, Path]) -> Co2MultiSourceNativePrior:
    table = _native_prior(files)
    for source in ("gpp", "ter"):
        table["sources"][source]["geodesic_correlation_length_km"] = {"1": 250.0}
    return Co2MultiSourceNativePrior.from_params(table)


def test_identical_geodesic_kernels_share_one_action(files: dict[str, Path]) -> None:
    """GPP and TER with the same geodesic kernel and classes share one dense factor and stay independent."""
    from openghg_inversions.rhime.co2.co2_native_preparation import _source_covariance, _unit_source_actions

    prior = _geodesic_biosphere_prior(files)
    classes = _classes()
    lat, lon = classes["lat"], classes["lon"]
    unit = _unit_source_actions(prior, SOURCES, dict.fromkeys(SOURCES, classes), lat, lon)
    assert unit["gpp"] is unit["ter"] and unit["ff"] is not unit["gpp"]
    b = _dense_action(_source_covariance(prior, SOURCES, SIGMA, unit))
    land = classes.values.ravel() == 1
    bio = _separable(BIO_LENGTHS, classes.values)
    bio[np.ix_(land, land)] = _geodesic(250.0)[np.ix_(land, land)]
    n = classes.size
    np.testing.assert_allclose(b[n:2 * n, n:2 * n], SIGMA["gpp"] ** 2 * bio, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(b[2 * n:, 2 * n:], SIGMA["ter"] ** 2 * bio, rtol=1e-12, atol=1e-15)
    assert np.abs(b[n:2 * n, 2 * n:]).max() == 0.0


def test_geodesic_kernels_with_different_class_labels_are_not_shared(files: dict[str, Path]) -> None:
    from openghg_inversions.rhime.co2.co2_native_preparation import _unit_source_actions

    prior = _geodesic_biosphere_prior(files)
    classes = _classes()
    swapped = classes.copy(data=np.where(classes.values == 1, 2, 1))
    unit = _unit_source_actions(
        prior, SOURCES, {"ff": classes, "gpp": classes, "ter": swapped}, classes["lat"], classes["lon"],
    )
    assert unit["gpp"] is not unit["ter"]
    np.testing.assert_array_equal(unit["ter"].class_labels.values, swapped.values)


def test_zero_flux_regions_are_reported_by_source_and_label(merged: MergedData) -> None:
    from openghg_inversions.basis.basis_functions import basis_functions_from_flat_basis
    from openghg_inversions.rhime.co2.co2_native_preparation import _flux_weighted_restriction

    shared = _partition().sel(source="ff", drop=True)
    flux = xr.concat([merged.flux_data[s].flux.isel(time=0, drop=True) for s in SOURCES],
                     dim=xr.IndexVariable("source", list(SOURCES)))
    flux = flux.where(~((flux.source == "ter") & (shared == 3)), 0.0)  # TER has no flux in region 3
    basis = basis_functions_from_flat_basis(flux=flux, basis_flat=dict.fromkeys(SOURCES, shared))
    grid = xr.Dataset(coords={"lat": flux["lat"], "lon": flux["lon"]})
    native = flux.rename(source="native_source")
    with pytest.raises(ValueError, match=r"\{'ter': \[3\]\}.*retained_regions_path"):
        _flux_weighted_restriction(basis.operator, native, None, grid)
    restriction = _flux_weighted_restriction(basis.operator, native, {"ter": (1, 2)}, grid)
    assert [state for state in restriction.indexes["region"] if state[0] == "ter"] == [("ter", 0), ("ter", 1)]


@pytest.mark.parametrize("restriction", ["bucket", "absolute_flux_weighted_mean"])
def test_shared_partition_is_repeated_per_source(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], restriction: str,
) -> None:
    shared = _partition().sel(source="ff", drop=True)
    path = tmp_path / "shared.nc"
    shared.to_dataset().to_netcdf(path)
    config = _request(files, _native_prior(files, restriction))
    config["data"]["preparation"]["basis"] = {"partition_path": str(path)}
    prepared = handoffs.load_preparation(_prepare(tmp_path, config, merged, "shared")).prepared
    inputs = prepared.inv_inputs
    assert list(inputs.indexes["region"]) == [(s, r) for s in SOURCES for r in range(3)]
    expected = _dense_reference(merged, prepared, restriction, partition=shared)
    np.testing.assert_allclose(inputs.alpha_prior_covariance.values, expected["C"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(inputs.H.values, expected["H"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(inputs.aggregation_error_covariance.values, expected["A"], rtol=1e-7, atol=1e-10)


def test_generated_basis_is_repeated_per_source(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One partition fitted to the sector magnitudes supplies each source's states."""
    from openghg_inversions.basis import _wrapper
    from openghg_inversions.basis.basis_functions import BASIS_ARTIFACT_SOURCE_ATTR

    basis_from_weights = _wrapper.basis_from_weights
    fitted_weights = []

    def record_weights(weights, *args, **kwargs):
        """Record the actual weights without replacing the fitting algorithm."""
        fitted_weights.append(weights)
        return basis_from_weights(weights, *args, **kwargs)

    monkeypatch.setattr(_wrapper, "basis_from_weights", record_weights)
    site = merged.site_data["TOY"].drop_vars("fp")
    response_only = dataclasses.replace(merged, site_data={"TOY": site})
    config = _request(files, _native_prior(files))
    config["data"]["preparation"]["basis"] = {"algorithm": "quadtree", "nbasis": 4}
    prepared = handoffs.load_preparation(_prepare(tmp_path, config, response_only, "generated")).prepared
    expected_weights = abs(site.fp_x_flux_sectoral).sum("source").mean("time").transpose("lat", "lon")
    assert len(fitted_weights) == 1
    xr.testing.assert_allclose(fitted_weights[0], expected_weights)
    operator = prepared.basis_functions.operator
    assert operator.source_labels == SOURCES
    layers = [operator.basis_flat[s].values for s in SOURCES]
    assert all(np.array_equal(layers[0], layer) for layer in layers[1:])
    regions = np.unique(layers[0]).size
    assert prepared.inv_inputs.sizes["region"] == 3 * regions
    assert prepared.basis_functions.metadata[BASIS_ARTIFACT_SOURCE_ATTR] == "generated"
    expected = _dense_reference(merged, prepared, "bucket", partition=operator.basis_flat[SOURCES[0]])
    np.testing.assert_allclose(prepared.inv_inputs.H.values, expected["H"], rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------
# State labels that the outer-flux option selects by
# ---------------------------------------------------------------------------


def _fixed_outer_basis(tmp_path: Path) -> dict:
    """A generated basis with the east column as one fixed outer region."""
    outer_regions = tmp_path / "outer_regions.nc"
    # Label 1, the largest, is the inner region.
    labels = xr.DataArray(np.where(np.array(LON)[None, :] > -0.5, 0, 1).repeat(len(LAT), axis=0),
                          dims=("lat", "lon"), coords={"lat": LAT, "lon": LON}, name="region")
    labels.to_dataset().to_netcdf(outer_regions)
    return {"algorithm": "quadtree", "nbasis": 2, "fix_outer_regions": True, "outer_regions_path": str(outer_regions)}


def test_fixed_outer_basis_labels_the_prepared_prior(tmp_path: Path, merged: MergedData) -> None:
    """A fixed-outer basis labels its states, and the labels reach the reloaded prior."""
    config = _request({"partition": tmp_path / "unused.nc"}, {"stdev": 0.2, "correlation_length": 1.0})
    config["data"]["preparation"]["basis"] = _fixed_outer_basis(tmp_path)
    prepared = handoffs.load_preparation(_prepare(tmp_path, config, merged, "fixed_outer")).prepared
    mean = prepared.inv_inputs.alpha_prior_mean
    inner = mean.sizes["region"] - 1
    assert mean.basis_group.dims == mean.dims
    assert mean.basis_group.values.tolist() == ["outer"] + ["inner"] * inner
    assert mean.basis_partition.values.tolist() == ["fixed_outer"] + ["inner"] * inner


@pytest.mark.parametrize("restriction", ["bucket", "absolute_flux_weighted_mean"])
def test_fixed_outer_basis_labels_per_source_states(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], restriction: str,
) -> None:
    """Per-source priors repeat the fixed-outer groups for every source through either restriction."""
    config = _request(files, _native_prior(files, restriction))
    config["data"]["preparation"]["basis"] = _fixed_outer_basis(tmp_path)
    prepared = handoffs.load_preparation(_prepare(tmp_path, config, merged, restriction)).prepared
    mean = prepared.inv_inputs.alpha_prior_mean
    groups = prepared.basis_functions.operator.basis_matrix.basis_group.values.tolist()
    per_source = len(groups) // len(SOURCES)
    assert groups == (["outer"] + ["inner"] * (per_source - 1)) * len(SOURCES)
    assert mean.basis_group.values.tolist() == groups
    assert mean.source.values.tolist() == [source for source in SOURCES for _ in range(per_source)]


def test_seeded_fixed_outer_basis_repeats_per_source_states(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A configured basis seed reaches the shared fixed-outer fit and gives the same labelled per-source states."""
    import openghg_inversions.basis._functions as basis_module

    seeds = []
    quadtree = basis_module.quadtree_basis_from_weights

    def recording_quadtree(*args, seed=None, **kwargs):
        seeds.append(seed)
        return quadtree(*args, seed=seed, **kwargs)

    monkeypatch.setattr(basis_module, "quadtree_basis_from_weights", recording_quadtree)
    config = _request(files, _native_prior(files, "bucket"))
    config["data"]["preparation"]["basis"] = {**_fixed_outer_basis(tmp_path), "seed": 7}
    arguments = Co2PreparationConfig.from_params(load_co2_params(params=config), require_source=True)
    arguments = arguments.preparation_arguments()
    operators = [
        handoffs.load_preparation(
            handoffs.prepare(**arguments, merged_data=merged, output_dir=tmp_path / f"seeded_{run}")
        ).prepared.basis_functions.operator
        for run in range(2)
    ]

    assert seeds == [7, 7]
    first, second = (operator.basis_matrix for operator in operators)
    xr.testing.assert_equal(first, second)
    groups = first.basis_group.values.tolist()
    per_source = len(groups) // len(SOURCES)
    assert groups == (["outer"] + ["inner"] * (per_source - 1)) * len(SOURCES)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("per_source", [False, True])
def test_configured_outer_flux_selects_fixed_outer_basis_states(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], per_source: bool,
) -> None:
    """``[model.outer_flux]`` finds the outer states of a configured fixed-outer preparation without hand-added labels.

    The native prior correlates outer and inner states, so holding the outer
    states at their prior mean while sampling the others would not be the
    conditional prior; the option rejects it after selecting them.
    """
    from openghg_inversions.correlated_state import CorrelatedPrior
    from openghg_inversions.models.outer_flux import OuterFluxChoice
    from openghg_inversions.rhime.co2.inference import build_co2_inference

    native_prior = (_native_prior(files, "bucket") if per_source
                    else {"stdev": 0.2, "correlation_length": 1.0})
    config = _request({"partition": tmp_path / "unused.nc"} if not per_source else files, native_prior)
    config["data"]["preparation"]["basis"] = _fixed_outer_basis(tmp_path)
    config["model"] = {"outer_flux": {"mode": "fixed", "outer_groups": ["outer"]}}
    prepared = handoffs.load_preparation(_prepare(tmp_path, config, merged, "outer_flux")).prepared
    choices = Co2ModelConfig.from_params(load_co2_params(params=config)).model_arguments()
    assert choices["outer_flux"] == OuterFluxChoice("fixed", ("outer",))

    inputs = prepared.inv_inputs
    outer = inputs.alpha_prior_mean.basis_group.values == "outer"
    assert int(outer.sum()) == (len(SOURCES) if per_source else 1)
    covariance = inputs.alpha_prior_covariance.values
    assert np.any(covariance[np.ix_(outer, ~outer)] != 0)
    prior = CorrelatedPrior(inputs.alpha_prior_mean, inputs.alpha_prior_covariance,
                                     covariance_dim=str(inputs.alpha_prior_covariance.dims[-1]))
    with pytest.raises(ValueError, match="zero prior covariance"):
        OuterFluxChoice("fixed", ("outer",)).resolve_states(prior)
    with pytest.raises(ValueError, match="zero prior covariance"):
        build_co2_inference(prepared, choices)


# ---------------------------------------------------------------------------
# Per-source marginals (#1098)
# ---------------------------------------------------------------------------


def _with_marginals(table: dict, **marginals: str) -> dict:
    """Add marginal families to the specified sources in a test prior table."""
    for source, marginal in marginals.items():
        table["sources"][source]["marginal"] = marginal
    return table


def test_source_marginal_round_trips_and_defaults_to_unset(files: dict[str, Path]) -> None:
    table = _with_marginals(_native_prior(files), gpp="weibull", ter="gamma")
    prior = Co2PreparationConfig.from_params(_request(files, table), require_source=True).native.native_prior
    assert isinstance(prior, Co2MultiSourceNativePrior)
    assert (prior.sources["gpp"].marginal, prior.sources["ter"].marginal, prior.sources["ff"].marginal) == (
        "weibull", "gamma", None,
    )
    assert Co2MultiSourceNativePrior.from_params(prior.to_params()) == prior
    assert "marginal" not in Co2MultiSourceNativePrior.from_params(_native_prior(files)).to_params()["sources"]["ff"]


@pytest.mark.parametrize("restriction", ["bucket", "absolute_flux_weighted_mean"])
def test_preparation_records_each_retained_state_marginal(
    tmp_path: Path, merged: MergedData, files: dict[str, Path], restriction: str,
) -> None:
    from openghg_inversions.rhime.co2.co2_cached_sigma_runner import co2_cached_sigma_input_names
    from openghg_inversions.rhime.co2.co2_runner import co2_model_input_names

    plain = handoffs.load_preparation(
        _prepare(tmp_path, _request(files, _native_prior(files, restriction)), merged, "plain")
    ).prepared
    assert "alpha_prior_marginal" not in plain.inv_inputs
    table = _with_marginals(_native_prior(files, restriction), gpp="weibull", ter="normal")
    prepared = handoffs.load_preparation(_prepare(tmp_path, _request(files, table), merged, "marginal")).prepared
    inputs = prepared.inv_inputs
    expected = {"ff": "lognormal", "gpp": "weibull", "ter": "normal"}
    assert list(inputs.alpha_prior_marginal.values) == [expected[str(s)] for s in inputs.source.values]
    assert inputs.alpha_prior_marginal.indexes["region"].equals(inputs.indexes["region"])
    # The marginal changes only the sampled prior, not the reduced moments.
    xr.testing.assert_identical(inputs.alpha_prior_mean, plain.inv_inputs.alpha_prior_mean)
    xr.testing.assert_identical(inputs.alpha_prior_covariance, plain.inv_inputs.alpha_prior_covariance)
    assert "alpha_prior_marginal" in co2_model_input_names(prepared, preserve_prepared_fixed_mismatch=False)
    assert "alpha_prior_marginal" in co2_cached_sigma_input_names(prepared)
    assert prepared.provenance["native_preparation"]["native_prior"]["sources"]["gpp"]["marginal"] == "weibull"


def test_source_marginals_sample_through_the_runner(merged: MergedData, files: dict[str, Path]) -> None:
    # This likelihood samples with numpyro (JAX); gamma uses TensorFlow Probability there. It samples at the
    # session's float32: JAX fixes its precision once per process, so float64 here would fail after any
    # float32 JAX use in the same worker.
    pytest.importorskip("tensorflow_probability", reason="gamma under JAX needs the 'jax' extra")
    config = _request(files, _with_marginals(_native_prior(files), gpp="weibull", ter="gamma"))
    config["sampling"] = {"draws": 20, "tune": 20, "chains": 1, "progressbar": False, "random_seed": 3}
    config["outputs"] = {"output_format": "none"}
    result = run_co2(params=config, merged_data=merged)
    posterior = result.idata["posterior"]
    assert posterior["flux_scaling"].sizes["region"] == 7
    biosphere = posterior["flux_scaling"].where(posterior["source"] != "ff", drop=True)
    assert biosphere.sizes["region"] == 4 and float(biosphere.min()) > 0


def test_latent_correlation_floor_round_trips_and_needs_a_copula_marginal(files: dict[str, Path]) -> None:
    table = _with_marginals(_native_prior(files), gpp="weibull")
    table["latent_correlation_floor"] = 1e-6
    prior = Co2PreparationConfig.from_params(_request(files, table), require_source=True).native.native_prior
    assert isinstance(prior, Co2MultiSourceNativePrior) and prior.latent_correlation_floor == 1e-6
    assert Co2MultiSourceNativePrior.from_params(prior.to_params()) == prior
    lognormal = _native_prior(files)
    lognormal["latent_correlation_floor"] = 1e-6
    with pytest.raises(ValueError, match="latent_correlation_floor applies only to copula priors"):
        Co2MultiSourceNativePrior.from_params(lognormal)
    table["latent_correlation_floor"] = 0.5
    with pytest.raises(ValueError, match=r"latent_correlation_floor must be in \(0, 0.1\]"):
        Co2MultiSourceNativePrior.from_params(table)


def test_preparation_stores_the_latent_correlation_floor(
    tmp_path: Path, merged: MergedData, files: dict[str, Path],
) -> None:
    from openghg_inversions.rhime.co2.co2_preparation import retained_prior_options

    table = _with_marginals(_native_prior(files), gpp="weibull", ter="weibull")
    table["latent_correlation_floor"] = 1e-6
    prepared = handoffs.load_preparation(_prepare(tmp_path, _request(files, table), merged, "floor")).prepared
    assert prepared.inv_inputs.alpha_prior_marginal.attrs["latent_correlation_floor"] == 1e-6
    assert retained_prior_options(prepared.inv_inputs)["latent_correlation_floor"] == 1e-6


def test_runner_records_the_prior_marginals_and_repair_in_the_trace(merged: MergedData, files: dict[str, Path]) -> None:
    table = _with_marginals(_native_prior(files), gpp="weibull", ter="weibull")
    table["latent_correlation_floor"] = 1e-6
    config = _request(files, table)
    config["sampling"] = {"draws": 5, "tune": 5, "chains": 1, "progressbar": False, "random_seed": 3}
    config["outputs"] = {"output_format": "none"}
    metadata = json.loads(run_co2(params=config, merged_data=merged).idata.attrs["rhime_model_metadata"])
    assert metadata["prior"] == "correlated arithmetic-moment Gaussian copula"
    assert metadata["prior_marginals"] == {"lognormal": 3, "weibull": 4}
    repair = metadata["prior_latent_correlation_repair"]
    assert repair["method"] == "eigenvalue_floor" and repair["floor"] == 1e-6 and repair["applied"] is False
