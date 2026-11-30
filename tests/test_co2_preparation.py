"""Focused tests for the recipe-specific CO2 prepared-input boundary."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast
import warnings

import dask.array as da
from dask import delayed
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openghg_inversions._labelled_matrices import renamed_column_coordinates
from openghg_inversions.basis.basis_functions import BasisFunctions
from openghg_inversions.coherent_reduction import (
    CoherentGaussianReduction,
    marginalise_low_information_states,
)
from openghg_inversions.models import StateActivity
from openghg_inversions.inversion_data import PreparedInputs
from openghg_inversions.models.fixed_ou import fixed_ou_mismatch_covariance
from openghg_inversions.rhime.co2 import Co2PreparedInputs, prepare_co2_inputs
from openghg_inversions.observation_error import resolve_aggregation_error
from openghg_inversions.rhime.co2.co2_preparation import (
    CO2_PREPARED_INPUTS_SCHEMA_VERSION,
    _fit_information_marginalisation,
)
from openghg_inversions.rhime.co2 import (
    co2_cached_sigma_runner,
    co2_runner,
    prepare_co2_scalar_sigma_eigenbasis,
    build_rhime_co2_cached_sigma,
)


def _canonical_inputs() -> PreparedInputs:
    """Build canonical inputs with a labelled observation MultiIndex."""
    observations = pd.MultiIndex.from_arrays(
        [
            ["MHD", "TAC", "MHD"],
            pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"]),
        ],
        names=("site", "time"),
    )
    observation_coords = xr.Coordinates.from_pandas_multiindex(observations, "nmeasure")
    basis = xr.DataArray(
        [[1, 2]],
        dims=("lat", "lon"),
        coords={"lat": [51.0], "lon": [-2.0, -1.0]},
        name="basis",
    )
    flux = xr.DataArray(
        [[1.0, 1.0]],
        dims=basis.dims,
        coords=basis.coords,
        attrs={"units": "mol m-2 s-1"},
        name="flux",
    )
    inv_inputs = xr.Dataset(
        {
            "H": (("region", "nmeasure"), np.zeros((2, 3))),
            "mf": ("nmeasure", [401.0, 402.0, 403.0]),
            "mf_error": ("nmeasure", [0.1, 0.2, 0.3]),
            "state_is_active": ("region", [True, False]),
            "state_fixed_value": ("region", [1.0, 0.9]),
        },
        coords={
            "region": [1, 2],
            **observation_coords,
            "release_lat": ("nmeasure", [50.1, 51.2, 52.3]),
        },
    )
    inv_inputs["mf"].attrs["units"] = "ppm"
    inv_inputs["mf_error"].attrs["units"] = "ppm"
    return PreparedInputs(
        inv_inputs=inv_inputs,
        basis_functions=BasisFunctions.from_flat_basis(
            basis_flat=basis,
            flux=flux,
            operator_kwargs={"state_dim": "region"},
        ),
        site_metadata=xr.Dataset(
            {"averaging_period": ("site", np.asarray(["1h", "2h"], dtype=object))},
            coords={"site": ["MHD", "TAC"]},
        ),
    )


def _reduction(canonical: PreparedInputs) -> CoherentGaussianReduction:
    """Build a coherent reduction aligned to the canonical test inputs."""
    observation_index = canonical.inv_inputs.indexes["nmeasure"]
    observation_coords = xr.Coordinates.from_pandas_multiindex(
        observation_index,
        "observation",
    )
    state = xr.DataArray([1, 2], dims="state", name="state")
    observations = xr.DataArray(
        [401.0, 402.0, 403.0],
        dims="observation",
        coords={
            **observation_coords,
            "release_lat": ("observation", canonical.inv_inputs["release_lat"].values),
        },
        attrs={"units": "ppm"},
    )
    covariance_values = np.asarray([[0.5, 0.12, 0.04], [0.12, 0.4, 0.08], [0.04, 0.08, 0.3]])
    unresolved = xr.DataArray(
        covariance_values,
        dims=("observation", "observation_cov"),
        coords={
            **{str(name): coord for name, coord in observations.coords.items()},
            **renamed_column_coordinates(
                observations,
                row_dim="observation",
                column_dim="observation_cov",
            ),
        },
        attrs={"units": "(ppm)^2"},
    )
    return CoherentGaussianReduction(
        retained_mean=xr.DataArray(
            [1.1, 0.9],
            dims="state",
            coords={"state": state},
            attrs={"units": "1"},
        ),
        retained_covariance=xr.DataArray(
            [[0.2, 0.03], [0.03, 0.15]],
            dims=("state", "state_cov"),
            coords={"state": state, "state_cov": state.values},
            attrs={"units": "1"},
        ),
        effective_observation_operator=xr.DataArray(
            [[0.7, 0.1], [0.3, 0.4], [0.2, 0.6]],
            dims=("observation", "state"),
            coords={**observation_coords, "state": state},
            attrs={"units": "ppm"},
        ),
        native_observation_mean=observations.rename("native_observation_mean"),
        observation_intercept=(observations - xr.DataArray([0.8, 0.7, 0.9], dims="observation")).rename(
            "observation_intercept"
        ).assign_attrs(units="ppm"),
        unresolved_observation_covariance=unresolved,
        projection_strategy="unit-test-projection",
        native_identity="sha256:unit-test-native-inputs",
    )


def test_prepare_co2_inputs_maps_reduction_and_preserves_canonical_metadata() -> None:
    """Preparation maps linked reduction products and preserves canonical metadata."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)

    prepared = prepare_co2_inputs(
        canonical,
        reduction,
        aggregation_error_rank=None,
        provenance={"source": "test"},
    )

    assert prepared.aggregation_error_mode == "dense"
    assert prepared.provenance == {
        "projection_strategy": "unit-test-projection",
        "source": "test",
        "aggregation_error_rank": None,
    }
    np.testing.assert_allclose(prepared.inv_inputs["H"], reduction.effective_observation_operator)
    np.testing.assert_allclose(prepared.inv_inputs["alpha_prior_mean"], reduction.retained_mean)
    np.testing.assert_allclose(
        prepared.inv_inputs["alpha_prior_covariance"],
        reduction.retained_covariance,
    )
    np.testing.assert_allclose(
        prepared.inv_inputs["fixed_prior_contribution"],
        reduction.observation_intercept,
    )
    np.testing.assert_allclose(
        prepared.inv_inputs["aggregation_error_covariance"],
        reduction.unresolved_observation_covariance,
    )
    xr.testing.assert_identical(
        prepared.inv_inputs["state_is_active"],
        canonical.inv_inputs["state_is_active"],
    )
    assert prepared.inv_inputs.indexes["nmeasure"].equals(canonical.inv_inputs.indexes["nmeasure"])
    assert "aggregation_error_covariance" not in canonical.inv_inputs


def test_prepare_co2_inputs_constructs_truncated_low_rank_representation() -> None:
    """A requested rank creates a diagonal-preserving truncated LRPD payload."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)

    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=1)

    assert prepared.aggregation_error_mode == "low_rank"
    assert prepared.inv_inputs["low_rank_factor"].shape == (3, 1)
    assert "aggregation_error_covariance" not in prepared.inv_inputs
    reconstructed_diagonal = (prepared.inv_inputs["low_rank_factor"] ** 2).sum(
        "agg_rank"
    ) + prepared.inv_inputs["diagonal_residual_variance"]
    np.testing.assert_allclose(
        reconstructed_diagonal,
        np.diag(reduction.unresolved_observation_covariance),
    )
    assert prepared.provenance["aggregation_error"]["requested_rank"] == 1


def test_prepare_co2_inputs_default_rank_comes_from_whitened_spectrum() -> None:
    """The default LRPD rank is the whitened-spectrum count, capped at the observation count."""
    canonical = _canonical_inputs()

    reference = fixed_ou_mismatch_covariance(
        canonical.inv_inputs["mf"], canonical.inv_inputs["mf_error"], fixed_site_amplitudes=1.0
    )
    prepared = prepare_co2_inputs(canonical, _reduction(canonical), reference_covariance=reference)

    selection = prepared.provenance["aggregation_error_rank_selection"]
    assert prepared.provenance["aggregation_error_rank"] == "whitened_spectrum"
    assert selection["count_mu_above_threshold"] == 3
    assert prepared.inv_inputs["low_rank_factor"].shape == (3, 3)
    assert prepared.provenance["aggregation_error"]["requested_rank"] == 3


@pytest.mark.parametrize(("existing_rank", "requested_rank"), [(1, 2), (2, 1)])
def test_prepare_co2_inputs_replaces_stale_aggregation_rank_coordinate(
    existing_rank: int,
    requested_rank: int,
) -> None:
    """Re-preparation replaces stale factor values and aggregation-rank labels."""
    canonical = _canonical_inputs()
    canonical.inv_inputs["low_rank_factor"] = xr.DataArray(
        np.ones((3, existing_rank)),
        dims=("nmeasure", "agg_rank"),
        coords={"agg_rank": np.arange(10, 10 + existing_rank)},
        attrs={"units": "ppm"},
    )
    canonical.inv_inputs["diagonal_residual_variance"] = xr.DataArray(
        np.ones(3),
        dims="nmeasure",
        attrs={"units": "(ppm)^2"},
    )

    prepared = prepare_co2_inputs(
        canonical,
        _reduction(canonical),
        aggregation_error_rank=requested_rank,
    )

    factor = prepared.inv_inputs["low_rank_factor"]
    assert factor.shape == (3, requested_rank)
    np.testing.assert_array_equal(factor["agg_rank"], np.arange(requested_rank))
    assert np.isfinite(factor).all()


@pytest.mark.parametrize(
    ("target_rank", "expected_mode"),
    [(None, "dense"), (1, "low_rank")],
)
def test_prepare_co2_inputs_reprepares_dense_multiindex_payload(
    target_rank: int | None,
    expected_mode: str,
) -> None:
    """Dense re-preparation safely replaces a real MultiIndex covariance payload."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    dense = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=None)
    assert isinstance(dense.inv_inputs.indexes["nmeasure_cov"], pd.MultiIndex)
    assert "release_lat_cov" in dense.inv_inputs.coords

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        reprepared = prepare_co2_inputs(
            dense.rhime_inputs,
            reduction,
            aggregation_error_rank=target_rank,
        )

    assert reprepared.aggregation_error_mode == expected_mode
    xr.testing.assert_identical(
        reprepared.inv_inputs["release_lat"],
        canonical.inv_inputs["release_lat"],
    )
    if target_rank is None:
        covariance_index = reprepared.inv_inputs.indexes["nmeasure_cov"]
        assert isinstance(covariance_index, pd.MultiIndex)
        assert covariance_index.names == ["site_cov", "time_cov"]
        np.testing.assert_array_equal(
            reprepared.inv_inputs["release_lat_cov"],
            canonical.inv_inputs["release_lat"],
        )
    else:
        assert "nmeasure_cov" not in reprepared.inv_inputs.dims
        assert "site_cov" not in reprepared.inv_inputs.coords
        assert "time_cov" not in reprepared.inv_inputs.coords
        assert "release_lat_cov" not in reprepared.inv_inputs.coords


@pytest.mark.parametrize(
    ("rank", "representation_dim"),
    [(None, "nmeasure_cov"), (1, "agg_rank")],
)
def test_prepare_co2_inputs_rejects_non_aggregation_representation_dim_consumer(
    rank: int | None,
    representation_dim: str,
) -> None:
    """Re-preparation rejects recipe variables sharing a representation dimension."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=rank)
    prepared.inv_inputs["recipe_specific"] = xr.DataArray(
        np.ones(prepared.inv_inputs.sizes[representation_dim]),
        dims=representation_dim,
    )

    with pytest.raises(ValueError, match="non-aggregation variable"):
        prepare_co2_inputs(
            prepared.rhime_inputs,
            reduction,
            aggregation_error_rank=rank,
        )


def test_prepare_co2_inputs_rejects_shared_representation_dim_coordinate() -> None:
    """Re-preparation rejects multidimensional coordinates shared with retained data."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=None)
    prepared.inv_inputs.coords["shared_coordinate"] = (
        ("region", "nmeasure_cov"),
        np.ones((2, 3)),
    )

    with pytest.raises(ValueError, match="shared_coordinate"):
        prepare_co2_inputs(
            prepared.rhime_inputs,
            reduction,
            aggregation_error_rank=None,
        )


@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
@pytest.mark.parametrize("representation", ["dense", "low_rank"])
def test_co2_prepared_inputs_round_trip(
    tmp_path: Path,
    suffix: str,
    representation: str,
) -> None:
    """Dense and LRPD artifacts round-trip through NetCDF and Zarr."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    prepared = prepare_co2_inputs(
        canonical,
        reduction,
        aggregation_error_rank=1 if representation == "low_rank" else None,
        provenance={"source": "round-trip"},
    )
    path = tmp_path / f"co2-prepared{suffix}"

    prepared.save(path)
    restored = Co2PreparedInputs.load(path)

    assert restored.aggregation_error_mode == representation
    assert restored.provenance == prepared.provenance
    xr.testing.assert_identical(restored.inv_inputs, prepared.inv_inputs)


def test_prepare_co2_inputs_records_information_threshold(tmp_path: Path) -> None:
    """Marginalised states are saved, deactivated, held at the prior and round-trip."""
    canonical = _canonical_inputs()
    canonical = PreparedInputs(
        inv_inputs=canonical.inv_inputs.assign(state_is_active=("region", [True, True])),
        basis_functions=canonical.basis_functions,
        site_metadata=canonical.site_metadata,
    )
    reduction = _reduction(canonical)
    variance = xr.DataArray(
        [0.01, 0.04, 0.09],
        dims="observation",
        coords={"observation": reduction.observation_intercept.indexes["observation"]},
        attrs={"units": "ppm**2"},
    )
    selection = marginalise_low_information_states(
        reduction, observation_variance=variance, policy=StateActivity(min_information=5.0)
    )
    np.testing.assert_array_equal(selection.marginalised.values, [False, True])

    assert selection.reduction is reduction
    prepared = prepare_co2_inputs(
        canonical, reduction, aggregation_error_rank=None, information_selection=selection
    )
    inputs = prepared.inv_inputs
    np.testing.assert_allclose(inputs["state_information"], selection.information)
    np.testing.assert_array_equal(inputs["state_information_marginalised"], [False, True])
    np.testing.assert_array_equal(inputs["state_is_active"], [True, False])
    np.testing.assert_allclose(inputs["state_fixed_value"], [1.0, 0.9])
    # The artifact stores the full-restriction reduction ...
    np.testing.assert_array_equal(inputs["H"].values, reduction.effective_observation_operator.values)
    np.testing.assert_array_equal(
        inputs["aggregation_error_covariance"].values, reduction.unresolved_observation_covariance.values
    )
    fitted, factor = _fit_information_marginalisation(inputs)
    assert factor is not None
    np.testing.assert_array_equal(fitted["H"].values[:, 1], 0.0)
    np.testing.assert_allclose(
        fitted["fixed_prior_contribution"] + fitted["H"] @ fitted["alpha_prior_mean"],
        inputs["fixed_prior_contribution"] + inputs["H"] @ inputs["alpha_prior_mean"],
        rtol=1e-12,
    )
    xr.testing.assert_identical(fitted["aggregation_error_covariance"], inputs["aggregation_error_covariance"])
    covariance = resolve_aggregation_error(fitted, "dense").with_added_factor(factor)
    assert covariance.includes_added_factor
    np.testing.assert_allclose(
        covariance.marginal_variance - np.diag(inputs["aggregation_error_covariance"].values),
        inputs["state_information_variance_increase"].values,
    )
    low_rank = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=2, information_selection=selection)
    stored = low_rank.inv_inputs
    low_rank_fitted, low_rank_factor = _fit_information_marginalisation(stored)
    xr.testing.assert_identical(low_rank_fitted["low_rank_factor"], stored["low_rank_factor"])
    base_covariance = resolve_aggregation_error(low_rank_fitted, "low_rank")
    combined = base_covariance.with_added_factor(low_rank_factor)
    assert combined.factor is not None
    assert combined.factor.sizes["agg_rank"] == stored.sizes["agg_rank"] + 1
    np.testing.assert_allclose(
        combined.marginal_variance - base_covariance.marginal_variance,
        inputs["state_information_variance_increase"].values,
    )
    record = prepared.provenance["information_threshold"]
    assert record["n_marginalised"] == 1
    assert record["marginalised_states"][0]["state"] == 2

    path = tmp_path / "co2-information.nc"
    prepared.save(path)
    restored = Co2PreparedInputs.load(path)
    assert restored.provenance == prepared.provenance
    xr.testing.assert_identical(restored.inv_inputs, prepared.inv_inputs)

    with pytest.raises(ValueError, match="supplied coherent reduction"):
        prepare_co2_inputs(canonical, replace(reduction), information_selection=selection)


def test_prepare_co2_inputs_rejects_conflicting_projection_strategy() -> None:
    """User provenance cannot contradict the reduction projection strategy."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)

    with pytest.raises(ValueError, match="projection_strategy conflicts"):
        prepare_co2_inputs(
            canonical,
            reduction,
            aggregation_error_rank=None,
            provenance={"projection_strategy": "different-strategy"},
        )


def test_prepare_co2_inputs_rejects_wrong_covariance_units() -> None:
    """Preparation rejects covariance units at a different numeric scale."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    reduction.unresolved_observation_covariance.attrs["units"] = "(ppb)^2"

    with pytest.raises(ValueError, match="same numeric scale"):
        prepare_co2_inputs(canonical, reduction)


@pytest.mark.parametrize(
    "field",
    [
        "effective_observation_operator",
        "native_observation_mean",
        "observation_intercept",
    ],
)
def test_prepare_co2_inputs_accepts_same_scale_concentration_unit_alias(field: str) -> None:
    """Preparation accepts equivalent concentration spellings at the same scale."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    getattr(reduction, field).attrs["units"] = "umol/mol"

    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=None)

    assert prepared.aggregation_error_mode == "dense"


@pytest.mark.parametrize(
    ("canonical_units", "reduction_units", "covariance_units"),
    [
        ("mol/mol", "1", "(1)**2"),
        ("ppm", "1e-6", "(1e-6)**2"),
    ],
)
def test_dimensionless_concentration_units_prepare_and_round_trip(
    canonical_units: str,
    reduction_units: str,
    covariance_units: str,
    tmp_path: Path,
) -> None:
    """Dimensionless concentration expressions survive preparation and reload."""
    canonical = _canonical_inputs()
    canonical.inv_inputs["mf"].attrs["units"] = canonical_units
    canonical.inv_inputs["mf_error"].attrs["units"] = canonical_units
    reduction = _reduction(canonical)
    for field in (
        "effective_observation_operator",
        "native_observation_mean",
        "observation_intercept",
    ):
        getattr(reduction, field).attrs["units"] = reduction_units
    reduction.unresolved_observation_covariance.attrs["units"] = covariance_units

    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=None)
    path = tmp_path / "dimensionless-units.nc"
    prepared.save(path)
    restored = Co2PreparedInputs.load(path)

    xr.testing.assert_identical(restored.inv_inputs, prepared.inv_inputs)


def test_co2_prepared_inputs_load_rejects_wrong_low_rank_units() -> None:
    """Loading rejects an LRPD factor whose unit scale differs from observations."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=1)
    tree = prepared.to_datatree()
    node = cast(xr.DataTree, tree["rhime_inputs/inv_inputs"])
    dataset = node.to_dataset()
    dataset["low_rank_factor"].attrs["units"] = "ppb"
    node.ds = dataset

    with pytest.raises(ValueError, match="same numeric scale"):
        Co2PreparedInputs.from_datatree(tree)


@pytest.mark.parametrize(
    "missing_name",
    ["low_rank_factor", "diagonal_residual_variance"],
)
def test_co2_prepared_inputs_load_rejects_half_present_low_rank_payload(
    missing_name: str,
) -> None:
    """Loading reports which member of an incomplete LRPD pair is missing."""
    canonical = _canonical_inputs()
    prepared = prepare_co2_inputs(canonical, _reduction(canonical), aggregation_error_rank=1)
    tree = prepared.to_datatree()
    node = cast(xr.DataTree, tree["rhime_inputs/inv_inputs"])
    node.ds = node.to_dataset().drop_vars(missing_name)

    with pytest.raises(ValueError, match="require low_rank_factor and diagonal_residual_variance together"):
        Co2PreparedInputs.from_datatree(tree)


def test_reloaded_truncated_low_rank_artifact_drives_cached_runner_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A reloaded LRPD artifact selects low-rank cached-runner inputs."""
    canonical = _canonical_inputs()
    reduction = _reduction(canonical)
    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=1)
    path = tmp_path / "co2-low-rank.nc"
    prepared.save(path)
    restored = Co2PreparedInputs.load(path)
    received: dict[str, Any] = {}

    class ModelBoundaryReached(Exception):
        pass

    def build_model(_sensitivity: xr.DataArray, **kwargs: Any) -> None:
        received.update(kwargs)
        raise ModelBoundaryReached

    monkeypatch.setattr(
        co2_cached_sigma_runner,
        "_build_co2_cached_sigma_model",
        build_model,
    )

    with pytest.raises(ModelBoundaryReached):
        build_rhime_co2_cached_sigma(
            prepared_inputs=restored,
            tau_hours=24.0,
            site_amplitude_prior={"pdf": "halfnormal", "sigma": 0.75},
        )

    selected = received["observation_covariance"]
    assert selected.mode == "low_rank"
    assert selected.factor is not None
    assert selected.factor.shape == (3, 1)


def test_standard_runner_uses_real_co2_prepared_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The standard CO2 runner resolves aggregation error from its real artifact."""
    canonical = _canonical_inputs()
    prepared = prepare_co2_inputs(canonical, _reduction(canonical), aggregation_error_rank=1)
    received: dict[str, Any] = {}

    class ModelBoundaryReached(Exception):
        pass

    def build_model(_sensitivity: xr.DataArray, **kwargs: Any) -> None:
        received.update(kwargs)
        raise ModelBoundaryReached

    monkeypatch.setattr(co2_runner, "_build_co2_model", build_model)

    with pytest.raises(ModelBoundaryReached):
        inputs, priors, boundary = co2_runner.materialize_co2_inputs(
            prepared_inputs=prepared, fixed_model_mismatch=0.0, no_model_error=True,
        )
        co2_runner.build_co2_from_materialized(
            inputs, boundary=boundary, prepared_inputs=prepared, priors=priors,
            fixed_model_mismatch=0.0, no_model_error=True,
        )

    assert received["observation_covariance"].mode == "low_rank"


def test_scalar_sigma_preparation_uses_artifact_aggregation_mode() -> None:
    """Scalar-sigma preparation resolves the aggregation mode from the artifact."""
    canonical = _canonical_inputs()
    prepared = prepare_co2_inputs(canonical, _reduction(canonical), aggregation_error_rank=1)

    eigenbasis = prepare_co2_scalar_sigma_eigenbasis(prepared)

    assert eigenbasis.aggregation_error_mode == "low_rank"


def test_standard_runner_materializes_aggregation_payload_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The standard runner materializes linked LRPD arrays in one computation."""
    canonical = _canonical_inputs()
    prepared = prepare_co2_inputs(
        canonical,
        _reduction(canonical),
        aggregation_error_rank=1,
    )
    factor = prepared.inv_inputs["low_rank_factor"]
    diagonal = prepared.inv_inputs["diagonal_residual_variance"]
    factor_values = np.asarray(factor.values)
    diagonal_values = np.asarray(diagonal.values)
    executions = 0

    @delayed
    def aggregation_payload() -> tuple[np.ndarray, np.ndarray]:
        nonlocal executions
        executions += 1
        return factor_values, diagonal_values

    payload = aggregation_payload()
    factor.data = da.from_delayed(payload[0], shape=factor.shape, dtype=float)
    diagonal.data = da.from_delayed(payload[1], shape=diagonal.shape, dtype=float)

    class ModelBoundaryReached(Exception):
        pass

    def build_model(_sensitivity: xr.DataArray, **_kwargs: Any) -> None:
        raise ModelBoundaryReached

    monkeypatch.setattr(co2_runner, "_build_co2_model", build_model)

    with pytest.raises(ModelBoundaryReached):
        inputs, priors, boundary = co2_runner.materialize_co2_inputs(
            prepared_inputs=prepared, fixed_model_mismatch=0.0, no_model_error=True,
        )
        co2_runner.build_co2_from_materialized(
            inputs, boundary=boundary, prepared_inputs=prepared, priors=priors,
            fixed_model_mismatch=0.0, no_model_error=True,
        )

    assert executions == 1


@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
def test_centered_co2_envelope_embeds_current_generic_representation(tmp_path: Path, suffix: str) -> None:
    """The CO2 envelope has independent versions and validates its generic child."""
    canonical = _canonical_inputs()
    inputs = canonical.inv_inputs.copy(deep=False)
    inputs["H_bc_anomaly"] = xr.DataArray(
        [[1., 2., 3.]], dims=("bc_region", "nmeasure"),
        coords={"bc_region": ["north"], "nmeasure": inputs.nmeasure}, attrs={"units": "ppm"},
    )
    inputs["H_bc_mass"] = xr.ones_like(inputs.H_bc_anomaly).assign_attrs(units="1")
    inputs["bc_reference"] = xr.DataArray(400., attrs={"units": "ppm"})
    inputs.attrs["boundary_representation"] = "centered-v1"
    canonical = PreparedInputs(inputs, canonical.basis_functions, canonical.site_metadata)
    prepared = prepare_co2_inputs(canonical, _reduction(canonical), aggregation_error_rank=None)
    tree = prepared.to_datatree()
    assert tree.attrs["schema_version"] == CO2_PREPARED_INPUTS_SCHEMA_VERSION == 4
    assert tree["rhime_inputs"].attrs["schema_version"] == 3
    assert tree["rhime_inputs"].attrs["representation"] == "centered"
    path = tmp_path / f"centered-co2{suffix}"
    prepared.save(path)
    restored = Co2PreparedInputs.load(path)
    xr.testing.assert_identical(restored.inv_inputs, prepared.inv_inputs)
    tree["rhime_inputs"].attrs["representation"] = "ordinary"
    with pytest.raises(ValueError, match="representation"):
        Co2PreparedInputs.from_datatree(tree)
    tree["rhime_inputs"].attrs["schema_version"] = 2
    del tree["rhime_inputs"].attrs["representation"]
    with pytest.raises(ValueError, match="[Rr]egenerate"):
        Co2PreparedInputs.from_datatree(tree)


def test_boundary_mean_shift_response_survives_preparation_and_round_trip(tmp_path: Path) -> None:
    canonical = _canonical_inputs()
    response = xr.DataArray(
        da.from_array([[1.0, 0.3], [0.7, 0.2], [0.2, 0.6]], chunks=(2, 2)),
        dims=("nmeasure", "bc_region"),
        coords={**canonical.inv_inputs.mf.coords, "bc_region": ["north", "east"]},
        attrs={"units": "1"},
    )
    weights = xr.DataArray(
        [[1.0], [2.0]], dims=("bc_curtain", "bc_period"), coords={"bc_curtain": ["north", "east"], "bc_period": [canonical.inv_inputs.time.values.min()]}, attrs={"units": "1"}
    )
    canonical.inv_inputs["H_bc_mass"] = response.transpose("bc_region", "nmeasure")
    canonical.inv_inputs["H_bc_anomaly"] = (response * 0.01).transpose("bc_region", "nmeasure").assign_attrs(units="ppm")
    canonical.inv_inputs["bc_reference"] = xr.DataArray(400.0, attrs={"units": "ppm"})
    canonical.inv_inputs.attrs["boundary_representation"] = "centered-v1"
    original = canonical.inv_inputs.copy(deep=True)
    prepared = prepare_co2_inputs(
        canonical, _reduction(canonical), aggregation_error_rank=None,
        bc_centering_weights=weights,
    )
    xr.testing.assert_identical(canonical.inv_inputs, original)
    assert hasattr(prepared.inv_inputs.H_bc_mass.data, "__dask_graph__")
    path = tmp_path / "shift.nc"
    prepared.save(path)
    loaded = Co2PreparedInputs.load(path)
    xr.testing.assert_identical(loaded.inv_inputs.H_bc_mass, response.transpose("bc_region", "nmeasure").rename("H_bc_mass").compute())
    xr.testing.assert_identical(loaded.inv_inputs.bc_centering_weights, weights.rename("bc_centering_weights"))
    for select in (co2_runner.co2_model_input_names, co2_cached_sigma_runner.co2_cached_sigma_input_names):
        extra = (
            {"preserve_prepared_fixed_mismatch": False} if select is co2_runner.co2_model_input_names else {}
        )
        # Boundary transport is materialized with its bound boundary, never as a named input.
        names = select(loaded, **extra)
        assert not {"H_bc_anomaly", "H_bc_mass", "bc_reference", "bc_centering_weights"} & set(names)
    missing_operands = canonical.inv_inputs.drop_vars(["H_bc_mass", "H_bc_anomaly", "bc_reference"])
    missing_operands.attrs = {}
    broken = replace(canonical, inv_inputs=missing_operands.assign(bc_centering_weights=weights))
    with pytest.raises(ValueError, match="native centered"):
        prepare_co2_inputs(broken, _reduction(canonical), aggregation_error_rank=None)


@pytest.mark.parametrize("shared_consumer", [None, "data_variable", "auxiliary_coordinate", "multidimensional_coordinate"])
def test_centered_unit_response_and_resolved_weights_keep_independent_states(tmp_path, shared_consumer):
    """Re-preparation replaces owned weights without changing shared inputs."""
    from openghg_inversions.boundary_sensitivity import BoundaryAlignment

    canonical = _canonical_inputs()
    inputs = canonical.inv_inputs.copy(deep=False)
    inputs["H_bc_anomaly"] = xr.DataArray(
        np.tile([1., 0.], (3, 1)).T, dims=("bc_region", "nmeasure"),
        coords={"bc_region": ["north", "east"], "nmeasure": inputs.nmeasure}, attrs={"units": "ppm"},
    )
    inputs["H_bc_mass"] = xr.DataArray(
        da.from_array(np.tile([0.8, 0.0], (3, 1)).T, chunks=(2, 1)),
        dims=inputs.H_bc_anomaly.dims, coords=inputs.H_bc_anomaly.coords, attrs={"units": "1"},
    )
    inputs["bc_reference"] = xr.DataArray(200_000., attrs={"units": "ppm"})
    inputs.attrs["boundary_representation"] = "centered-v1"
    canonical = replace(canonical, inv_inputs=inputs)
    single_period = BoundaryAlignment.prepare(inputs.H_bc_mass).data
    initial_weights = xr.ones_like(single_period.isel(nmeasure=0, drop=True)).unstack("bc_region").assign_attrs(units="1")
    initial = prepare_co2_inputs(canonical, _reduction(canonical), aggregation_error_rank=None,
                                bc_centering_weights=initial_weights)
    borrowed = initial.rhime_inputs
    assert borrowed.inv_inputs.sizes["bc_curtain"] == 2
    assert borrowed.inv_inputs.sizes["bc_period"] == 1
    if shared_consumer == "data_variable":
        borrowed.inv_inputs["shared_weights_axis"] = xr.ones_like(borrowed.inv_inputs.bc_centering_weights)
    elif shared_consumer == "auxiliary_coordinate":
        borrowed.inv_inputs.coords["shared_weights_axis"] = ("bc_period", [7.0])
    elif shared_consumer == "multidimensional_coordinate":
        borrowed.inv_inputs.coords["shared_weights_axis"] = (
            ("bc_period", "region"), np.ones((1, 2))
        )
    original = borrowed.inv_inputs.copy(deep=True)
    resolved = BoundaryAlignment.prepare(inputs.H_bc_mass, frequency="1D").data
    weights = xr.ones_like(resolved.isel(nmeasure=0, drop=True)).unstack("bc_region").assign_attrs(units="1")
    weights = weights.copy(data=np.array([[1., 2., 7.], [3., 11., 5.]]))
    if shared_consumer is not None:
        with pytest.raises(ValueError, match="bc_(curtain|period).*shared_weights_axis"):
            prepare_co2_inputs(borrowed, _reduction(canonical), aggregation_error_rank=None,
                               bc_centering_weights=weights)
        xr.testing.assert_identical(borrowed.inv_inputs, original)
        return
    prepared = prepare_co2_inputs(borrowed, _reduction(canonical), aggregation_error_rank=None,
                                 bc_centering_weights=weights)
    xr.testing.assert_identical(borrowed.inv_inputs, original)
    xr.testing.assert_identical(prepared.inv_inputs.bc_centering_weights, weights.rename("bc_centering_weights"))
    assert prepared.inv_inputs.sizes["bc_region"] == 2
    assert prepared.inv_inputs.sizes["bc_period"] == 3
    assert isinstance(prepared.inv_inputs.H_bc_mass.data, da.Array)
    xr.testing.assert_equal(prepared.inv_inputs.H_bc_mass, inputs.H_bc_mass.rename("H_bc_mass"))
    path = tmp_path / "resolved-weights.nc"
    prepared.save(path)
    loaded = Co2PreparedInputs.load(path)
    assert loaded.inv_inputs.sizes["bc_region"] == 2
    assert loaded.inv_inputs.sizes["bc_period"] == 3
    xr.testing.assert_identical(loaded.inv_inputs.bc_centering_weights, weights.rename("bc_centering_weights"))


@pytest.mark.parametrize("version", [1, 2, 3])
def test_co2_rejects_old_prepared_formats_with_repreparation_message(version):
    canonical = _canonical_inputs()
    prepared = prepare_co2_inputs(canonical, _reduction(canonical), aggregation_error_rank=None)
    tree = prepared.to_datatree()
    tree.attrs["schema_version"] = version
    with pytest.raises(ValueError, match="[Pp]repare.*again"):
        Co2PreparedInputs.from_datatree(tree)
