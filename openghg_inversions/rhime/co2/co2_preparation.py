"""Prepare durable inputs for the coherent CO2 model recipes.

This module composes canonical RHIME inputs with one coherent reduction and
owns the selected dense or low-rank aggregation-error representation. Inputs
are borrowed; serialization and low-rank factorization are explicit eager
boundaries.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from numbers import Integral
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Self, cast

import pandas as pd
import numpy as np
import xarray as xr
from scipy.linalg import cho_factor
from openghg.util import (  # pyright: ignore[reportPrivateImportUsage, reportAttributeAccessIssue]
    cf_ureg,
)

from openghg_inversions._labelled_matrices import coordinates_on_dims, square_matrix
from openghg_inversions._serialization_codecs import _copy_json_mapping, _decode_json_mapping
from openghg_inversions.array_ops import (
    materialize_together,
    require_unique_index,
    same_index,
    validate_covariance_coordinates,
)
from openghg_inversions.coherent_reduction import (
    CoherentGaussianReduction,
    InformationSelection,
    NativeFunctionalProducts,
    marginalisation_terms,
    reduction_identity,
)
from openghg_inversions.correlated_state import STATE_MARGINALS, _checked_latent_correlation_floor
from openghg_inversions.inversion_data import PreparedInputs
from openghg_inversions.inversion_data._units import mole_fraction_unit_scale
from openghg_inversions.boundary_sensitivity import BoundaryRepresentation
from openghg_inversions.models.boundary import Choice, boundary_preparation
from openghg_inversions.models.boundary.contracts import validate_centering_weight_labels
from openghg_inversions.postprocessing.co2_flux_outputs import COUNTRY_FUNCTIONAL_DIM
from openghg_inversions.postprocessing.unresolved_functionals import _functional_covariance_scale
from openghg_inversions.observation_error import (
    AGGREGATION_ERROR_COVARIANCE,
    AGGREGATION_ERROR_SD,
    DIAGONAL_RESIDUAL_VARIANCE,
    LOW_RANK_FACTOR,
    WhitenedRankRule,
    _prepare_whitened_low_rank_aggregation_error,
    prepare_low_rank_aggregation_error,
    resolve_aggregation_error,
)
from openghg_inversions.serialization import (
    decode_cf_multiindexes,
    encode_cf_multiindexes,
    open_datatree_loaded,
    save_datatree,
)

from .co2_o2_preparation import Co2O2PreparedInputs
from .rank_reference import (
    require_reference_labels,
    squared_mole_fraction_scale,
)


CO2_PREPARED_INPUTS_SCHEMA = "openghg_inversions.co2_prepared_inputs"
CO2_PREPARED_INPUTS_SCHEMA_VERSION = 4
COUNTRY_FUNCTIONALS_NODE = "country_functionals"
REDUCTION_IDENTITY = "reduction_identity"
NATIVE_REDUCTION_IDENTITY = "native_reduction_identity"
MARGINALISED_STATES = "state_information_marginalised"
# Relative tolerances for the persisted unresolved functional covariance.
_SYMMETRY_TOLERANCE = 1e-10
_PSD_TOLERANCE = 1e-8
_COUNTRY_FUNCTIONAL_PAYLOAD = (
    "functional_mean",
    "retained_response",
    "unresolved_observation_covariance",
    "unresolved_covariance",
)
Co2AggregationErrorMode = Literal["dense", "low_rank"]
_AGGREGATION_PAYLOAD_NAMES = (
    AGGREGATION_ERROR_COVARIANCE,
    AGGREGATION_ERROR_SD,
    LOW_RANK_FACTOR,
    DIAGONAL_RESIDUAL_VARIANCE,
)
_AGGREGATION_REPRESENTATION_DIMS = {"agg_rank", "nmeasure_cov"}


def _json_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return an immutable JSON-safe copy."""
    return MappingProxyType(_copy_json_mapping(value, "CO2 preparation provenance", sort_keys=True))


_require_axis = require_unique_index


def _require_same_axis(
    array: xr.DataArray,
    dim: str,
    expected: pd.Index,
    *,
    name: str,
) -> None:
    """Require exact axis labels, including MultiIndex level names."""
    if not same_index(_require_axis(array, dim, name=name), expected):
        raise ValueError(f"{name} labels must exactly match the canonical inputs.")


def _renamed(array: xr.DataArray, names: Mapping[str, str], *, name: str) -> xr.DataArray:
    """Rename scientific axes and the concrete variable without copying data."""
    return array.rename({old: new for old, new in names.items() if old != new}).rename(name)


def _borrow_without_axis_coordinates(array: xr.DataArray, dim: str) -> xr.DataArray:
    """Let the destination dataset provide coordinates for an aligned axis."""
    return xr.DataArray(
        array.data,
        dims=array.dims,
        coords={name: coord for name, coord in array.coords.items() if dim not in coord.dims},
        attrs=array.attrs,
        name=array.name,
    )


def _without_aggregation_payload(inputs: xr.Dataset, *, target_dim: str) -> xr.Dataset:
    """Remove the old aggregation payload without discarding shared consumers.

    One-dimensional coordinates on an aggregation representation dimension
    are owned by that dimension and are removed with it. Data variables and
    multidimensional coordinates using that dimension are rejected.

    Args:
        inputs: Dataset that may contain an existing aggregation payload.
        target_dim: Representation dimension required by the replacement
            payload.

    Returns:
        A dataset without the old aggregation payload or its owned dimensions.

    Raises:
        ValueError: If an owned or target representation dimension has a
            non-aggregation consumer.
    """
    owned_dims = {
        dim
        for name in _AGGREGATION_PAYLOAD_NAMES
        if name in inputs
        for dim in inputs[name].dims
        if dim in _AGGREGATION_REPRESENTATION_DIMS
    }
    for dim in owned_dims:
        consumers = [
            name
            for name, value in inputs.data_vars.items()
            if name not in _AGGREGATION_PAYLOAD_NAMES and dim in value.dims
        ]
        coordinate_consumers = [
            name
            for name, value in inputs.coords.items()
            if dim in value.dims and value.dims != (dim,)
        ]
        if consumers or coordinate_consumers:
            raise ValueError(
                f"Aggregation representation dimension {dim!r} is also used by "
                f"non-aggregation variable(s): {consumers + coordinate_consumers!r}."
            )

    cleaned = inputs
    for dim in owned_dims:
        cleaned = cleaned.drop_dims(dim)
    cleaned = cleaned.drop_vars(_AGGREGATION_PAYLOAD_NAMES, errors="ignore")
    if target_dim in cleaned.dims:
        consumers = [
            name
            for name, value in cleaned.variables.items()
            if target_dim in value.dims
        ]
        raise ValueError(
            f"Aggregation representation dimension {target_dim!r} is already used by "
            f"non-aggregation variable(s): {consumers!r}."
        )
    return cleaned


def _require_equivalent_units(actual: Any, expected: str, *, name: str) -> None:
    """Require units to have the same dimension and numeric scale."""
    if not isinstance(actual, str) or not actual.strip():
        raise ValueError(f"{name} requires non-empty units.")
    try:
        actual_quantity = cf_ureg.parse_expression(actual)
        expected_quantity = cf_ureg.parse_expression(expected)
        if not hasattr(actual_quantity, "to"):
            actual_quantity = cf_ureg.Quantity(actual_quantity)
        if not hasattr(expected_quantity, "to"):
            expected_quantity = cf_ureg.Quantity(expected_quantity)
        scale = float(actual_quantity.to(expected_quantity.units).magnitude / expected_quantity.magnitude)
    except Exception as exc:
        raise ValueError(f"{name} units {actual!r} are incompatible with {expected!r}.") from exc
    if not np.isclose(scale, 1.0, rtol=1e-12, atol=0.0):
        raise ValueError(f"{name} units {actual!r} do not have the same numeric scale as {expected!r}.")


ALPHA_PRIOR_MARGINAL = "alpha_prior_marginal"
"""Optional prepared variable naming each retained state's marginal family."""

LATENT_CORRELATION_FLOOR = "latent_correlation_floor"
"""Optional attribute of ``alpha_prior_marginal``: the opt-in latent-correlation eigenvalue floor."""


def retained_prior_options(inputs: Mapping[Any, Any]) -> dict[str, Any]:
    """Return the :class:`~openghg_inversions.correlated_state.CorrelatedPrior` options a preparation stores.

    Args:
        inputs: Prepared or materialized model inputs.

    Returns:
        ``marginal`` (``"lognormal"`` when not stored) and
        ``latent_correlation_floor`` (``None`` when not stored).
    """
    if ALPHA_PRIOR_MARGINAL not in inputs:
        return {"marginal": "lognormal", "latent_correlation_floor": None}
    marginal = inputs[ALPHA_PRIOR_MARGINAL]
    floor = marginal.attrs.get(LATENT_CORRELATION_FLOOR)
    return {"marginal": marginal, "latent_correlation_floor": None if floor is None else float(floor)}


def _validate_co2_dataset(inputs: xr.Dataset) -> None:
    """Validate the scientific layout owned by the CO2 artifact."""
    from openghg_inversions.boundary_sensitivity import validate_boundary_operands

    validate_boundary_operands(inputs)
    required = (
        "H",
        "alpha_prior_mean",
        "alpha_prior_covariance",
        "fixed_prior_contribution",
        "mf",
        "mf_error",
    )
    missing = [name for name in required if name not in inputs]
    if missing:
        raise ValueError(f"CO2 prepared inputs are missing required variable(s): {missing!r}.")

    observations = inputs["mf"]
    if observations.dims != ("nmeasure",):
        raise ValueError("CO2 observations must have dimensions ('nmeasure',).")
    observation_index = _require_axis(observations, "nmeasure", name="CO2 observations")
    sensitivity = inputs["H"]
    if sensitivity.ndim != 2 or sensitivity.dims[0] != "nmeasure":
        raise ValueError("CO2 H must be observation-by-state with nmeasure first.")
    state_dim = str(sensitivity.dims[1])
    state_index = _require_axis(sensitivity, state_dim, name="CO2 H")
    _require_same_axis(sensitivity, "nmeasure", observation_index, name="CO2 H")

    mean = inputs["alpha_prior_mean"]
    if mean.dims != (state_dim,):
        raise ValueError("CO2 alpha_prior_mean must use the H retained-state dimension.")
    _require_same_axis(mean, state_dim, state_index, name="CO2 alpha_prior_mean")
    if MARGINALISED_STATES in inputs:
        mask = inputs[MARGINALISED_STATES]
        if mask.dims != (state_dim,) or mask.dtype != np.dtype(bool):
            raise ValueError(f"CO2 {MARGINALISED_STATES} must be boolean on the H retained-state dimension.")
    if ALPHA_PRIOR_MARGINAL in inputs:
        marginal = inputs[ALPHA_PRIOR_MARGINAL]
        if marginal.dims != (state_dim,):
            raise ValueError(f"CO2 {ALPHA_PRIOR_MARGINAL} must use the H retained-state dimension.")
        _require_same_axis(marginal, state_dim, state_index, name=f"CO2 {ALPHA_PRIOR_MARGINAL}")
        unknown = sorted(set(map(str, np.asarray(marginal.values).ravel())) - set(STATE_MARGINALS))
        if unknown:
            raise ValueError(f"CO2 {ALPHA_PRIOR_MARGINAL} has unsupported marginal(s) {unknown!r}.")
        _checked_latent_correlation_floor(marginal.attrs.get(LATENT_CORRELATION_FLOOR))
    covariance_dim = f"{state_dim}_cov"
    covariance = inputs["alpha_prior_covariance"]
    validate_covariance_coordinates(
        covariance,
        dim=state_dim,
        covariance_dim=covariance_dim,
    )
    for name in ("fixed_prior_contribution", "mf_error"):
        value = inputs[name]
        if value.dims != ("nmeasure",):
            raise ValueError(f"CO2 {name} must have dimensions ('nmeasure',).")
        _require_same_axis(value, "nmeasure", observation_index, name=f"CO2 {name}")

    concentration_units = observations.attrs.get("units")
    if not concentration_units:
        raise ValueError("CO2 observations require units.")
    mole_fraction_unit_scale(str(concentration_units), context="CO2 prepared observations")
    absolute_boundary = ("H_bc",) if "H_bc" in inputs and inputs.H_bc.attrs.get("units") is not None else ()
    for name in ("H", "fixed_prior_contribution", "mf_error", *absolute_boundary):
        _require_equivalent_units(
            inputs[name].attrs.get("units"),
            str(concentration_units),
            name=f"CO2 {name}",
        )
    if mean.attrs.get("units") != "1" or covariance.attrs.get("units") != "1":
        raise ValueError("CO2 retained prior mean and covariance must be dimensionless.")

    if "bc_centering_weights" in inputs and "H_bc_mass" not in inputs:
        raise ValueError("Additive boundary weights require native centered boundary operands.")

    squared_units = f"({concentration_units})**2"
    if AGGREGATION_ERROR_COVARIANCE in inputs:
        _require_equivalent_units(
            inputs[AGGREGATION_ERROR_COVARIANCE].attrs.get("units"),
            squared_units,
            name="CO2 aggregation_error_covariance",
        )
    if LOW_RANK_FACTOR in inputs:
        _require_equivalent_units(
            inputs[LOW_RANK_FACTOR].attrs.get("units"),
            str(concentration_units),
            name="CO2 low_rank_factor",
        )
    if DIAGONAL_RESIDUAL_VARIANCE in inputs:
        _require_equivalent_units(
            inputs[DIAGONAL_RESIDUAL_VARIANCE].attrs.get("units"),
            squared_units,
            name="CO2 diagonal_residual_variance",
        )

    for name in ("state_is_active", "state_fixed_value"):
        if name in inputs and inputs[name].dims != (state_dim,):
            raise ValueError(f"CO2 {name} must use the retained-state dimension.")


@dataclass(frozen=True, slots=True, eq=False)
class Co2PreparedInputs:
    """Durable coherent-reduction inputs for the CO2 model recipes.

    The public :attr:`rhime_inputs` member makes composition explicit for
    shared RHIME consumers. This CO2 boundary additionally owns one
    unambiguous aggregation-error representation and preparation provenance.

    Callers should normally construct this value with
    :func:`prepare_co2_inputs` rather than calling the dataclass constructor.
    The frozen dataclass prevents attribute rebinding, but its composed xarray
    objects are borrowed and may remain mutable. Construction raises
    ``ValueError`` when the selected representation, labels, units, or
    provenance violate this boundary's contract.

    Attributes:
        rhime_inputs: Canonical RHIME inputs composed into this recipe-specific
            boundary and passed directly to shared RHIME consumers.
        aggregation_error_mode: Concrete dense or low-rank representation
            stored in :attr:`inv_inputs` and consumed by both CO2 runners.
        provenance: Top-level read-only JSON-safe preparation record. Low-rank
            artifacts include approximation diagnostics.
        country_functionals: Optional full-restriction products of the
            native country functionals ``Q`` on the ``"country_functional"``
            axis, from the same coherent reduction. They let staged outputs
            report complete native country totals instead of retained-only
            ones. Their observation and state axes are this artifact's
            ``nmeasure`` and retained-state axes. Their
            ``reduction_identity`` must equal this artifact's
            :attr:`reduction_identity`, which construction checks before
            rebinding the products' ``C_alpha`` and ``H_alpha`` to the
            artifact's arrays. Products require the exact dense
            aggregation-error covariance (``aggregation_error_mode``
            ``"dense"``), because they use the exact unresolved covariance.
        native_reduction_identity: The reduction's
            :func:`~openghg_inversions.coherent_reduction.native_reduction_identity`,
            recorded by :func:`prepare_co2_inputs`. The reduced arrays alone
            cannot identify the native problem; with this, the artifact can
            recompute its :attr:`reduction_identity`. Required with
            ``country_functionals``.

    Invariant: ``alpha_prior_covariance`` and ``H`` are the full-restriction
    ``C_alpha`` and ``H_alpha`` of the coherent reduction. Marginalising
    country functional products relies on that; an artifact that stores
    kept-state versions must use other variable names. Fit and replay derive
    the information-marginalisation terms from the full arrays and saved mask.
    """

    rhime_inputs: PreparedInputs
    aggregation_error_mode: Co2AggregationErrorMode
    provenance: Mapping[str, Any] = field(default_factory=dict)
    country_functionals: NativeFunctionalProducts | None = None
    native_reduction_identity: str | None = None

    def __post_init__(self) -> None:
        if self.aggregation_error_mode not in ("dense", "low_rank"):
            raise ValueError("CO2 aggregation_error_mode must be 'dense' or 'low_rank'.")
        inputs = self.rhime_inputs.inv_inputs
        _validate_co2_dataset(inputs)
        dense = AGGREGATION_ERROR_COVARIANCE in inputs
        factor_present = LOW_RANK_FACTOR in inputs
        diagonal_present = DIAGONAL_RESIDUAL_VARIANCE in inputs
        if factor_present != diagonal_present:
            missing = DIAGONAL_RESIDUAL_VARIANCE if factor_present else LOW_RANK_FACTOR
            raise ValueError(
                "Low-rank CO2 inputs require low_rank_factor and "
                f"diagonal_residual_variance together; missing {missing!r}."
            )
        low_rank = factor_present and diagonal_present
        if self.aggregation_error_mode == "dense" and (not dense or low_rank):
            raise ValueError("Dense CO2 inputs must contain only the dense aggregation covariance.")
        if self.aggregation_error_mode == "low_rank" and (dense or not low_rank):
            raise ValueError("Low-rank CO2 inputs must contain only the factor and diagonal residual.")
        if dense:
            validate_covariance_coordinates(
                inputs[AGGREGATION_ERROR_COVARIANCE],
                dim="nmeasure",
                covariance_dim="nmeasure_cov",
            )
        if low_rank:
            factor = inputs[LOW_RANK_FACTOR]
            diagonal = inputs[DIAGONAL_RESIDUAL_VARIANCE]
            if factor.dims != ("nmeasure", "agg_rank"):
                raise ValueError("CO2 low_rank_factor must have dimensions ('nmeasure', 'agg_rank').")
            if diagonal.dims != ("nmeasure",):
                raise ValueError("CO2 diagonal_residual_variance must have dimensions ('nmeasure',).")
        object.__setattr__(self, "provenance", _json_mapping(self.provenance))
        if self.country_functionals is not None:
            if self.aggregation_error_mode != "dense":
                raise ValueError(
                    "CO2 country_functionals require the exact dense aggregation-error covariance; "
                    "prepare with aggregation_error_rank=None."
                )
            if self.native_reduction_identity is None:
                raise ValueError(
                    "CO2 country_functionals require the reduction's native_reduction_identity; "
                    "prepare with prepare_co2_inputs."
                )
            object.__setattr__(
                self,
                "country_functionals",
                _bound_country_functionals(self.country_functionals, inputs, self.native_reduction_identity),
            )
        if self.native_reduction_identity is not None and not self.native_reduction_identity.startswith("sha256:"):
            raise ValueError("CO2 native_reduction_identity must be a native_reduction_identity digest.")

    @property
    def inv_inputs(self) -> xr.Dataset:
        """Return the labelled dataset consumed by CO2 runners."""
        return self.rhime_inputs.inv_inputs

    @property
    def reduction_identity(self) -> str:
        """Return the identity of the coherent reduction this artifact stores.

        It is :func:`~openghg_inversions.coherent_reduction.reduction_identity`
        of the recorded :attr:`native_reduction_identity` and of
        ``alpha_prior_covariance``, ``H`` and the dense aggregation-error
        covariance, which are the reduction's ``C_alpha``, ``H_alpha`` and
        exact ``A``. It is recomputed from the stored arrays, so it changes
        if any of them is changed after preparation. Fits prepared from this
        artifact share it.

        Raises:
            ValueError: If the artifact stores a low-rank ``A``, which does
                not identify the exact reduction, or records no native
                identity.
        """
        if self.aggregation_error_mode != "dense":
            raise ValueError(
                "A low-rank CO2 artifact does not store the exact A that identifies its coherent reduction."
            )
        if self.native_reduction_identity is None:
            raise ValueError("This CO2 artifact records no native_reduction_identity; prepare again.")
        return _artifact_reduction_identity(self.inv_inputs, self.native_reduction_identity)

    @property
    def basis_functions(self) -> Any:
        """Return the retained basis object."""
        return self.rhime_inputs.basis_functions

    @property
    def site_metadata(self) -> xr.Dataset:
        """Return authoritative site metadata."""
        return self.rhime_inputs.site_metadata

    @property
    def sites(self) -> tuple[str, ...]:
        """Return site labels in indicator-decoding order."""
        return self.rhime_inputs.sites

    @property
    def averaging_period(self) -> tuple[str | None, ...]:
        """Return averaging periods aligned to :attr:`sites`."""
        return self.rhime_inputs.averaging_period

    @property
    def basis_artifact_source(self) -> str:
        """Return retained basis provenance."""
        return self.rhime_inputs.basis_artifact_source

    @property
    def basis_artifact_path(self) -> str | None:
        """Return the provenance-only basis artifact path."""
        return self.rhime_inputs.basis_artifact_path

    def to_datatree(self) -> xr.DataTree:
        """Build the versioned in-memory serialization tree.

        Aggregation-error arrays are validated and materialized together at
        this serialization boundary. This method performs no file I/O.

        Returns:
            A versioned DataTree containing the CO2 artifact, with an optional
            ``country_functionals`` node. That node stores only the
            functional labels; its observation, state and covariance-column
            labels are restored from ``rhime_inputs`` on load. Its
            ``reduction_identity`` attribute is the products' identity, which
            the restored artifact must reproduce.

        Raises:
            ValueError: If the aggregation-error representation is invalid or
                provenance cannot be serialized.
        """
        aggregation_error = resolve_aggregation_error(
            self.inv_inputs,
            self.aggregation_error_mode,
        )
        variables = dict(self.inv_inputs.variables)
        if aggregation_error.covariance is not None:
            variables[AGGREGATION_ERROR_COVARIANCE] = variables[
                AGGREGATION_ERROR_COVARIANCE
            ].copy(deep=False, data=aggregation_error.covariance.data)
        if aggregation_error.factor is not None:
            variables[LOW_RANK_FACTOR] = variables[LOW_RANK_FACTOR].copy(
                deep=False,
                data=aggregation_error.factor.data,
            )
        if aggregation_error.diagonal_variance is not None:
            variables[DIAGONAL_RESIDUAL_VARIANCE] = variables[
                DIAGONAL_RESIDUAL_VARIANCE
            ].copy(deep=False, data=aggregation_error.diagonal_variance.data)
        serializable_inputs = self.inv_inputs._replace(variables=variables)
        serializable = PreparedInputs(
            inv_inputs=serializable_inputs,
            basis_functions=self.basis_functions,
            site_metadata=self.site_metadata,
        )
        nodes = {"rhime_inputs": serializable.to_datatree()}
        if self.country_functionals is not None:
            payload = _country_functionals_dataset(self.country_functionals)
            payload.attrs[REDUCTION_IDENTITY] = self.country_functionals.reduction_identity
            nodes[COUNTRY_FUNCTIONALS_NODE] = xr.DataTree(payload)
        tree = xr.DataTree.from_dict(nodes)
        tree.attrs = {
            "schema": CO2_PREPARED_INPUTS_SCHEMA,
            "schema_version": CO2_PREPARED_INPUTS_SCHEMA_VERSION,
            "aggregation_error_mode": self.aggregation_error_mode,
            "provenance_json": json.dumps(dict(self.provenance), sort_keys=True, allow_nan=False),
        }
        if self.native_reduction_identity is not None:
            tree.attrs[NATIVE_REDUCTION_IDENTITY] = self.native_reduction_identity
        return tree

    @classmethod
    def from_datatree(cls, tree: xr.DataTree) -> Self:
        """Restore absolute or centered CO2 inputs from the dedicated schema.

        Args:
            tree: In-memory tree using the CO2 prepared-input schema.

        Returns:
            The validated prepared CO2 artifact.

        Raises:
            KeyError: If the required ``rhime_inputs`` node is absent.
            ValueError: If schema metadata, provenance, or the aggregation
                representation is invalid.
        """
        if tree.attrs.get("schema") != CO2_PREPARED_INPUTS_SCHEMA:
            raise ValueError(
                f"Expected Co2PreparedInputs schema {CO2_PREPARED_INPUTS_SCHEMA!r}, "
                f"got {tree.attrs.get('schema')!r}."
            )
        version = tree.attrs.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, Integral) or version != CO2_PREPARED_INPUTS_SCHEMA_VERSION:
            raise ValueError(
                f"Expected Co2PreparedInputs schema_version {CO2_PREPARED_INPUTS_SCHEMA_VERSION}, "
                f"got {version!r}; prepare again."
            )
        if "rhime_inputs" not in tree.children:
            raise KeyError("Missing required Co2PreparedInputs node 'rhime_inputs'.")
        mode = tree.attrs.get("aggregation_error_mode")
        if mode not in ("dense", "low_rank"):
            raise ValueError(f"Invalid serialized CO2 aggregation_error_mode {mode!r}.")
        provenance = _decode_json_mapping(
            tree.attrs.get("provenance_json", "{}"), "Serialized CO2 provenance"
        )
        rhime_inputs = PreparedInputs.from_datatree(cast(xr.DataTree, tree["rhime_inputs"]))
        country_functionals = None
        if COUNTRY_FUNCTIONALS_NODE in tree.children:
            # Construction compares the stored identity with the restored artifact's.
            payload = cast(xr.DataTree, tree[COUNTRY_FUNCTIONALS_NODE]).to_dataset()
            country_functionals = _country_functionals_from_dataset(payload, rhime_inputs.inv_inputs)
        prepared = cls(
            rhime_inputs,
            aggregation_error_mode=cast(Co2AggregationErrorMode, mode),
            provenance=provenance,
            country_functionals=country_functionals,
            native_reduction_identity=cast(str | None, tree.attrs.get(NATIVE_REDUCTION_IDENTITY)),
        )
        resolve_aggregation_error(prepared.inv_inputs, prepared.aggregation_error_mode)
        return prepared

    def save(
        self,
        output_file: str | Path,
        output_format: Literal["netcdf", "zarr"] | None = None,
    ) -> None:
        """Materialize and save the prepared CO2 artifact.

        Args:
            output_file: Destination NetCDF file or Zarr store.
            output_format: Explicit ``"netcdf"`` or ``"zarr"`` format. When
                omitted, infer the format from ``output_file``.

        Raises:
            ValueError: If the artifact or requested output format is invalid.
        """
        save_datatree(self.to_datatree(), output_file, output_format)

    @classmethod
    def load(cls, file_path: str | Path) -> Self:
        """Load and validate a prepared CO2 artifact from disk.

        Args:
            file_path: NetCDF file or Zarr store to load eagerly.

        Returns:
            The fully materialized prepared CO2 artifact.

        Raises:
            KeyError: If a required schema node is absent.
            ValueError: If schema metadata or scientific contents are invalid.
        """
        return cls.from_datatree(open_datatree_loaded(file_path))


def _bound_country_functionals(
    products: NativeFunctionalProducts,
    inputs: xr.Dataset,
    native_identity: str,
) -> NativeFunctionalProducts:
    """Validate country functional products against the artifact and rebind ``C_alpha`` and ``H_alpha``.

    The products must come from the artifact's own reduction: their
    ``reduction_identity`` must equal the identity of
    ``alpha_prior_covariance``, ``H`` and the dense ``A``. That identity
    depends on the native observation operator, which neither ``Q m`` nor
    ``D`` does. Only then are the artifact's arrays reused instead of second
    copies. The unresolved covariance must be symmetric positive
    semidefinite, and units must be consistent with one functional unit and
    the observation units.
    """
    if not isinstance(products, NativeFunctionalProducts):
        raise TypeError("CO2 country_functionals must be NativeFunctionalProducts.")
    if products.marginalised is not None:
        raise ValueError(
            "CO2 country_functionals must be full-restriction products; outputs marginalise them when the "
            "fit declares marginalised states."
        )
    if products.functional_dim != COUNTRY_FUNCTIONAL_DIM:
        raise ValueError(f"CO2 country_functionals must use the {COUNTRY_FUNCTIONAL_DIM!r} dimension.")
    functional_index = require_unique_index(
        products.functional_mean, COUNTRY_FUNCTIONAL_DIM, name="CO2 country functional_mean"
    )
    state_dim = str(inputs["alpha_prior_mean"].dims[0])
    state_index = inputs.indexes[state_dim]
    observation_index = inputs.indexes["nmeasure"]
    response = products.retained_response
    cross = products.unresolved_observation_covariance
    covariance = products.unresolved_covariance
    if products.functional_mean.dims != (COUNTRY_FUNCTIONAL_DIM,):
        raise ValueError("CO2 country functional_mean must have dimensions ('country_functional',).")
    if response.dims != (COUNTRY_FUNCTIONAL_DIM, state_dim):
        raise ValueError(f"CO2 country retained_response must have dimensions ('country_functional', {state_dim!r}).")
    if cross.dims != (COUNTRY_FUNCTIONAL_DIM, "nmeasure"):
        raise ValueError(
            "CO2 country unresolved_observation_covariance must have dimensions ('country_functional', 'nmeasure')."
        )
    if covariance.ndim != 2 or covariance.dims[0] != COUNTRY_FUNCTIONAL_DIM:
        raise ValueError("CO2 country unresolved_covariance must be functional-by-functional.")
    if covariance.shape != (functional_index.size, functional_index.size):
        raise ValueError("CO2 country unresolved_covariance must be square on the functional axis.")
    validate_covariance_coordinates(
        covariance, dim=COUNTRY_FUNCTIONAL_DIM, covariance_dim=str(covariance.dims[1])
    )
    for name, array in (("retained_response", response), ("unresolved_observation_covariance", cross)):
        if not same_index(array.indexes[COUNTRY_FUNCTIONAL_DIM], functional_index):
            raise ValueError(f"CO2 country {name} functional labels differ from functional_mean.")
    if not same_index(covariance.indexes[COUNTRY_FUNCTIONAL_DIM], functional_index):
        raise ValueError("CO2 country unresolved_covariance functional labels differ from functional_mean.")
    if not same_index(response.indexes[state_dim], state_index):
        raise ValueError("CO2 country retained_response state labels differ from the prepared retained states.")
    if not same_index(cross.indexes["nmeasure"], observation_index):
        raise ValueError(
            "CO2 country unresolved_observation_covariance observation labels differ from the prepared observations."
        )
    for name in _COUNTRY_FUNCTIONAL_PAYLOAD:
        if not np.isfinite(np.asarray(getattr(products, name).values)).all():
            raise ValueError(f"CO2 country {name} must be finite.")
    if products.reduction_identity != _artifact_reduction_identity(inputs, native_identity):
        raise ValueError(
            "CO2 country functional products were computed for a different coherent reduction "
            "(native observation operator, covariance or restriction); prepare again."
        )
    _require_functional_units(products, str(inputs["mf"].attrs["units"]))
    bound = replace(
        products,
        retained_covariance=inputs["alpha_prior_covariance"],
        effective_observation_operator=inputs["H"],
    )
    _require_psd(bound)
    return bound


def _require_psd(products: NativeFunctionalProducts) -> None:
    """Require a symmetric positive-semidefinite matrix up to relative roundoff."""
    covariance = np.asarray(products.unresolved_covariance.values, dtype=np.float64)
    scale = _functional_covariance_scale(products, covariance)
    if np.max(np.abs(covariance - covariance.T), initial=0.0) > _SYMMETRY_TOLERANCE * scale:
        raise ValueError("CO2 country unresolved_covariance must be symmetric.")
    if covariance.size and np.linalg.eigvalsh((covariance + covariance.T) * 0.5).min() < -_PSD_TOLERANCE * scale:
        raise ValueError("CO2 country unresolved_covariance must be positive semidefinite.")


def _require_functional_units(products: NativeFunctionalProducts, observation_units: str) -> None:
    """Require one functional unit across the products, consistent with the observation units."""
    units = products.functional_mean.attrs.get("units")
    if not isinstance(units, str) or not units.strip():
        raise ValueError("CO2 country functional_mean requires units.")
    for name, array, expected in (
        ("retained_response", products.retained_response, units),
        ("unresolved_covariance", products.unresolved_covariance, f"({units})**2"),
        ("unresolved_observation_covariance", products.unresolved_observation_covariance,
         f"({units}) * ({observation_units})"),
    ):
        _require_equivalent_units(array.attrs.get("units"), expected, name=f"CO2 country {name}")


def _artifact_reduction_identity(inputs: xr.Dataset, native_identity: str) -> str:
    """Return the reduction identity of a dense CO2 artifact's ``C_alpha``, ``H_alpha`` and ``A``."""
    state_dim = str(inputs["alpha_prior_mean"].dims[0])
    return reduction_identity(
        native_identity=native_identity,
        retained_covariance=inputs["alpha_prior_covariance"],
        effective_observation_operator=inputs["H"].transpose("nmeasure", state_dim),
        unresolved_observation_covariance=inputs[AGGREGATION_ERROR_COVARIANCE],
    )


def _country_functionals_dataset(products: NativeFunctionalProducts) -> xr.Dataset:
    """Return the serializable country-functional payload with functional labels only.

    Observation, state and covariance-column coordinates are dropped: they
    duplicate the artifact's own axes and are restored from them on load.
    """
    variables = {}
    for name in _COUNTRY_FUNCTIONAL_PAYLOAD:
        array = getattr(products, name)
        variables[name] = xr.DataArray(
            np.asarray(array.values, dtype=np.float64),
            dims=array.dims,
            coords=coordinates_on_dims(products.functional_mean, {COUNTRY_FUNCTIONAL_DIM}),
            attrs=dict(array.attrs),
        )
    covariance = variables["unresolved_covariance"]
    variables["unresolved_covariance"] = covariance.rename({covariance.dims[1]: "country_functional_cov"})
    dataset = xr.Dataset(variables)
    if isinstance(dataset.indexes[COUNTRY_FUNCTIONAL_DIM], pd.MultiIndex):
        dataset = encode_cf_multiindexes(dataset, (COUNTRY_FUNCTIONAL_DIM,))
    return dataset


def _country_functionals_from_dataset(dataset: xr.Dataset, inputs: xr.Dataset) -> NativeFunctionalProducts:
    """Restore country-functional products on the artifact's observation and state labels."""
    missing = [name for name in _COUNTRY_FUNCTIONAL_PAYLOAD if name not in dataset]
    if missing:
        raise ValueError(f"Serialized CO2 country_functionals are missing {missing!r}; prepare again.")
    if not str(dataset.attrs.get(REDUCTION_IDENTITY, "")).startswith("sha256:"):
        raise ValueError("Serialized CO2 country_functionals carry no reduction_identity; prepare again.")
    if COUNTRY_FUNCTIONAL_DIM in dataset.coords and "compress" in dataset[COUNTRY_FUNCTIONAL_DIM].attrs:
        dataset = decode_cf_multiindexes(dataset, (COUNTRY_FUNCTIONAL_DIM,))
    state_dim = str(inputs["alpha_prior_mean"].dims[0])
    expected = {
        "functional_mean": (COUNTRY_FUNCTIONAL_DIM,),
        "retained_response": (COUNTRY_FUNCTIONAL_DIM, state_dim),
        "unresolved_observation_covariance": (COUNTRY_FUNCTIONAL_DIM, "nmeasure"),
        "unresolved_covariance": (COUNTRY_FUNCTIONAL_DIM, "country_functional_cov"),
    }
    for name, dims in expected.items():
        if dataset[name].dims != dims:
            raise ValueError(f"Serialized CO2 country {name} must have dimensions {dims!r}; prepare again.")
    functional_coords = coordinates_on_dims(dataset["functional_mean"], {COUNTRY_FUNCTIONAL_DIM})
    state_coords = coordinates_on_dims(inputs["alpha_prior_mean"], {state_dim})
    observation_coords = coordinates_on_dims(inputs["mf"], {"nmeasure"})

    def restored(name: str, coords: Mapping[str, Any]) -> xr.DataArray:
        array = dataset[name]
        return xr.DataArray(array.values, dims=array.dims, coords=coords, name=name, attrs=dict(array.attrs))

    functional_mean = restored("functional_mean", functional_coords)
    covariance = dataset["unresolved_covariance"]
    return NativeFunctionalProducts(
        functional_mean=functional_mean,
        retained_response=restored("retained_response", {**functional_coords, **state_coords}),
        unresolved_observation_covariance=restored(
            "unresolved_observation_covariance", {**functional_coords, **observation_coords}
        ),
        unresolved_covariance=square_matrix(
            np.asarray(covariance.values),
            functional_mean,
            row_dim=COUNTRY_FUNCTIONAL_DIM,
            column_dim="country_functional_cov",
            name="unresolved_covariance",
            attrs=dict(covariance.attrs),
        ),
        retained_covariance=inputs["alpha_prior_covariance"],
        effective_observation_operator=inputs["H"],
        reduction_identity=str(dataset.attrs.get(REDUCTION_IDENTITY, "")),
    )


def _prepared_country_functionals(
    products: NativeFunctionalProducts,
    reduction: CoherentGaussianReduction,
    *,
    state_dim: str,
    reduced_state_dim: str,
    observation_dim: str,
) -> NativeFunctionalProducts:
    """Relabel a reduction's country functional products onto the CO2 artifact's axes."""
    if products.functional_dim != COUNTRY_FUNCTIONAL_DIM:
        raise ValueError(
            "CO2 preparation persists only country functional products on the "
            f"{COUNTRY_FUNCTIONAL_DIM!r} axis; reduce with "
            "functionals=co2_flux_country_functionals(...) and "
            f"functional_dim={COUNTRY_FUNCTIONAL_DIM!r}."
        )
    if products.state_dim != reduced_state_dim or products.observation_dim != observation_dim:
        raise ValueError("Country functional products use different axes from the coherent reduction.")
    # C_alpha and H_alpha are rebound to the artifact's arrays at
    # construction, after its reduction identity is checked against the
    # products'.
    return replace(
        products,
        retained_response=products.retained_response.rename({reduced_state_dim: state_dim}),
        unresolved_observation_covariance=products.unresolved_observation_covariance.rename(
            {observation_dim: "nmeasure"}
        ),
    )


def requested_co2_facts(
    prepared: Co2PreparedInputs | Co2O2PreparedInputs, *, start_date: str | None = None,
    end_date: str | None = None, domain: str | None = None,
    recorded_facts: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """Return authoritative requested facts without inferring observation extrema.

    Explicit values fill missing provenance facts. Repeated facts must agree;
    dates compare by timestamp meaning. ``recorded_facts`` supplies declared
    configuration or handoff facts alongside numerical preparation provenance;
    all claims must agree. Only start/end dates and domain are consumed.
    Imported preparations missing facts require explicit caller values;
    observation extrema cannot recover the original requested window.
    """
    supplied = {"start_date": start_date, "end_date": end_date, "domain": domain}
    facts: dict[str, str] = {}
    for name, value in supplied.items():
        for claim in (prepared.provenance.get(name), (recorded_facts or {}).get(name), value):
            if claim is None:
                continue
            if not isinstance(claim, str) or not claim.strip():
                raise ValueError(f"CO2 preparation requires explicit requested facts: {[name]!r}.")
            if name in facts:
                recorded = facts[name]
                equivalent = (
                    pd.Timestamp(claim) == pd.Timestamp(recorded)
                    if name in {"start_date", "end_date"} else claim == recorded
                )
                if not equivalent:
                    raise ValueError(
                        f"CO2 requested {name} conflicts with preparation or declared request: {claim!r} != {recorded!r}."
                    )
            else:
                facts[name] = claim
    missing = [name for name in supplied if name not in facts]
    if missing:
        raise ValueError(f"CO2 preparation requires explicit requested facts: {missing!r}.")
    start, end = pd.Timestamp(facts["start_date"]), pd.Timestamp(facts["end_date"])
    if pd.isna(start) or pd.isna(end) or start >= end:
        raise ValueError("CO2 requested start_date must precede a valid end_date.")
    return facts


def _fit_information_marginalisation(inputs: xr.Dataset) -> tuple[xr.Dataset, xr.DataArray | None]:
    """Derive the fitted sensitivity and intercept and return the independent covariance factor.

    Args:
        inputs: CO2 inputs carrying the full-restriction arrays and optional
            prepared information mask.

    Returns:
        A shallow dataset view with fitted sensitivity and intercept, and the
        factor of the extra observation covariance. With no selected states,
        return the original dataset and no factor.
    """
    mask = inputs.get(MARGINALISED_STATES)
    if mask is None:
        return inputs, None
    (mask,) = materialize_together(mask, purpose="CO2 information-threshold mask")
    if not bool(mask.any()):
        return inputs, None
    state_dim = str(inputs["alpha_prior_mean"].dims[0])
    operator, covariance, prior_mean, intercept = materialize_together(
        inputs["H"].transpose("nmeasure", state_dim),
        inputs["alpha_prior_covariance"],
        inputs["alpha_prior_mean"],
        inputs["fixed_prior_contribution"],
        purpose="CO2 information marginalisation",
    )
    terms = marginalisation_terms(
        retained_covariance=covariance,
        effective_observation_operator=operator,
        marginalised=mask,
    )
    fitted_operator = terms.effective_observation_operator
    fitted_intercept = intercept + xr.dot(operator - fitted_operator, prior_mean, dim=state_dim)
    return inputs.assign(
        H=fitted_operator.transpose(*inputs["H"].dims).variable,
        fixed_prior_contribution=fitted_intercept.assign_attrs(intercept.attrs).variable,
    ), terms.unresolved_factor


def _record_information_selection(
    mapped: xr.Dataset,
    selection: InformationSelection,
    *,
    state_dim: str,
    reduced_state_dim: str,
    observation_dim: str,
) -> None:
    """Save threshold diagnostics and deactivate marginalised states in place.

    ``mapped`` is the dataset under construction by :func:`prepare_co2_inputs`.
    """
    diagnostics = {
        "state_information": selection.information,
        "state_information_threshold": selection.threshold,
        MARGINALISED_STATES: selection.marginalised,
    }
    for name, array in diagnostics.items():
        mapped[name] = _borrow_without_axis_coordinates(
            _renamed(array, {reduced_state_dim: state_dim}, name=name), state_dim
        )
    increase = selection.unresolved_variance_increase
    mapped["state_information_variance_increase"] = _borrow_without_axis_coordinates(
        _renamed(increase, {observation_dim: "nmeasure"}, name="state_information_variance_increase"),
        "nmeasure",
    )
    marginalised = mapped[MARGINALISED_STATES]
    if not bool(marginalised.any()):
        return
    active = mapped["state_is_active"] if "state_is_active" in mapped else xr.ones_like(marginalised)
    fixed = mapped["state_fixed_value"] if "state_fixed_value" in mapped else xr.full_like(
        mapped["alpha_prior_mean"], 1.0, dtype=float
    )
    mapped["state_is_active"] = (active.astype(bool) & ~marginalised).variable
    mapped["state_fixed_value"] = xr.where(
        marginalised, mapped["alpha_prior_mean"], fixed
    ).assign_attrs(units="1").variable

_PREPARATION_AGGREGATION_KEYS = ("aggregation_error", "aggregation_error_rank_selection", "temporal_aggregation_error")


def _rank_reference(
    reference_covariance: xr.DataArray,
    *,
    unresolved: xr.DataArray,
    observation_index: Any,
    observation_dim: str,
    observation_units: str,
) -> tuple[xr.DataArray, np.ndarray, dict[str, Any]]:
    """Resolve the rank reference to dense values through the labelled-covariance contract.

    Check both axes and resolve squared mole-fraction units while the
    reference is labelled, then materialize it with the unresolved covariance.

    Returns:
        The materialized unresolved covariance, the reference values in
        observation units squared, and the JSON-safe reference description.
    """
    require_reference_labels(
        reference_covariance,
        observation_index=observation_index,
        row_dims=("nmeasure", observation_dim),
    )
    reference_units = reference_covariance.attrs.get("units")
    unit_scale = squared_mole_fraction_scale(reference_units, observation_units, name="reference_covariance")
    unresolved, reference = materialize_together(
        unresolved, reference_covariance, purpose="aggregation-error and reference covariances for the rank rule"
    )
    supplied = reference.attrs.get("description")
    try:
        supplied_description = json.loads(supplied) if isinstance(supplied, str) else supplied
    except ValueError:
        supplied_description = supplied
    description = {
        "description": supplied_description,
        "name": None if reference.name is None else str(reference.name),
        "units": str(reference_units),
        "observation_units": observation_units,
        "unit_scale_to_observation_units_squared": unit_scale,
        "representation": "dense",
    }
    values = np.asarray(reference.values, dtype=float)
    if unit_scale != 1.0:
        values = values * unit_scale
    return unresolved, values, description


def prepare_co2_inputs(
    canonical_inputs: PreparedInputs,
    reduction: CoherentGaussianReduction,
    *,
    aggregation_error_rank: int | WhitenedRankRule | None = WhitenedRankRule(),
    reference_covariance: xr.DataArray | None = None,
    bc_centering_weights: xr.DataArray | None = None,
    provenance: Mapping[str, Any] | None = None,
    information_selection: InformationSelection | None = None,
    prior_marginal: xr.DataArray | None = None,
    latent_correlation_floor: float | None = None,
    temporal_aggregation_covariance: xr.DataArray | None = None,
) -> Co2PreparedInputs:
    """Map one coherent Gaussian reduction into the CO2 replay contract.

    The reduction supplies the effective sensitivity, retained prior, affine
    intercept, and unresolved covariance. Its sensitivity replaces any
    canonical ``H``. By default, the LRPD rank comes from the unresolved
    covariance's spectrum whitened by a reference mismatch covariance (see
    :class:`~openghg_inversions.observation_error.WhitenedRankRule`), keeping
    every mode with whitened eigenvalue above 0.1. The rule needs a
    ``reference_covariance`` chosen by the caller; there is no universal
    default. ``None`` stores the
    unresolved covariance exactly; ranks larger than the observation count are
    capped at that count, and the actual factor width may be smaller when the
    covariance has lower numerical rank.

    Inputs are borrowed and are not mutated. The returned artifact retains the
    canonical observations, observation error, optional boundary data, state
    activity, basis functions, and site metadata. Observation and retained-state
    dimensions must be labelled and aligned between the canonical inputs and
    reduction. Concentration units must be compatible at the same numeric scale;
    values are not converted.

    Selecting LRPD storage eagerly materializes the complete unresolved
    covariance and computes its full dense eigendecomposition, plus, for the
    rank rule, a dense reference covariance, its Cholesky factorization and
    one dense whitened eigenvalue decomposition. The retained rank
    reduces the saved payload and downstream structured-likelihood cost, not
    this preparation cost.

    Args:
        canonical_inputs: Canonical RHIME observations and metadata whose
            observation and retained-state labels match ``reduction``. State
            labels come from the basis when no projected ``H`` is supplied.
        reduction: One coherent Gaussian reduction containing all linked
            retained-prior and observation products.
        aggregation_error_rank: Whitened-spectrum rank rule (threshold, KL
            budget and optional explicit rank), defaulting to
            ``WhitenedRankRule()``. A positive integer is an explicit rank for
            benchmarking. With a ``reference_covariance`` it is equivalent to
            ``WhitenedRankRule(rank=...)``: the spectrum is still computed and
            recorded, with a ``UserWarning`` when the rank is below the rule
            rank. Without one, the rank is used as given and no rank
            selection is recorded. Values
            larger than the observation count are capped at that count; the
            actual factor width is further limited by numerical positive
            rank. Pass ``None`` to store the exact dense covariance.
            Provenance ``aggregation_error_rank`` records the request (the
            integer, ``"whitened_spectrum"`` or ``None``), and
            ``aggregation_error_rank_selection`` records the reference
            description, the count above the threshold, the chosen rank and
            the dropped-mode KL.
        reference_covariance: Reference mismatch covariance :math:`R_0` for
            the rank rule, required with a ``WhitenedRankRule``. Supply a
            labelled positive-definite covariance in canonical observation
            order on both axes, with squared mole-fraction units and an
            optional ``description`` attribute recorded in provenance. For
            example, evaluate a mismatch covariance at fixed parameters with
            :func:`~openghg_inversions.models.fixed_ou.fixed_ou_mismatch_covariance`.
            Only valid with low-rank storage.
        bc_centering_weights: Positive dimensionless averaging weights on
            ``(bc_curtain, bc_period)``, with interval start times as period
            labels. Raw transport stays spatial and reusable; binding stacks
            these weights against the selected fit calendar. Model construction
            normalizes them to sum to one. Omit to retain existing weights.
        provenance: Optional JSON-serializable project or preparation
            provenance. The reduction strategy and LRPD diagnostics are added
            by this boundary.
        information_selection: Optional result of
            :func:`~openghg_inversions.coherent_reduction.marginalise_low_information_states`
            whose ``reduction`` is ``reduction``, the full-restriction
            reduction. The artifact keeps storing that reduction's ``H``,
            ``C_alpha`` and ``A``. The per-state information, thresholds,
            marginalised mask and added observation variance are saved as
            ``state_information``, ``state_information_threshold``,
            ``state_information_marginalised`` and
            ``state_information_variance_increase``, and summarized under
            ``provenance["information_threshold"]``. Marginalised states are
            made inactive with fixed value equal to their retained prior mean.
            The likelihood combines their separate covariance term with ``A``.
        prior_marginal: Optional marginal family name per retained state, on
            the reduction's retained-state labels. It is stored as
            ``alpha_prior_marginal`` and selects each state's marginal in the
            runners' :class:`~openghg_inversions.correlated_state.CorrelatedPrior`.
            Omit it for the lognormal prior.
        latent_correlation_floor: Optional opt-in eigenvalue floor in
            ``(0, 0.1]`` passed to that prior; see
            :class:`~openghg_inversions.correlated_state.CorrelatedPrior`.
            Requires ``prior_marginal``, and is stored as its
            ``latent_correlation_floor`` attribute.
        temporal_aggregation_covariance: Fixed positive-semidefinite covariance
            of independent, mass-conserving hourly innovations, on the same axes
            and numeric units as the unresolved covariance. It is added before
            compression. The innovations must have zero monthly country totals.

    When ``reduction.functional_products`` is present, it is persisted as the
    artifact's :attr:`Co2PreparedInputs.country_functionals` so staged outputs
    can report complete native country totals; its row count, units and
    labels are summarized under ``provenance["country_functionals"]``. To
    request it, pass
    ``functionals=co2_flux_country_functionals(flux, countries)`` and
    ``functional_dim="country_functional"`` to
    :func:`~openghg_inversions.coherent_reduction.reduce_native_gaussian`,
    using the signed reference flux the affine reconstruction will carry.
    The products must be full-restriction products of ``reduction``, and
    ``aggregation_error_rank`` must be ``None``: they use the exact
    unresolved covariance, so the artifact must store the exact ``A`` too.

    Returns:
        A structurally validated, serializable artifact accepted by both CO2
        runners.

    Raises:
        ValueError: If labels, dimensions, units, rank, covariance
            representation, or provenance are invalid.
    """
    if information_selection is not None and information_selection.reduction is not reduction:
        raise ValueError("information_selection must describe the supplied coherent reduction.")
    canonical = canonical_inputs.validated()
    inputs = canonical.inv_inputs
    if "mf" not in inputs:
        raise ValueError("Canonical CO2 inputs require 'mf'.")
    observations = inputs["mf"]
    if observations.dims != ("nmeasure",):
        raise ValueError("Canonical CO2 observations must have dimensions ('nmeasure',).")
    observation_index = _require_axis(observations, "nmeasure", name="Canonical observations")

    if "H" in inputs:
        canonical_sensitivity = inputs["H"]
        state_dims = [str(dim) for dim in canonical_sensitivity.dims if dim != "nmeasure"]
        if canonical_sensitivity.ndim != 2 or len(state_dims) != 1:
            raise ValueError("Canonical CO2 H must have one observation and one retained-state dimension.")
        state_dim = state_dims[0]
        state_index = _require_axis(canonical_sensitivity, state_dim, name="Canonical sensitivity")
    else:
        operator = canonical.basis_functions.operator
        state_dim = operator.meta.state_dim
        state_index = _require_axis(operator.basis_matrix, state_dim, name="Canonical basis")

    reduced_mean = reduction.retained_mean
    if reduced_mean.ndim != 1:
        raise ValueError("Coherent retained_mean must be one-dimensional.")
    reduced_state_dim = str(reduced_mean.dims[0])
    _require_same_axis(reduced_mean, reduced_state_dim, state_index, name="Coherent retained_mean")

    intercept = reduction.observation_intercept
    if intercept.ndim != 1:
        raise ValueError("Coherent observation_intercept must be one-dimensional.")
    observation_dim = str(intercept.dims[0])
    for name, array in (
        ("native_observation_mean", reduction.native_observation_mean),
        ("observation_intercept", intercept),
    ):
        if array.dims != (observation_dim,):
            raise ValueError(f"Coherent {name} must have dimensions ({observation_dim!r},).")
        _require_same_axis(array, observation_dim, observation_index, name=f"Coherent {name}")

    effective = reduction.effective_observation_operator
    if effective.dims != (observation_dim, reduced_state_dim):
        raise ValueError("Coherent effective_observation_operator must be observation-by-state.")
    _require_same_axis(effective, observation_dim, observation_index, name="Coherent operator")
    _require_same_axis(effective, reduced_state_dim, state_index, name="Coherent operator")

    retained_covariance = reduction.retained_covariance
    if retained_covariance.ndim != 2 or retained_covariance.dims[0] != reduced_state_dim:
        raise ValueError("Coherent retained_covariance must be state-by-state.")
    reduced_covariance_dim = str(retained_covariance.dims[1])
    _require_same_axis(
        retained_covariance,
        reduced_state_dim,
        state_index,
        name="Coherent retained covariance rows",
    )
    if not retained_covariance.indexes[reduced_covariance_dim].equals(state_index):
        raise ValueError("Coherent retained covariance columns must match the retained states.")

    unresolved = reduction.unresolved_observation_covariance
    if unresolved.ndim != 2 or unresolved.dims[0] != observation_dim:
        raise ValueError("Coherent unresolved_observation_covariance must be observation-by-observation.")
    observation_covariance_dim = str(unresolved.dims[1])
    _require_same_axis(unresolved, observation_dim, observation_index, name="Unresolved covariance rows")
    if not unresolved.indexes[observation_covariance_dim].equals(observation_index):
        raise ValueError("Unresolved covariance columns must match the observations.")

    observation_units = observations.attrs.get("units")
    if not observation_units:
        raise ValueError("Canonical CO2 observations require units.")
    for name, array in (
        ("effective_observation_operator", effective),
        ("native_observation_mean", reduction.native_observation_mean),
        ("observation_intercept", intercept),
    ):
        _require_equivalent_units(
            array.attrs.get("units"),
            str(observation_units),
            name=f"Coherent {name}",
        )
    if reduced_mean.attrs.get("units") != "1" or retained_covariance.attrs.get("units") != "1":
        raise ValueError("Coherent retained prior mean and covariance must be dimensionless.")
    _require_equivalent_units(
        unresolved.attrs.get("units"),
        f"({observation_units})**2",
        name="Coherent unresolved_observation_covariance",
    )
    if temporal_aggregation_covariance is not None:
        temporal = temporal_aggregation_covariance
        if temporal.dims != unresolved.dims:
            raise ValueError("Temporal aggregation covariance must use the unresolved covariance dimensions.")
        for dim in (observation_dim, observation_covariance_dim):
            _require_same_axis(temporal, dim, unresolved.get_index(dim), name="Temporal aggregation covariance")
        _require_equivalent_units(
            temporal.attrs.get("units"), f"({observation_units})**2", name="Temporal aggregation covariance",
        )
        values = np.asarray(temporal.values)
        if not np.isfinite(values).all() or not np.allclose(values, values.T, atol=0):
            raise ValueError("Temporal aggregation covariance must be finite and symmetric.")
        # A diagonal shift tolerates roundoff in rank-deficient covariance products.
        scale = np.max(np.abs(np.diag(values)), initial=0.0)
        if scale == 0:
            if np.any(values):
                raise ValueError("Temporal aggregation covariance must be positive semidefinite.")
        else:
            regularized = np.array(values, dtype=np.float64, order="F")
            regularized.flat[::len(regularized) + 1] += _PSD_TOLERANCE * scale
            try:
                cho_factor(regularized, overwrite_a=True, check_finite=False)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Temporal aggregation covariance must be positive semidefinite.") from exc
        functionals = reduction.functional_products
        if functionals is not None and functionals.reduction_identity != reduction.identity:
            raise ValueError("Country functional products belong to a different coherent reduction.")
        unresolved = unresolved.copy(data=unresolved.values + values)
        reduction = replace(reduction, unresolved_observation_covariance=unresolved)
        if functionals is not None:
            # Mass-conserving innovations only change the observation block of the joint covariance.
            reduction = replace(reduction, functional_products=replace(functionals, reduction_identity=reduction.identity))
    rank_rule: WhitenedRankRule | None
    if aggregation_error_rank is None or isinstance(aggregation_error_rank, WhitenedRankRule):
        rank_rule = aggregation_error_rank
    elif (
        isinstance(aggregation_error_rank, bool)
        or not isinstance(aggregation_error_rank, int)
        or aggregation_error_rank < 1
    ):
        raise ValueError("aggregation_error_rank must be a positive integer, a WhitenedRankRule or None.")
    else:
        rank_rule = WhitenedRankRule(rank=aggregation_error_rank)
    if reference_covariance is not None:
        if not isinstance(reference_covariance, xr.DataArray):
            raise TypeError("reference_covariance must be a labelled DataArray or None.")
        if rank_rule is None:
            raise ValueError("reference_covariance applies only to low-rank storage, not aggregation_error_rank=None.")
    elif isinstance(aggregation_error_rank, WhitenedRankRule):
        raise ValueError(
            "The whitened rank rule needs reference_covariance; there is no universal reference mismatch "
            "covariance. Pass a labelled covariance, for example from fixed_ou_mismatch_covariance "
            "evaluated at representative amplitudes and time scales. Alternatively pass an "
            "explicit integer aggregation_error_rank, or None to store the covariance exactly."
        )

    if reduction.functional_products is not None and aggregation_error_rank is not None:
        raise ValueError(
            "Country functional products use the exact unresolved covariance, so complete country outputs "
            "require the exact dense A: prepare with aggregation_error_rank=None."
        )
    target_representation_dim = "nmeasure_cov" if rank_rule is None else "agg_rank"
    mapped = _without_aggregation_payload(
        inputs,
        target_dim=target_representation_dim,
    ).drop_vars(
        (
            "H",
            "alpha_prior_mean",
            "alpha_prior_covariance",
            "fixed_prior_contribution",
        ),
        errors="ignore",
    )
    mapped["H"] = _borrow_without_axis_coordinates(
        _renamed(
            effective,
            {observation_dim: "nmeasure", reduced_state_dim: state_dim},
            name="H",
        ),
        "nmeasure",
    )
    mapped["alpha_prior_mean"] = _renamed(
        reduced_mean,
        {reduced_state_dim: state_dim},
        name="alpha_prior_mean",
    )
    state_covariance_dim = f"{state_dim}_cov"
    mapped["alpha_prior_covariance"] = _renamed(
        retained_covariance,
        {reduced_state_dim: state_dim, reduced_covariance_dim: state_covariance_dim},
        name="alpha_prior_covariance",
    )
    mapped = mapped.drop_vars(ALPHA_PRIOR_MARGINAL, errors="ignore")
    floor = _checked_latent_correlation_floor(latent_correlation_floor)
    if floor is not None and prior_marginal is None:
        raise ValueError("latent_correlation_floor requires prior_marginal.")
    if prior_marginal is not None:
        if prior_marginal.dims != (reduced_state_dim,):
            raise ValueError("prior_marginal must use the reduction's retained-state dimension.")
        _require_same_axis(prior_marginal, reduced_state_dim, state_index, name="prior_marginal")
        marginal = _renamed(prior_marginal, {reduced_state_dim: state_dim}, name=ALPHA_PRIOR_MARGINAL)
        marginal = marginal.copy(data=np.asarray(marginal.values, dtype=object).astype(str))
        marginal.attrs = {} if floor is None else {LATENT_CORRELATION_FLOOR: floor}
        mapped[ALPHA_PRIOR_MARGINAL] = marginal
    mapped["fixed_prior_contribution"] = _borrow_without_axis_coordinates(
        _renamed(
            intercept,
            {observation_dim: "nmeasure"},
            name="fixed_prior_contribution",
        ),
        "nmeasure",
    )

    if bc_centering_weights is not None:
        from openghg_inversions.models.boundary.contracts import RawCenteredSensitivity, validate_centering_weights

        weights = bc_centering_weights.transpose("bc_curtain", "bc_period")
        validate_centering_weights(weights)
        # Mapping preserves the already prepared raw transport structure; the
        # artifact's own validation requires the matching centered operands.
        mapped = RawCenteredSensitivity.with_centering_weights(cast(RawCenteredSensitivity, mapped), weights)

    approximation = None
    rank_selection: dict[str, Any] = {}
    if rank_rule is None:
        mode: Co2AggregationErrorMode = "dense"
        mapped[AGGREGATION_ERROR_COVARIANCE] = _borrow_without_axis_coordinates(
            _renamed(
                unresolved,
                {observation_dim: "nmeasure", observation_covariance_dim: "nmeasure_cov"},
                name=AGGREGATION_ERROR_COVARIANCE,
            ),
            "nmeasure",
        )
    elif reference_covariance is None:
        # An explicit integer rank without a reference is a plain LRPD request with nothing to screen against.
        assert isinstance(aggregation_error_rank, int)
        approximation = prepare_low_rank_aggregation_error(
            unresolved,
            rank=min(aggregation_error_rank, unresolved.sizes[observation_dim]),
            output_dim=observation_dim,
            covariance_dim=observation_covariance_dim,
        )
    else:
        unresolved, reference, reference_description = _rank_reference(
            reference_covariance,
            unresolved=unresolved,
            observation_index=observation_index,
            observation_dim=observation_dim,
            observation_units=str(observation_units),
        )
        approximation, rank_selection = _prepare_whitened_low_rank_aggregation_error(
            unresolved,
            reference,
            rank_rule,
            reference_description=reference_description,
            output_dim=observation_dim,
            covariance_dim=observation_covariance_dim,
        )
    if approximation is not None:
        selected = approximation.aggregation_error
        assert selected.factor is not None and selected.diagonal_variance is not None
        factor_dim = str(selected.factor.dims[0])
        diagonal_dim = str(selected.diagonal_variance.dims[0])
        mapped[LOW_RANK_FACTOR] = _borrow_without_axis_coordinates(
            _renamed(
                selected.factor,
                {factor_dim: "nmeasure"},
                name=LOW_RANK_FACTOR,
            ).assign_attrs({**selected.factor.attrs, "units": observation_units}),
            "nmeasure",
        )
        mapped[DIAGONAL_RESIDUAL_VARIANCE] = _borrow_without_axis_coordinates(
            _renamed(
                selected.diagonal_variance,
                {diagonal_dim: "nmeasure"},
                name=DIAGONAL_RESIDUAL_VARIANCE,
            ).assign_attrs(
                {
                    **selected.diagonal_variance.attrs,
                    "units": unresolved.attrs.get("units", f"({observation_units})^2"),
                }
            ),
            "nmeasure",
        )
        mode = "low_rank"

    metadata = dict(provenance or {})
    if information_selection is not None:
        _record_information_selection(
            mapped,
            information_selection,
            state_dim=state_dim,
            reduced_state_dim=reduced_state_dim,
            observation_dim=observation_dim,
        )
        metadata["information_threshold"] = information_selection.provenance
    # These keys describe this preparation's aggregation-error representation; never inherit them.
    for key in _PREPARATION_AGGREGATION_KEYS:
        metadata.pop(key, None)
    declared_strategy = metadata.get("projection_strategy")
    if declared_strategy is not None and declared_strategy != reduction.projection_strategy:
        raise ValueError("CO2 provenance projection_strategy conflicts with the coherent reduction.")
    metadata["projection_strategy"] = reduction.projection_strategy
    metadata["aggregation_error_rank"] = (
        "whitened_spectrum" if isinstance(aggregation_error_rank, WhitenedRankRule) else aggregation_error_rank
    )
    if temporal_aggregation_covariance is not None:
        metadata["temporal_aggregation_error"] = "mass_conserving"
    if approximation is not None:
        metadata["aggregation_error"] = dict(approximation.diagnostics)
        if rank_selection:
            metadata["aggregation_error_rank_selection"] = rank_selection
    country_functionals = None
    if reduction.functional_products is not None:
        country_functionals = _prepared_country_functionals(
            reduction.functional_products,
            reduction,
            state_dim=state_dim,
            reduced_state_dim=reduced_state_dim,
            observation_dim=observation_dim,
        )
        functional_index = country_functionals.functional_mean.indexes[COUNTRY_FUNCTIONAL_DIM]
        metadata["country_functionals"] = {
            "functional_dim": COUNTRY_FUNCTIONAL_DIM,
            "count": int(functional_index.size),
            "levels": [str(name) for name in functional_index.names],
            "units": country_functionals.functional_mean.attrs.get("units"),
            "scope": "full-restriction products of the coherent reduction",
        }
    elif "country_functionals" in metadata:
        raise ValueError("CO2 provenance country_functionals is reserved for persisted functional products.")
    return Co2PreparedInputs(
        PreparedInputs(
            inv_inputs=mapped,
            basis_functions=canonical.basis_functions,
            site_metadata=canonical.site_metadata,
        ),
        aggregation_error_mode=mode,
        provenance=metadata,
        country_functionals=country_functionals,
        native_reduction_identity=reduction.native_identity,
    )


def check_prepared_boundary(
    inputs: xr.Dataset, boundary: Choice | None, representation: BoundaryRepresentation | None = None,
) -> None:
    """Reject prepared inputs whose boundary data cannot serve the configured choice.

    A saved preparation can serve several model configurations, so an omitted
    ``representation`` accepts any representation the choice can bind; an
    explicit one must match exactly. Weighted additive choices also check the
    stored weight labels against the selected observation calendar without
    materializing numerical payloads.

    Args:
        inputs: Prepared ``inv_inputs``.
        boundary: Configured boundary choice, or ``None``.
        representation: Explicitly requested representation, or ``None``.

    Raises:
        ValueError: If the boundary data are missing, in another representation,
            or lack centering weights that match the choice's curtain and period
            labels.
    """
    needs = boundary_preparation(boundary, representation)
    if inputs.attrs.get("boundary_representation") == "centered-v1":
        actual: str | None = "centered"
    else:
        actual = "ordinary" if "H_bc" in inputs else None
    if actual is None:
        if boundary is not None or representation is not None:
            raise ValueError("The prepared inputs have no boundary sensitivity, but a boundary is configured.")
        return
    # Without an explicit request, only a centered-only choice constrains the artifact.
    required = representation or ("centered" if needs.representation == "centered" else None)
    if required is not None and required != actual:
        raise ValueError(
            f"The prepared inputs have {actual} boundary sensitivity, but {required} is required; "
            f"prepare again with boundary_representation={required!r}."
        )
    if needs.centering_weights and boundary is not None:
        if "bc_centering_weights" not in inputs:
            raise ValueError("The weighted additive boundary requires prepared bc_centering_weights.")
        validate_centering_weight_labels(
            inputs.bc_centering_weights, inputs.mf, inputs.indexes["bc_region"],
            frequency=boundary.frequency, anchor_time=boundary.anchor_time,
        )


__all__ = [
    "CO2_PREPARED_INPUTS_SCHEMA",
    "CO2_PREPARED_INPUTS_SCHEMA_VERSION",
    "Co2PreparedInputs",
    "check_prepared_boundary",
    "prepare_co2_inputs",
    "requested_co2_facts",
]
