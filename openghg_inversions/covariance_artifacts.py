"""Versioned persistence for labelled covariance products and coherent reductions.

Two artifact classes share one layout and one identity convention:

* :class:`NativeCovarianceProductsArtifact` persists
  :class:`~openghg_inversions.basis.covariance_products.NativeCovarianceProducts`
  in either observation-covariance view, optionally without the dense
  prolongation ``U_*``;
* :class:`CoherentReductionArtifact` persists
  :class:`~openghg_inversions.coherent_reduction.CoherentGaussianReduction`.
  It omits ``U_*``, ``H B Pi.T`` and ``H B H.T``, which its stored blocks
  already determine. It records the reduction's ``native_identity``, so
  ``reduction.identity`` survives a round trip. Schema version 1 does not
  persist ``functional_products``; saving a reduction that has them fails
  instead of dropping them.

Each class saves with ``save(path)`` and loads with ``load(path)``, and
converts to and from an in-memory :class:`xarray.DataTree` with
``to_datatree()`` and ``from_datatree(tree)``, for example to nest an
artifact in a larger tree.

Layout
------
Each artifact is a :class:`xarray.DataTree`::

    /               header attributes only
    /covariance     the covariance action's own ``to_dataset()`` configuration
    /<axes node>    every logical-axis coordinate, stored once
      /<product>    one variable named after the group, without
                    coordinates of its own

The axes node is ``products`` or ``reduction``. Product groups inherit its
coordinates, so xarray aligns them on build and on load. A coordinate shared
by several products must have equal labels in each. It is stored once, with
the union of the attributes the products give it; conflicting attribute
values are refused. MultiIndexes are
expanded with :func:`~openghg_inversions.serialization.encode_multiindexes_for_storage`.

The layout is declared as ``xarray_validate`` schemas in this module: the
required header attributes of each artifact (``_root_schema``), the axes
node (``_axes_schema``) and each product group with its dtype,
dimensions and storage attributes (``_product_schema``). The same
schemas check a tree when it is built and when it is read. Relationships
that a per-node schema cannot state are checked alongside them: the
logical-axis declaration, mirrored column axes, the gathered indices of
``Pi``, units across products, the embedded covariance's native axes,
``C_alpha`` and ``source_id``.

Logical axes
------------
The ``openghg_inversions:axes`` attribute of the axes node declares the
logical axes ``state``, ``observation`` and ``native`` and the column axes
``state_column`` and, for a dense observation covariance,
``observation_column``. A column axis records the row axis it mirrors and an
explicit map from each row coordinate name (index, MultiIndex levels and
auxiliary coordinates) to its column counterpart. The map is read from the
column naming of :mod:`openghg_inversions._labelled_matrices` when saving and
used, never re-derived, when loading. Both save and load require each column
axis to have exactly the labels of its row axis, and the attributes they
share to be equal.

Values and attributes
---------------------
Products are stored as float64, except that ``U_*`` may be stored as float32
(``prolongation_dtype="float32"``). ``U_*`` only lifts retained values into
native space, and ``H_alpha`` is stored separately. ``C_alpha`` is factorized,
``A`` involves cancellation and the observation-side products feed ``A``, so
they stay float64, as does the sparse ``Pi``. A sparse restriction ``Pi``
of any dimensionality is stored with CF compression by gathering: a
``restriction_entry`` dimension, an integer coordinate of flat indices with
a ``compress`` attribute, and the stored values. It loads back as a
zero-fill :class:`sparse.COO` without being densified. A product's ``units``
stay a plain CF attribute. Its other attributes are kept as one JSON string,
so Booleans and floats round-trip as JSON values; tuples become lists.

Reading
-------
``load`` opens the file lazily and checks the layout from metadata.
``Pi``, ``C_alpha`` and the state- and observation-length vectors are read
at once, because they are small and the checks need them. ``U_*`` and the
observation-by-state and observation-by-observation matrices stay
Dask-backed until they are used. The file stays open while they are, so do
not overwrite it in the meantime.

Readers require the attributes, groups and variables the layout declares
and ignore any others, such as a NetCDF ``history`` attribute added later.
Unknown metadata is not carried into the loaded objects.

Loading checks that values read at once are finite, that ``C_alpha`` is
symmetric and positive definite, and that a diagonal observation covariance
is nonnegative. It does not re-derive relationships between products, such
as ``H_alpha C_alpha = H B Pi.T`` or positive semidefiniteness of ``A``;
those hold by construction in the kernel.

Identity
--------
``source_id`` identifies the inputs: the covariance configuration, the
logical restriction ``Pi`` (its dimensions, shape, labels, own attributes and
nonzero entries, so dense and sparse storage of equal values agree), the
caller's ``inputs_id`` for the sensitivity ``H`` and native mean ``m``, and
the state and observation dimensions. It does not depend on the observation
view or on whether ``U_*`` is stored, so dense, diagonal and coherent
artifacts built from the same inputs share it. It is stored in the header
and recomputed on load, which needs only ``Pi`` and the covariance
configuration. There is no digest of the whole file: products other than
``Pi`` are not covered by an identity check, and the identity is only as
trustworthy as the caller's ``inputs_id``. The coherent reduction's own
``reduction.identity`` covers ``C_alpha``, ``H_alpha`` and ``A`` when it is
computed.

Schema evolution
----------------
These are internal artifacts with no compatibility guarantee. A change to
the required layout, its meaning or the ``source_id`` canonicalization
increments ``schema_version``; optional metadata that readers may ignore
does not. Readers accept only the current version and keep no readers for
earlier ones: an artifact from another version fails with an instruction to
save it again. The embedded covariance configuration and the MultiIndex
metadata keep their own independent versions.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Literal, get_args

from dask.base import compute, is_dask_collection
import numpy as np
import pandas as pd
from sparse import COO, SparseArray  # type: ignore[import-untyped]
import xarray as xr
from xarray_validate import (
    AttrSchema,
    AttrsSchema,
    CoordsSchema,
    DataArraySchema,
    DatasetSchema,
    SchemaError,
    ValidationContext,
)

from openghg_inversions._serialization_codecs import _copy_json_mapping, _json_value
from openghg_inversions.array_ops import materialize_together
from openghg_inversions.basis.covariance_products import (
    NativeCovarianceProducts,
    covariance_natural_prolongation,
)
from openghg_inversions.coherent_reduction import CoherentGaussianReduction
from openghg_inversions.native_covariance import SeparableExponentialCovariance
from openghg_inversions.serialization import (
    MULTIINDEX_DIMS_ATTR,
    encode_multiindexes_for_storage,
    open_datatree_lazy,
    restore_declared_multiindexes,
    save_datatree,
)
from openghg_inversions.source_covariance import IndependentSourceCovariance

__all__ = ["CoherentReductionArtifact", "NativeCovarianceProductsArtifact"]

PRODUCTS_SCHEMA = "openghg_inversions.native_covariance_products"
COHERENT_SCHEMA = "openghg_inversions.coherent_gaussian_reduction"
SCHEMA_VERSION = 1

AXES_ATTR = "openghg_inversions:axes"
ATTRS_ATTR = "openghg_inversions:attrs"
STORAGE_ATTR = "openghg_inversions:storage"
GATHERED_DIM = "restriction_entry"

ProlongationDtype = Literal["float64", "float32"]
# Storage dtypes each product may use. Only U_* may be float32: it is read back
# only to lift retained values into native space, while H_alpha is stored
# separately. C_alpha is factorized, A involves cancellation, and the
# observation-side products feed A, so they and the sparse Pi stay float64.
_DEFAULT_STORAGE_DTYPES = ("float64",)
_STORAGE_DTYPES = {"prolongation": tuple(get_args(ProlongationDtype))}

SerializableCovariance = SeparableExponentialCovariance | IndependentSourceCovariance
_COVARIANCE_TYPES: dict[str, type[SerializableCovariance]] = {
    SeparableExponentialCovariance.schema: SeparableExponentialCovariance,
    IndependentSourceCovariance.schema: IndependentSourceCovariance,
}

# Logical axes of each product, in dimension order. "native" expands to the
# ordered native dimensions.
_PRODUCT_AXES: dict[str, tuple[str, ...]] = {
    "restriction": ("state", "native"),
    "prolongation": ("native", "state"),
    "state_covariance": ("state", "state_column"),
    "effective_observation_operator": ("observation", "state"),
    "observation_state_cross_covariance": ("observation", "state_column"),
    "native_observation_covariance": ("observation", "observation_column"),
}
_DIAGONAL_OBSERVATION_AXES = ("observation",)
_COHERENT_AXES: dict[str, tuple[str, ...]] = {
    "restriction": ("state", "native"),
    "retained_mean": ("state",),
    "retained_covariance": ("state", "state_column"),
    "effective_observation_operator": ("observation", "state"),
    "native_observation_mean": ("observation",),
    "observation_intercept": ("observation",),
    "unresolved_observation_covariance": ("observation", "observation_column"),
}
_OPTIONAL_PRODUCTS = frozenset({"prolongation"})
# Two-dimensional products that stay Dask-backed on load: U_* is native by
# state, the others are observation by state or observation by observation.
_LAZY_PRODUCTS = frozenset(
    {
        "prolongation",
        "effective_observation_operator",
        "observation_state_cross_covariance",
        "native_observation_covariance",
        "unresolved_observation_covariance",
    }
)

# Products in "1"; products linear in H share its units; quadratic ones use (u)^2.
_DIMENSIONLESS = {"restriction", "prolongation", "state_covariance", "retained_mean", "retained_covariance"}
_LINEAR_IN_H = {
    "effective_observation_operator",
    "observation_state_cross_covariance",
    "native_observation_mean",
    "observation_intercept",
}
_QUADRATIC_IN_H = {"native_observation_covariance", "unresolved_observation_covariance"}

NATIVE_FAMILY = "gaussian"
REDUCTION_KIND = "exact_gaussian_conditional"
_AXES_NODE = {PRODUCTS_SCHEMA: "products", COHERENT_SCHEMA: "reduction"}

_RESERVED_NAMES = {
    *_PRODUCT_AXES,
    *_COHERENT_AXES,
    GATHERED_DIM,
    "covariance",
    "products",
    "reduction",
}


@dataclass(frozen=True, slots=True, eq=False)
class NativeCovarianceProductsArtifact:
    """Native-covariance products with the metadata that binds their inputs.

    Attributes:
        products: The labelled product blocks. ``products.prolongation`` is
            ``None`` when the artifact was saved without ``U_*``.
        covariance: The native covariance action ``B`` that defined the
            products. Its configuration is embedded in the artifact.
        inputs_id: Non-empty identifier of the source of the sensitivity
            ``H``, for example a prepared-inputs content identifier. ``H`` is
            not persisted, so this is how the artifact names it.
        provenance: JSON object of basis or projection provenance, frozen
            read-only.

    Notes:
        :attr:`source_id` is computed from current content, never cached.
        The contained DataArrays are borrowed and remain mutable.
    """

    products: NativeCovarianceProducts
    covariance: SerializableCovariance
    inputs_id: str
    provenance: Mapping[str, Any] = MappingProxyType({})

    def __post_init__(self) -> None:
        """Validate binding metadata and freeze the provenance mapping."""
        _check_binding_fields(self.covariance, self.inputs_id)
        if not isinstance(self.products, NativeCovarianceProducts):
            raise TypeError("products must be NativeCovarianceProducts")
        object.__setattr__(self, "provenance", _frozen_json_object(self.provenance, "provenance"))

    @property
    def source_id(self) -> str:
        """Return the identity of the inputs; see the module's Identity section.

        Returns:
            ``"sha256:"`` followed by a hexadecimal digest.
        """
        return _source_id(
            self.covariance,
            self.products.restriction,
            self.inputs_id,
            observation_dim=str(self.products.effective_observation_operator.dims[0]),
        )

    def with_prolongation(self, *, rhs_block_size: int = 64) -> NativeCovarianceProductsArtifact:
        """Return this artifact with ``U_*`` present, rebuilding it if needed.

        ``U_* = B Pi.T C_alpha^-1`` is rebuilt from the embedded covariance
        configuration, the stored ``Pi`` and ``C_alpha`` with
        :func:`~openghg_inversions.basis.covariance_products.covariance_natural_prolongation`.
        The result matches the stored ``U_*`` up to floating-point roundoff.
        This artifact is not mutated.

        Args:
            rhs_block_size: Retained states per covariance application.

        Returns:
            ``self`` if ``U_*`` is present, otherwise a new artifact with the
            rebuilt ``U_*``. :attr:`source_id` is unchanged.
        """
        if self.products.prolongation is not None:
            return self
        prolongation = covariance_natural_prolongation(
            self.covariance,
            self.products.restriction,
            self.products.state_covariance,
            rhs_block_size=rhs_block_size,
        )
        return replace(self, products=replace(self.products, prolongation=prolongation))

    def to_datatree(
        self,
        *,
        include_prolongation: bool = True,
        prolongation_dtype: ProlongationDtype = "float64",
    ) -> xr.DataTree:
        """Encode the artifact as a versioned DataTree.

        Lazy payloads are computed once; a sparse restriction stays sparse.
        The artifact is not mutated. The tree is checked against the layout
        schemas before it is returned.

        Args:
            include_prolongation: Store the dense ``U_*``. When false, it can
                be rebuilt after loading with :meth:`with_prolongation`.
            prolongation_dtype: Storage precision of ``U_*``. ``"float32"``
                halves its size; ``U_*`` only lifts retained values into
                native space, so its rounding does not reach ``H_alpha`` or
                ``A``. Every other product is stored as float64.

        Returns:
            The encoded tree, with a ``source_id`` root attribute.

        Raises:
            ValueError: If labels, units, names or dtypes cannot be stored
                under the layout, or ``U_*`` is requested but absent.
        """
        tree = _encode_products(
            self, include_prolongation=include_prolongation, prolongation_dtype=prolongation_dtype
        )
        _read_layout(tree, PRODUCTS_SCHEMA)
        return tree

    def save(
        self,
        path: str | Path,
        *,
        include_prolongation: bool = True,
        prolongation_dtype: ProlongationDtype = "float64",
    ) -> None:
        """Save the artifact to NetCDF or Zarr.

        Args:
            path: Destination ending in ``.nc`` or ``.zarr``.
            include_prolongation: Store the dense ``U_*``.
            prolongation_dtype: Storage precision of ``U_*``, ``"float64"``
                or ``"float32"``. Every other product is stored as float64.
        """
        tree = self.to_datatree(
            include_prolongation=include_prolongation, prolongation_dtype=prolongation_dtype
        )
        save_datatree(tree, path)

    @classmethod
    def from_datatree(cls, tree: xr.DataTree) -> NativeCovarianceProductsArtifact:
        """Validate a products tree and decode it.

        Args:
            tree: A tree in the products layout, in memory or lazily opened.

        Returns:
            The decoded artifact. Large products keep the backing of ``tree``
            (see the module's Reading section).

        Raises:
            ValueError: If the layout, labels, checked values or ``source_id``
                are invalid.
        """
        layout = _read_layout(tree, PRODUCTS_SCHEMA)
        # The root schema allows only these two values.
        stored_view = tree.attrs["observation_covariance_view"]
        view: Literal["dense", "diagonal"] = "diagonal" if stored_view == "diagonal" else "dense"
        arrays = _decode_products(layout)
        diagonal = "native_observation_covariance" if view == "diagonal" else None
        _check_numerics(arrays, square="state_covariance", diagonal=diagonal)
        products = NativeCovarianceProducts(
            restriction=arrays["restriction"],
            prolongation=arrays.get("prolongation"),
            state_covariance=arrays["state_covariance"],
            effective_observation_operator=arrays["effective_observation_operator"],
            observation_state_cross_covariance=arrays["observation_state_cross_covariance"],
            native_observation_covariance=arrays["native_observation_covariance"],
            strategy=_nonempty_string(tree.attrs["strategy"], "strategy"),
            observation_covariance_view=view,
        )
        artifact = cls(
            products=products,
            covariance=layout.covariance,
            inputs_id=_nonempty_string(tree.attrs["inputs_id"], "inputs_id"),
            provenance=_decode_json_object(tree.attrs["provenance"], "provenance"),
        )
        _check_source_id(tree, artifact.source_id)
        return artifact

    @classmethod
    def load(cls, path: str | Path) -> NativeCovarianceProductsArtifact:
        """Open and validate a products artifact; see the module's Reading section.

        Args:
            path: NetCDF or Zarr artifact written by :meth:`save`.

        Returns:
            The decoded artifact; ``products.prolongation`` is ``None`` when
            the file does not store ``U_*``, and keeps its stored float32 or
            float64 precision otherwise.

        Raises:
            ValueError: If the layout, labels, checked values or ``source_id``
                are invalid.
        """
        return cls.from_datatree(open_datatree_lazy(path))


@dataclass(frozen=True, slots=True, eq=False)
class CoherentReductionArtifact:
    """A coherent Gaussian reduction with the metadata that binds its inputs.

    Attributes:
        reduction: The labelled coherent reduction, including ``Pi``.
        covariance: The native covariance action ``B`` used by the reduction.
            Its configuration is embedded in the artifact.
        inputs_id: Non-empty identifier of the source of the sensitivity
            ``H`` and native mean ``m``.
        provenance: JSON object of basis or projection provenance, frozen
            read-only.

    Notes:
        As for :class:`NativeCovarianceProductsArtifact`, :attr:`source_id`
        is computed from content rather than stored on the object.
    """

    reduction: CoherentGaussianReduction
    covariance: SerializableCovariance
    inputs_id: str
    provenance: Mapping[str, Any] = MappingProxyType({})

    def __post_init__(self) -> None:
        """Validate binding metadata and freeze the provenance mapping."""
        _check_binding_fields(self.covariance, self.inputs_id)
        if not isinstance(self.reduction, CoherentGaussianReduction):
            raise TypeError("reduction must be a CoherentGaussianReduction")
        object.__setattr__(self, "provenance", _frozen_json_object(self.provenance, "provenance"))

    @property
    def source_id(self) -> str:
        """Return the identity of the inputs; see the module's Identity section.

        Returns:
            ``"sha256:"`` followed by a hexadecimal digest.
        """
        return _source_id(
            self.covariance,
            self.reduction.restriction,
            self.inputs_id,
            observation_dim=str(self.reduction.effective_observation_operator.dims[0]),
        )

    def to_datatree(self) -> xr.DataTree:
        """Encode the artifact as a versioned DataTree.

        Returns:
            The encoded tree, with a ``source_id`` root attribute, checked
            against the layout schemas.

        Raises:
            ValueError: If labels, units, names or dtypes cannot be stored
                under the layout, or the reduction has functional products.
        """
        tree = _encode_coherent(self)
        _read_layout(tree, COHERENT_SCHEMA)
        return tree

    def save(self, path: str | Path) -> None:
        """Save the artifact to NetCDF or Zarr.

        Args:
            path: Destination ending in ``.nc`` or ``.zarr``.
        """
        save_datatree(self.to_datatree(), path)

    @classmethod
    def from_datatree(cls, tree: xr.DataTree) -> CoherentReductionArtifact:
        """Validate a coherent-reduction tree and decode it.

        Args:
            tree: A tree in the coherent-reduction layout, in memory or
                lazily opened.

        Returns:
            The decoded artifact.

        Raises:
            ValueError: If the layout, labels, checked values or ``source_id``
                are invalid.
        """
        layout = _read_layout(tree, COHERENT_SCHEMA)
        arrays = _decode_products(layout)
        _check_numerics(arrays, square="retained_covariance", diagonal=None)
        reduction = CoherentGaussianReduction(
            restriction=arrays["restriction"],
            retained_mean=arrays["retained_mean"],
            retained_covariance=arrays["retained_covariance"],
            effective_observation_operator=arrays["effective_observation_operator"],
            native_observation_mean=arrays["native_observation_mean"],
            observation_intercept=arrays["observation_intercept"],
            unresolved_observation_covariance=arrays["unresolved_observation_covariance"],
            projection_strategy=_nonempty_string(tree.attrs["strategy"], "strategy"),
            native_identity=_native_identity(tree.attrs["native_identity"]),
        )
        artifact = cls(
            reduction=reduction,
            covariance=layout.covariance,
            inputs_id=_nonempty_string(tree.attrs["inputs_id"], "inputs_id"),
            provenance=_decode_json_object(tree.attrs["provenance"], "provenance"),
        )
        _check_source_id(tree, artifact.source_id)
        return artifact

    @classmethod
    def load(cls, path: str | Path) -> CoherentReductionArtifact:
        """Open and validate a coherent-reduction artifact.

        Args:
            path: NetCDF or Zarr artifact written by :meth:`save`.

        Returns:
            The decoded artifact.

        Raises:
            ValueError: If the layout, labels, checked values or ``source_id``
                are invalid.
        """
        return cls.from_datatree(open_datatree_lazy(path))


Artifact = NativeCovarianceProductsArtifact | CoherentReductionArtifact


# --- Encoding -----------------------------------------------------------------------------


def _encode_products(
    artifact: NativeCovarianceProductsArtifact,
    *,
    include_prolongation: bool,
    prolongation_dtype: str,
) -> xr.DataTree:
    """Build the products tree."""
    if prolongation_dtype not in _STORAGE_DTYPES["prolongation"]:
        raise ValueError(f"prolongation_dtype must be 'float64' or 'float32'; got {prolongation_dtype!r}")
    products = artifact.products
    arrays = {
        "restriction": products.restriction,
        "state_covariance": products.state_covariance,
        "effective_observation_operator": products.effective_observation_operator,
        "observation_state_cross_covariance": products.observation_state_cross_covariance,
        "native_observation_covariance": products.native_observation_covariance,
    }
    if include_prolongation:
        if products.prolongation is None:
            raise ValueError(
                "include_prolongation=True needs products with U_*; call with_prolongation() first"
            )
        arrays["prolongation"] = products.prolongation
    schema = _products_schema(products.observation_covariance_view)
    axes_node = _encode_axes_node(arrays, schema, dtypes={"prolongation": prolongation_dtype})
    return _assemble(
        artifact,
        axes_name="products",
        axes_node=axes_node,
        attrs={
            "schema": PRODUCTS_SCHEMA,
            "strategy": products.strategy,
            "observation_covariance_view": products.observation_covariance_view,
        },
    )


def _encode_coherent(artifact: CoherentReductionArtifact) -> xr.DataTree:
    """Build the coherent-reduction tree."""
    reduction = artifact.reduction
    if reduction.functional_products is not None:
        raise ValueError(
            "Coherent artifact schema version 1 does not persist functional_products; "
            "save the reduction without functionals"
        )
    arrays = {name: getattr(reduction, name) for name in _COHERENT_AXES}
    axes_node = _encode_axes_node(arrays, _COHERENT_AXES)
    return _assemble(
        artifact,
        axes_name="reduction",
        axes_node=axes_node,
        attrs={
            "schema": COHERENT_SCHEMA,
            "strategy": reduction.projection_strategy,
            "native_family": NATIVE_FAMILY,
            "reduction": REDUCTION_KIND,
            "native_identity": _native_identity(reduction.native_identity),
        },
    )


def _assemble(
    artifact: Artifact,
    *,
    axes_name: str,
    axes_node: dict[str, xr.Dataset],
    attrs: dict[str, object],
) -> xr.DataTree:
    """Combine the covariance configuration, axes node and header attributes."""
    tree = xr.DataTree.from_dict(
        {
            "/covariance": artifact.covariance.to_dataset(),
            **{f"/{axes_name}{path}": dataset for path, dataset in axes_node.items()},
        }
    )
    tree.attrs.update(
        attrs,
        schema_version=SCHEMA_VERSION,
        source_id=artifact.source_id,
        inputs_id=artifact.inputs_id,
        provenance=json.dumps(dict(artifact.provenance), sort_keys=True),
    )
    return tree


def _products_schema(view: str) -> dict[str, tuple[str, ...]]:
    """Return the logical axes of each product for one observation view."""
    if view == "diagonal":
        return {**_PRODUCT_AXES, "native_observation_covariance": _DIAGONAL_OBSERVATION_AXES}
    if view == "dense":
        return dict(_PRODUCT_AXES)
    raise ValueError(f"Unsupported observation_covariance_view {view!r}")


def _encode_axes_node(
    arrays: Mapping[str, xr.DataArray],
    schema: Mapping[str, tuple[str, ...]],
    *,
    dtypes: Mapping[str, str] | None = None,
) -> dict[str, xr.Dataset]:
    """Return the axes dataset at ``""`` and one dataset per product group.

    Products are stored as float64 unless ``dtypes`` names another storage
    dtype for them.
    """
    _check_units(arrays)
    registry = _axes_registry(arrays, schema)
    for name, array in arrays.items():
        expected = _expected_dims(schema[name], registry)
        if tuple(str(dim) for dim in array.dims) != expected:
            raise ValueError(f"{name} must have dimensions {expected!r}; got {array.dims!r}")

    # Coordinates on logical axes are stored once; scalar coordinates stay
    # with their product.
    try:
        axes = xr.merge(
            [array.drop_vars(_scalar_coordinates(array)).coords.to_dataset() for array in arrays.values()],
            compat="equals",
            join="exact",
            combine_attrs="no_conflicts",
        )
    except ValueError as exc:
        raise ValueError(
            "Products carry inconsistent labels, or conflicting coordinate attributes, on a shared logical axis"
        ) from exc
    reserved = _RESERVED_NAMES.intersection(str(name) for name in (*axes.dims, *axes.coords))
    if reserved:
        raise ValueError(f"Axis name {sorted(reserved)[0]!r} is reserved by the covariance artifact schema")
    unlabelled = [dim for dim in axes.dims if dim not in axes.indexes]
    if unlabelled:
        raise ValueError(f"Axis dimension {unlabelled[0]!r} must have an index coordinate")
    _check_label_types(axes)
    _check_mirrors(axes, registry)

    encoded_axes = encode_multiindexes_for_storage(axes)
    encoded_axes.attrs = {**encoded_axes.attrs, AXES_ATTR: json.dumps(registry, sort_keys=True)}
    result = {"": encoded_axes}
    for name, array in arrays.items():
        result[f"/{name}"] = _product_dataset(name, array, dtype=(dtypes or {}).get(name, "float64"))
    return result


def _product_dataset(name: str, array: xr.DataArray, *, dtype: str = "float64") -> xr.Dataset:
    """Return one product group: a ``dtype`` variable plus any scalar coordinates."""
    if name == "restriction":
        (data,) = compute(array.data)
    else:
        (dense,) = materialize_together(array, purpose=f"{name} serialization")
        data = dense.data
    if isinstance(data, SparseArray):
        data = COO(data)
        if data.fill_value != 0:
            raise ValueError(f"A sparse {name} must use a zero fill value")
    values = data.data if isinstance(data, COO) else np.asarray(data)
    if not (np.issubdtype(values.dtype, np.floating) or np.issubdtype(values.dtype, np.integer)):
        raise ValueError(f"{name} must contain real numbers; got dtype {values.dtype}")

    attrs = {key: value for key, value in array.attrs.items() if key != "units"}
    try:
        encoded_attrs = json.dumps(_json_value(attrs), sort_keys=True)
    except TypeError as exc:
        raise ValueError(f"{name} attributes must be JSON-serializable: {exc}") from exc
    variable_attrs: dict[str, object] = {ATTRS_ATTR: encoded_attrs}
    if "units" in array.attrs:
        variable_attrs["units"] = str(array.attrs["units"])

    scalars = {str(key): array.coords[key].variable for key in _scalar_coordinates(array)}
    if isinstance(data, COO):
        flat = np.ravel_multi_index(data.coords, data.shape).astype(np.int64)
        return xr.Dataset(
            {name: xr.Variable(GATHERED_DIM, values.astype(dtype), attrs={**variable_attrs, STORAGE_ATTR: "gathered"})},
            coords={
                GATHERED_DIM: xr.Variable(GATHERED_DIM, flat, attrs={"compress": " ".join(str(d) for d in array.dims)}),
                **scalars,
            },
        )
    return xr.Dataset(
        {name: xr.Variable(array.dims, values.astype(dtype), attrs={**variable_attrs, STORAGE_ATTR: "dense"})},
        coords=scalars,
    )


def _scalar_coordinates(array: xr.DataArray) -> list[Hashable]:
    """Return the names of zero-dimensional coordinates."""
    return [name for name, coordinate in array.coords.items() if coordinate.ndim == 0]


def _axes_registry(arrays: Mapping[str, xr.DataArray], schema: Mapping[str, tuple[str, ...]]) -> dict[str, Any]:
    """Read logical axis dimensions and column-axis name maps from the products."""
    dims_by_axis: dict[str, Any] = {}
    for name, array in arrays.items():
        logical = schema[name]
        if "native" in logical:
            position = logical.index("native")
            native = [str(dim) for dim in array.dims[position : array.ndim - (len(logical) - 1 - position)]]
            _set_axis(dims_by_axis, "native", native)
            positions = [*range(position), *range(position + len(native), array.ndim)]
            others = [axis for axis in logical if axis != "native"]
        else:
            positions = list(range(array.ndim))
            others = list(logical)
        if len(positions) != len(others):
            raise ValueError(f"{name} does not have the axes {logical!r}")
        for axis, position in zip(others, positions, strict=True):
            _set_axis(dims_by_axis, axis, str(array.dims[position]))

    registry: dict[str, Any] = {
        "native": {"dims": dims_by_axis["native"]},
        "state": {"dim": dims_by_axis["state"]},
        "observation": {"dim": dims_by_axis["observation"]},
    }
    for column, row in (("state_column", "state"), ("observation_column", "observation")):
        if column not in dims_by_axis:
            continue
        source = next(array for name, array in arrays.items() if column in schema[name])
        registry[column] = {
            "dim": dims_by_axis[column],
            "mirrors": row,
            "names": _mirror_names(source, row_dim=dims_by_axis[row], column_dim=dims_by_axis[column]),
        }
    return registry


def _set_axis(dims_by_axis: dict[str, Any], axis: str, dims: Any) -> None:
    """Record an axis's dimensions, requiring every product to agree."""
    if dims_by_axis.setdefault(axis, dims) != dims:
        raise ValueError(f"Products disagree on the {axis} axis: {dims_by_axis[axis]!r} and {dims!r}")


def _mirror_names(array: xr.DataArray, *, row_dim: str, column_dim: str) -> dict[str, str]:
    """Map row-axis coordinate names to column-axis names by the labelled-matrix convention.

    MultiIndex levels map by position. Auxiliary coordinate ``name`` maps to
    ``name_cov`` or ``name_cov_<n>``, the names
    :func:`~openghg_inversions._labelled_matrices.renamed_column_coordinates`
    produces.
    """
    names = {row_dim: column_dim}
    row_index = array.get_index(row_dim) if row_dim in array.indexes else None
    column_index = array.get_index(column_dim) if column_dim in array.indexes else None
    row_levels = list(row_index.names) if isinstance(row_index, pd.MultiIndex) else []
    column_levels = list(column_index.names) if isinstance(column_index, pd.MultiIndex) else []
    if len(row_levels) != len(column_levels):
        raise ValueError(f"Column axis {column_dim!r} does not mirror the index of {row_dim!r}")
    names.update(zip((str(level) for level in row_levels), (str(level) for level in column_levels), strict=True))

    def auxiliary(dim: str, levels: list[Any]) -> list[str]:
        """Return the names of 1-D non-index coordinates on ``dim``."""
        return [
            str(name)
            for name, coordinate in array.coords.items()
            if coordinate.dims == (dim,) and name != dim and name not in levels
        ]

    unmatched = set(auxiliary(column_dim, column_levels))
    for name in auxiliary(row_dim, row_levels):
        pattern = re.compile(re.escape(f"{name}_cov") + r"(_\d+)?")
        candidates = sorted(candidate for candidate in unmatched if pattern.fullmatch(candidate))
        if len(candidates) != 1:
            raise ValueError(f"Column axis {column_dim!r} has no unique mirror of coordinate {name!r}")
        names[name] = candidates[0]
        unmatched.discard(candidates[0])
    if unmatched:
        raise ValueError(f"Column axis {column_dim!r} has unmirrored coordinate {sorted(unmatched)[0]!r}")
    return names


def _expected_dims(logical: tuple[str, ...], registry: Mapping[str, Any]) -> tuple[str, ...]:
    """Expand logical axes to dimension names."""
    dims: list[str] = []
    for axis in logical:
        if axis == "native":
            dims.extend(registry["native"]["dims"])
        elif axis not in registry:
            raise ValueError(f"Logical axis {axis!r} is not declared")
        else:
            dims.append(registry[axis]["dim"])
    return tuple(dims)


def _check_mirrors(axes: xr.Dataset, registry: Mapping[str, Any]) -> None:
    """Require each column axis to copy its row axis's labels and order, and the attributes they share."""
    for column in ("state_column", "observation_column"):
        if column not in registry:
            continue
        entry = registry[column]
        row_dim = registry[entry["mirrors"]]["dim"]
        column_dim = entry["dim"]
        names = entry["names"]
        if names.get(row_dim) != column_dim:
            raise ValueError(f"Column axis {column_dim!r} must map {row_dim!r} to itself")
        row_names = {
            str(name) for name, coordinate in axes.coords.items() if coordinate.dims == (row_dim,)
        }
        column_names = {
            str(name) for name, coordinate in axes.coords.items() if coordinate.dims == (column_dim,)
        }
        if set(names) != row_names or set(names.values()) != column_names:
            raise ValueError(f"Column axis {column_dim!r} does not mirror every coordinate of {row_dim!r}")
        for row_name, column_name in names.items():
            row, mirror = axes.coords[row_name], axes.coords[column_name]
            same_values = np.array_equal(row.values, mirror.values)
            if not same_values or not _shared_attrs_equal(row.attrs, mirror.attrs):
                raise ValueError(f"Column coordinate {column_name!r} is not an exact copy of {row_name!r}")


def _shared_attrs_equal(first: Mapping[Any, Any], second: Mapping[Any, Any]) -> bool:
    """Compare the attributes two mappings share, treating array-valued attributes by value.

    Attributes only one side carries are ignored, so metadata added to a
    stored coordinate does not break its mirror. ``!=`` on dicts holding
    NumPy arrays raises instead of comparing. NetCDF returns list and tuple
    attributes as arrays, so sequences and arrays compare equal when their
    elements and shapes are.
    """
    for key in set(first) & set(second):
        value, other = first[key], second[key]
        if isinstance(value, np.ndarray | list | tuple) or isinstance(other, np.ndarray | list | tuple):
            if not np.array_equal(np.asarray(value), np.asarray(other)):
                return False
        elif value != other:
            return False
    return True


def _check_label_types(axes: xr.Dataset) -> None:
    """Reject labels that NetCDF cannot store with their type."""
    for name, variable in axes.variables.items():
        if variable.dtype.kind == "O" and not isinstance(axes.indexes.get(name), pd.MultiIndex):
            if not all(isinstance(value, str) for value in np.ravel(variable.values)):
                raise ValueError(f"Coordinate {name!r} must contain typed labels; object labels must be strings")


# --- Layout schemas -----------------------------------------------------------------------


def _root_schema(schema: str) -> DatasetSchema:
    """Declare the header attributes an artifact root must carry.

    Unknown attributes, such as a NetCDF ``history``, are allowed.
    """
    required: dict[str, AttrSchema] = {
        "schema": AttrSchema(value=schema),
        "schema_version": AttrSchema(value=SCHEMA_VERSION),
        "source_id": AttrSchema(type=str),
        "inputs_id": AttrSchema(type=str),
        "provenance": AttrSchema(type=str),
        "strategy": AttrSchema(type=str),
    }
    if schema == PRODUCTS_SCHEMA:
        required["observation_covariance_view"] = AttrSchema(value="{dense|diagonal}")
    else:
        required["native_family"] = AttrSchema(value=NATIVE_FAMILY)
        required["reduction"] = AttrSchema(value=REDUCTION_KIND)
        required["native_identity"] = AttrSchema(type=str)
    return DatasetSchema(attrs=AttrsSchema(required, require_all_keys=True, allow_extra_keys=True))


def _axes_schema(dims: Iterable[str]) -> DatasetSchema:
    """Declare the axes node: the logical-axis declaration and one index coordinate per axis dimension.

    Applied after MultiIndexes are restored, so a MultiIndex axis is checked
    as its restored index coordinate.
    """
    return DatasetSchema(
        attrs=AttrsSchema({AXES_ATTR: AttrSchema(type=str)}, require_all_keys=True, allow_extra_keys=True),
        coords=CoordsSchema({dim: DataArraySchema(dims=(dim,)) for dim in dims}, allow_extra_keys=True),
    )


def _product_schema(name: str, dims: tuple[str, ...], storage: object) -> DatasetSchema:
    """Declare one product group: its variable's dtype, dimensions and storage attributes.

    Dense products lie on their logical dimensions. A gathered restriction
    lies on ``restriction_entry`` with an integer coordinate of flat indices
    whose ``compress`` attribute names the dimensions it compresses.
    """
    attrs = AttrsSchema(
        {ATTRS_ATTR: AttrSchema(type=str), STORAGE_ATTR: AttrSchema(value="{dense|gathered}")},
        require_all_keys=True,
        allow_extra_keys=True,
    )
    dtypes = list(_STORAGE_DTYPES.get(name, _DEFAULT_STORAGE_DTYPES))
    if storage == "gathered":
        compress = AttrSchema(value="{" + re.escape(" ".join(dims)) + "}")
        return DatasetSchema(
            data_vars={name: DataArraySchema(dtype=dtypes, dims=(GATHERED_DIM,), attrs=attrs)},
            coords=CoordsSchema(
                {
                    GATHERED_DIM: DataArraySchema(
                        dtype="integer",
                        dims=(GATHERED_DIM,),
                        attrs=AttrsSchema({"compress": compress}, allow_extra_keys=True),
                    )
                },
                allow_extra_keys=True,
            ),
        )
    return DatasetSchema(data_vars={name: DataArraySchema(dtype=dtypes, dims=dims, attrs=attrs)})


def _validate(schema: DatasetSchema, data: xr.Dataset, *, label: str) -> None:
    """Check metadata against a schema, collecting every error; values are never computed."""
    context = ValidationContext(mode="lazy")
    try:
        schema.validate(data, context=context)
    except (SchemaError, ValueError) as error:
        raise ValueError(f"{label} does not follow the covariance artifact layout: {error}") from error
    if context.has_errors:
        raise ValueError(
            f"{label} does not follow the covariance artifact layout. {context.result.get_error_summary()}"
        )


@dataclass(frozen=True, slots=True)
class _Layout:
    """The validated parts of an artifact tree that decoding needs."""

    covariance: SerializableCovariance
    axes: xr.Dataset
    product_dims: Mapping[str, tuple[str, ...]]
    groups: Mapping[str, xr.Dataset]


def _read_layout(tree: xr.DataTree, schema: str) -> _Layout:
    """Check a tree against the layout and the relationships between its nodes.

    Reads metadata, axis labels and the embedded covariance configuration; no
    product values are computed. Unknown attributes, groups and variables are
    ignored.
    """
    if tree.attrs.get("schema") != schema:
        raise ValueError(f"Expected schema {schema!r}; got {tree.attrs.get('schema')!r}")
    if tree.attrs.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported {schema} schema_version {tree.attrs.get('schema_version')!r}; this version reads "
            f"only version {SCHEMA_VERSION}. Recompute the products or reduction and save it again."
        )
    _validate(_root_schema(schema), tree.to_dataset(inherit=False), label="The artifact root")
    axes_name = _AXES_NODE[schema]
    for child in ("covariance", axes_name):
        if child not in tree.children:
            raise ValueError(f"Missing root group {child!r}")
    logical = (
        _products_schema(str(tree.attrs["observation_covariance_view"]))
        if schema == PRODUCTS_SCHEMA
        else _COHERENT_AXES
    )
    covariance = _decode_covariance(tree.children["covariance"])

    node = tree.children[axes_name]
    raw_axes = node.to_dataset(inherit=False)
    if AXES_ATTR not in raw_axes.attrs:
        raise ValueError(f"The {axes_name!r} group is missing its {AXES_ATTR!r} declaration")
    registry = _decode_json_object(raw_axes.attrs[AXES_ATTR], AXES_ATTR)
    axes = restore_declared_multiindexes(raw_axes, strict=MULTIINDEX_DIMS_ATTR in raw_axes.attrs)
    axes = axes.drop_vars(list(axes.data_vars))
    axes.attrs = {AXES_ATTR: raw_axes.attrs[AXES_ATTR]}
    declared = _check_registry(registry)
    _validate(_axes_schema(declared), axes, label=f"The {axes_name!r} group")
    for dim in declared:
        if dim not in axes.indexes:
            raise ValueError(f"Axis dimension {dim!r} has no index coordinate")
    axes.attrs = {}
    _check_mirrors(axes, registry)

    product_dims: dict[str, tuple[str, ...]] = {}
    groups: dict[str, xr.Dataset] = {}
    for name, axis_names in logical.items():
        if name not in node.children:
            if name in _OPTIONAL_PRODUCTS:
                continue
            raise ValueError(f"Missing product group {name!r}")
        dims = _expected_dims(axis_names, registry)
        group = node.children[name].to_dataset(inherit=False)
        storage = group[name].attrs.get(STORAGE_ATTR) if name in group.data_vars else None
        if storage == "gathered" and name != "restriction":
            raise ValueError(f"Only the restriction may use gathered storage; {name!r} does")
        _validate(_product_schema(name, dims, storage), group, label=f"Product group {name!r}")
        product_dims[name] = dims
        groups[name] = group
    _check_covariance_binding(covariance, axes, product_dims["restriction"][1:])
    _check_units({name: group[name] for name, group in groups.items()})
    return _Layout(covariance=covariance, axes=axes, product_dims=product_dims, groups=groups)


def _check_registry(registry: Mapping[str, Any]) -> list[str]:
    """Validate the logical-axis declaration and return its dimension names."""
    required = {"native", "state", "observation"}
    missing = required - set(registry)
    if missing:
        raise ValueError(f"{AXES_ATTR} does not declare logical axis {sorted(missing)[0]!r}")
    unknown = set(registry) - required - {"state_column", "observation_column"}
    if unknown:
        raise ValueError(f"{AXES_ATTR} declares unknown logical axis {sorted(unknown)[0]!r}")
    try:
        native = registry["native"]["dims"]
        dims = [*native, *(registry[axis]["dim"] for axis in registry if axis != "native")]
        for column in ("state_column", "observation_column"):
            if column in registry and registry[column]["mirrors"] != column.removesuffix("_column"):
                raise ValueError(f"{column} must mirror {column.removesuffix('_column')}")
            if column in registry and not isinstance(registry[column]["names"], dict):
                raise ValueError(f"{column} names must be an object")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed {AXES_ATTR} declaration") from exc
    if not all(isinstance(dim, str) and dim for dim in dims) or len(set(dims)) != len(dims):
        raise ValueError(f"{AXES_ATTR} must declare distinct non-empty dimension names")
    return dims


def _decode_covariance(node: xr.DataTree) -> SerializableCovariance:
    """Restore the embedded covariance action through its own schema."""
    dataset = node.to_dataset(inherit=False)
    covariance_type = _COVARIANCE_TYPES.get(str(dataset.attrs.get("schema")))
    if covariance_type is None:
        raise ValueError(f"Unsupported covariance configuration schema {dataset.attrs.get('schema')!r}")
    return covariance_type.from_dataset(dataset.load())


# --- Decoding -----------------------------------------------------------------------------


def _decode_products(layout: _Layout) -> dict[str, xr.DataArray]:
    """Return the labelled products, reading small ones at once and keeping large ones lazy."""
    return {
        name: _decode_product(layout.groups[name], name, dims, layout.axes)
        for name, dims in layout.product_dims.items()
    }


def _decode_product(dataset: xr.Dataset, name: str, dims: tuple[str, ...], axes: xr.Dataset) -> xr.DataArray:
    """Return one validated product group as a labelled DataArray."""
    variable = dataset[name].variable
    attrs = dict(_decode_json_object(variable.attrs[ATTRS_ATTR], f"{name} attributes"))
    if "units" in variable.attrs:
        attrs["units"] = str(variable.attrs["units"])

    coordinate_names = {str(key) for key in dataset.coords}
    scalars = {key for key in coordinate_names if dataset.coords[key].ndim == 0}
    shape = tuple(axes.sizes[dim] for dim in dims)
    if variable.attrs[STORAGE_ATTR] == "gathered":
        extra = coordinate_names - scalars - {GATHERED_DIM}
        if extra:
            raise ValueError(f"Gathered {name} must not carry coordinate {sorted(extra)[0]!r}")
        flat = np.asarray(dataset.coords[GATHERED_DIM].values)
        size = int(np.prod(shape))
        if flat.size and (flat[0] < 0 or flat[-1] >= size):
            raise ValueError(f"Gathered {name} indices must be integers within the restriction shape")
        if flat.size > 1 and not np.all(np.diff(flat) > 0):
            raise ValueError(f"Gathered {name} indices must be unique and increasing")
        data: Any = COO(np.vstack(np.unravel_index(flat, shape)), np.asarray(variable.values), shape=shape)
    else:
        if coordinate_names - scalars:
            raise ValueError(f"Product group {name!r} must not carry axis coordinates")
        lazy = name in _LAZY_PRODUCTS and len(dims) > 1
        data = variable.data if lazy else np.asarray(variable.values)

    on_dims = axes.drop_vars([key for key, coordinate in axes.coords.items() if not set(coordinate.dims) <= set(dims)])
    array = xr.DataArray(data, dims=dims, coords=on_dims.coords, name=name, attrs=attrs)
    return array.assign_coords({key: dataset.coords[key].load() for key in scalars})


def _check_covariance_binding(
    covariance: SerializableCovariance, axes: xr.Dataset, native_dims: tuple[str, ...]
) -> None:
    """Require the embedded covariance to act on exactly the stored native axes."""
    if tuple(covariance.native_dims) != native_dims:
        raise ValueError(
            f"Embedded covariance acts on {tuple(covariance.native_dims)!r}, not the stored native axes {native_dims!r}"
        )
    configured = covariance.to_dataset()
    for dim in native_dims:
        if dim not in configured.indexes or not configured.indexes[dim].equals(axes.indexes[dim]):
            raise ValueError(f"Embedded covariance labels on {dim!r} differ from the stored native axis")


def _check_units(arrays: Mapping[str, xr.DataArray]) -> None:
    """Require dimensionless scaling products and units consistent with ``H``."""
    for name in _DIMENSIONLESS & set(arrays):
        if arrays[name].attrs.get("units") != "1":
            raise ValueError(f"{name} must have units '1'")
    linear = {arrays[name].attrs.get("units") for name in _LINEAR_IN_H & set(arrays)}
    if len(linear) != 1:
        raise ValueError("Products linear in H must share one units attribute (or all omit it)")
    (units,) = linear
    expected = f"({units})^2" if units is not None else None
    for name in _QUADRATIC_IN_H & set(arrays):
        if arrays[name].attrs.get("units") != expected:
            raise ValueError(f"{name} must have units {expected!r}")


def _check_numerics(arrays: Mapping[str, xr.DataArray], *, square: str, diagonal: str | None) -> None:
    """Check values read at once: finite, a symmetric positive-definite ``C_alpha`` and a nonnegative diagonal."""
    for name, array in arrays.items():
        if is_dask_collection(array.data):
            continue
        stored = array.data.data if isinstance(array.data, COO) else np.asarray(array.data)
        if not np.all(np.isfinite(stored)):
            raise ValueError(f"{name} must contain only finite values")
    matrix = np.asarray(arrays[square].values)
    scale = max(1.0, float(np.max(np.abs(matrix))) if matrix.size else 1.0)
    if matrix.size and float(np.max(np.abs(matrix - matrix.T))) > 1e-10 * scale:
        raise ValueError(f"{square} must be symmetric")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"{square} must be positive definite") from exc
    if diagonal is not None and np.any(np.asarray(arrays[diagonal].values) < 0.0):
        raise ValueError(f"{diagonal} must be nonnegative")


def _check_source_id(tree: xr.DataTree, recomputed: str) -> None:
    """Require the stored ``source_id`` to match the decoded covariance, ``Pi`` and ``inputs_id``."""
    if tree.attrs["source_id"] != recomputed:
        raise ValueError(
            "Stored source_id does not match the artifact's covariance, restriction and inputs_id"
        )


# --- Identity -----------------------------------------------------------------------------


def _source_id(
    covariance: SerializableCovariance,
    restriction: xr.DataArray,
    inputs_id: str,
    *,
    observation_dim: str,
) -> str:
    """Digest the covariance configuration, logical ``Pi``, ``inputs_id`` and the state and observation dims."""
    header = {
        "covariance": _digest_datasets([("covariance", covariance.to_dataset())]),
        "restriction": _restriction_digest(restriction),
        "inputs_id": inputs_id,
        "state_dim": str(restriction.dims[0]),
        "observation_dim": observation_dim,
    }
    return "sha256:" + sha256(json.dumps(header, sort_keys=True).encode()).hexdigest()


def _restriction_digest(restriction: xr.DataArray) -> str:
    """Digest ``Pi`` as a logical array, whether it is stored dense or sparse.

    Covers its dimensions, shape, label values, own attributes and its
    nonzero entries as row-major flat indices with float64 values. Explicit
    zeros in a sparse ``Pi`` are dropped, so dense and sparse ``Pi`` with
    equal values hash alike. Coordinate attributes such as units are shared
    with the other products and are not included.
    """
    (data,) = compute(restriction.data)
    if isinstance(data, SparseArray):
        coo = COO(data)
        if coo.fill_value != 0:
            raise ValueError("A sparse restriction must use a zero fill value")
        flat = np.empty(0, np.int64)
        if coo.nnz:
            flat = np.ravel_multi_index(coo.coords, coo.shape).astype(np.int64)
        values = np.asarray(coo.data, dtype=np.float64)
    else:
        dense = np.asarray(data, dtype=np.float64)
        flat = np.flatnonzero(dense).astype(np.int64)
        values = dense.ravel()[flat]
    keep = values != 0.0
    flat, values = flat[keep], values[keep]
    order = np.argsort(flat, kind="stable")
    flat, values = flat[order], values[order]

    encoded_labels = encode_multiindexes_for_storage(xr.Dataset(coords=restriction.coords))
    labels = xr.Dataset(
        {
            str(name): xr.Variable(variable.dims, variable.values)
            for name, variable in encoded_labels.variables.items()
        },
        attrs=encoded_labels.attrs,
    )
    digest = sha256()
    digest.update(_digest_datasets([("labels", labels)]).encode())
    header = {
        "dims": [str(dim) for dim in restriction.dims],
        "shape": list(restriction.shape),
        "attrs": _json_value(dict(restriction.attrs)),
    }
    digest.update(json.dumps(header, sort_keys=True).encode())
    digest.update(flat.astype("<i8").tobytes())
    digest.update(values.astype("<f8").tobytes())
    return digest.hexdigest()


def _content_id(
    artifact: Artifact,
    *,
    include_prolongation: bool = True,
    prolongation_dtype: ProlongationDtype = "float64",
) -> str:
    """Digest everything an artifact would store; for tests and diagnostics, never stored.

    Computing it reads every product, including lazily loaded ones.
    """
    if isinstance(artifact, NativeCovarianceProductsArtifact):
        tree = _encode_products(
            artifact, include_prolongation=include_prolongation, prolongation_dtype=prolongation_dtype
        )
    else:
        tree = _encode_coherent(artifact)
    nodes = sorted(tree.subtree, key=lambda node: node.path)
    datasets = [(node.path, node.to_dataset(inherit=False)) for node in nodes]
    return "sha256:" + _digest_datasets(datasets)


# --- Digests and small helpers ------------------------------------------------------------


def _digest_datasets(datasets: Iterable[tuple[str, xr.Dataset]]) -> str:
    """Return a canonical hexadecimal SHA-256 digest of named datasets.

    Each variable contributes its name, dimensions, shape, a type tag, its
    values normalized by kind and its attributes as canonical JSON. Floats
    keep their width, integers use little-endian 64-bit bytes (tagged
    ``uint`` when an unsigned value exceeds the signed range, so it cannot
    collide with its wrapped negative counterpart), dates use
    int64 nanoseconds and strings use length-prefixed UTF-8, so integer
    widths and string representations that differ only in spelling hash
    alike.
    """
    digest = sha256()

    def update(text: str) -> None:
        encoded = text.encode()
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)

    for path, dataset in datasets:
        update(path)
        update(json.dumps(_json_value(dict(dataset.attrs)), sort_keys=True))
        for name in sorted(dataset.variables, key=str):
            variable = dataset.variables[name]
            update(str(name))
            update(json.dumps([[str(dim) for dim in variable.dims], list(variable.shape)]))
            update(json.dumps(_json_value(dict(variable.attrs)), sort_keys=True))
            tag, payload = _normalized_values(np.asarray(variable.values), str(name))
            update(tag)
            digest.update(payload)
    return digest.hexdigest()


def _normalized_values(values: np.ndarray, name: str) -> tuple[str, bytes]:
    """Return a type tag and canonical bytes for an array's values."""
    kind = values.dtype.kind
    if kind == "f":
        # Keep the width: float32 and float64 storage of U_* are different content.
        width = 4 if values.dtype.itemsize <= 4 else 8
        return f"float{8 * width}", values.astype(f"<f{width}").tobytes()
    if kind == "u" and values.size and int(values.max()) > np.iinfo(np.int64).max:
        # Casting to int64 would wrap 2**63 onto -2**63 and collide with signed labels.
        return "uint", values.astype("<u8").tobytes()
    if kind in "iu":
        return "int", values.astype("<i8").tobytes()
    if kind == "b":
        return "bool", values.astype("u1").tobytes()
    if kind == "M":
        return "datetime", values.astype("datetime64[ns]").astype("<i8").tobytes()
    if kind == "m":
        return "timedelta", values.astype("timedelta64[ns]").astype("<i8").tobytes()
    # "T" is NumPy's variable-width StringDType, which newer Zarr and xarray
    # versions return for string labels.
    if kind in "USOT":
        chunks = []
        for item in np.ravel(values):
            if isinstance(item, bytes):
                item = item.decode()
            if not isinstance(item, str):
                raise ValueError(f"Variable {name!r} holds a {type(item).__name__} label; labels must be typed")
            encoded = item.encode()
            chunks.append(len(encoded).to_bytes(8, "little") + encoded)
        return "str", b"".join(chunks)
    raise ValueError(f"Variable {name!r} has unsupported dtype {values.dtype}")


def _check_binding_fields(covariance: object, inputs_id: object) -> None:
    """Validate the covariance type and ``inputs_id`` of an artifact."""
    if not isinstance(covariance, SeparableExponentialCovariance | IndependentSourceCovariance):
        raise TypeError(
            "covariance must be a SeparableExponentialCovariance or IndependentSourceCovariance, "
            "whose configuration can be embedded"
        )
    _nonempty_string(inputs_id, "inputs_id")


def _native_identity(value: object) -> str:
    """Return a :func:`~openghg_inversions.coherent_reduction.native_reduction_identity` digest."""
    if not isinstance(value, str) or not value.startswith("sha256:"):
        raise ValueError("native_identity must be a 'sha256:' native_reduction_identity digest")
    return value


def _nonempty_string(value: object, name: str) -> str:
    """Return ``value`` if it is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _frozen_json_object(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Return a read-only JSON-object copy of ``value``."""
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object with string keys")
    return MappingProxyType(_copy_json_mapping(value, name, sort_keys=True))


def _decode_json_object(raw: object, name: str) -> Mapping[str, Any]:
    """Decode a JSON object attribute."""
    try:
        value = json.loads(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a JSON object") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value
