"""Shared serialization helpers for modern OpenGHG inversion artifacts.

This module contains the storage mechanics shared by modern artifact
containers. It saves and eagerly loads xarray ``DataTree`` objects, prepares
trace groups for storage, and expands pandas ``MultiIndex`` coordinates into
representations supported by NetCDF and Zarr.

Object-specific modules remain responsible for schema names, schema versions,
required child nodes, and metadata validation. Prepared artifacts can use the
CF compression-by-gathering convention through explicit encoding and decoding
helpers. The older project-specific MultiIndex restoration remains deliberately
forgiving so existing or partially malformed inversion-output artifacts remain
loadable without reintroducing invalid indexes. Versioned schemas may request
strict restoration, which rejects missing, malformed, empty, or inapplicable
restoration metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Iterable
from typing import Any, Literal, cast

from cf_xarray.coding import decode_compress_to_multi_index, encode_multi_index_as_compress
import numpy as np
import pandas as pd
import xarray as xr
from xarray.coders import CFTimedeltaCoder

from openghg_inversions._serialization_codecs import (
    _TAGGED_JSON_VALUE_ENCODING,
    _decode_tagged_json_value,
    _encode_tagged_json_value,
)


MULTIINDEX_DIMS_ATTR = "openghg_inversions:multiindex_dims"
MULTIINDEX_SCHEMA_VERSION = 1
CF_LABEL_ENCODING_ATTR = "openghg_inversions:label_encoding"


def _validate_multiindex(
    index: pd.MultiIndex,
    *,
    dim: str,
    level_names: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Validate the semantic identity carried by a MultiIndex."""
    names = tuple(index.names)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"MultiIndex {dim!r} must have non-empty string level names.")
    if len(set(names)) != len(names):
        raise ValueError(f"MultiIndex {dim!r} has duplicate level names.")

    if level_names is not None:
        expected = _normalise_cf_multiindex_names(level_names)
        if names != expected:
            raise ValueError(
                f"MultiIndex {dim!r} has levels {list(names)!r}; expected {list(expected)!r} in that order."
            )

    if not index.is_unique:
        duplicate = index[index.duplicated()][0]
        raise ValueError(f"MultiIndex {dim!r} contains duplicate label {duplicate!r}.")
    return cast(tuple[str, ...], names)


def normalise_declared_multiindex(
    ds: xr.Dataset,
    dim: str,
    level_names: str | Iterable[str],
) -> xr.Dataset:
    """Normalize a MultiIndex or its declared expanded form.

    The owning dimension and ordered semantic level names are explicit.  An
    already-indexed dataset is validated in place; an expanded representation
    is reconstructed only when every level is one-dimensional on ``dim`` and
    the resulting labels are unique.
    """
    levels = _normalise_cf_multiindex_names(level_names)
    if dim not in ds.dims:
        raise ValueError(f"MultiIndex dimension {dim!r} is missing from the Dataset.")

    index = ds.indexes.get(dim)
    if isinstance(index, pd.MultiIndex):
        _validate_multiindex(index, dim=dim, level_names=levels)
        return ds

    missing = [level for level in levels if level not in ds.coords]
    if missing:
        raise ValueError(f"MultiIndex {dim!r} is missing level coordinate(s) {missing!r}.")
    for level in levels:
        coordinate = ds[level]
        if coordinate.dims != (dim,):
            raise ValueError(f"MultiIndex level coordinate {level!r} must be one-dimensional on {dim!r}.")
        if coordinate.sizes[dim] != ds.sizes[dim]:
            raise ValueError(f"MultiIndex level coordinate {level!r} has a length inconsistent with {dim!r}.")

    multiindex = pd.MultiIndex.from_arrays(
        [ds[level].values for level in levels],
        names=levels,
    )
    _validate_multiindex(multiindex, dim=dim, level_names=levels)

    # Install the index explicitly so xarray does not rely on deprecated
    # implicit pandas.MultiIndex promotion.
    result = ds.drop_vars(list(levels))
    result = result.assign_coords(xr.Coordinates.from_pandas_multiindex(multiindex, dim))
    for name in (dim, *levels):
        if name in ds.coords:
            result.coords[name].attrs = dict(ds.coords[name].attrs)
    return result


def _normalise_cf_multiindex_names(index_names: str | Iterable[str]) -> tuple[str, ...]:
    """Return validated, deterministic names for explicit CF codec calls."""
    names = (index_names,) if isinstance(index_names, str) else tuple(index_names)
    if not names:
        raise ValueError("At least one MultiIndex name must be provided.")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("MultiIndex names must be non-empty strings.")
    if len(set(names)) != len(names):
        raise ValueError("MultiIndex names must be unique.")
    return names


def encode_cf_multiindexes(ds: xr.Dataset, index_names: str | Iterable[str]) -> xr.Dataset:
    """Encode named MultiIndexes using CF compression by gathering.

    This codec is intended for versioned prepared-input artifacts. Unlike
    :func:`reset_serialisation_multiindexes`, it emits the interoperable CF
    ``compress`` attribute and requires callers to name every index they intend
    to encode. Mixed-type level labels use the shared tagged JSON codec so
    NetCDF and Zarr preserve distinctions such as integer ``1`` and string
    ``"1"``. Homogeneous level coordinates keep their ordinary representation.

    Args:
        ds: Dataset containing the MultiIndex dimensions.
        index_names: Explicit dimension name or names to encode.

    Returns:
        A new Dataset with the requested MultiIndexes encoded as integer
        gathering coordinates.

    Raises:
        ValueError: If no names are supplied, a requested dimension is not a
            named MultiIndex, level names are invalid or ambiguous, or existing
            ``compress`` metadata would be overwritten.
    """
    names = _normalise_cf_multiindex_names(index_names)
    all_level_names: set[str] = set()

    for name in names:
        if name not in ds.dims:
            raise ValueError(f"CF MultiIndex dimension {name!r} is missing from the Dataset.")

        index = ds.indexes.get(name)
        if not isinstance(index, pd.MultiIndex):
            raise ValueError(f"Dimension {name!r} is not backed by a pandas MultiIndex.")

        level_names = _validate_multiindex(index, dim=name)

        repeated_level_names = all_level_names.intersection(level_names)
        if repeated_level_names:
            repeated = ", ".join(repr(level_name) for level_name in sorted(repeated_level_names))
            raise ValueError(f"CF MultiIndexes cannot share level names; repeated names: {repeated}.")
        all_level_names.update(level_names)

        coordinate = ds[name]
        if "compress" in coordinate.attrs or "compress" in coordinate.encoding:
            raise ValueError(f"MultiIndex {name!r} already has CF 'compress' metadata.")

    try:
        encoded = encode_multi_index_as_compress(ds, idxnames=names)
        for level_name in all_level_names:
            coordinate = encoded[level_name]
            if pd.api.types.infer_dtype(coordinate.values).startswith("mixed"):
                labels = np.asarray([_encode_tagged_json_value(value) for value in coordinate.values])
                encoded = encoded.assign_coords(
                    {
                        level_name: coordinate.copy(data=labels).assign_attrs(
                            {**coordinate.attrs, CF_LABEL_ENCODING_ATTR: _TAGGED_JSON_VALUE_ENCODING}
                        )
                    }
                )
        return encoded
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not encode CF MultiIndexes {names!r}: {exc}") from exc


def decode_cf_multiindexes(ds: xr.Dataset, index_names: str | Iterable[str]) -> xr.Dataset:
    """Decode named CF gathering coordinates into pandas MultiIndexes.

    The requested coordinates and their ``compress`` metadata are validated
    before calling ``cf_xarray``. Names are always explicit: this deliberately
    avoids ``cf_xarray``'s auto-detection path, which can drop unrelated
    coordinates when no compressed indexes are present. Empty gathered dimensions
    retain their declared level domains, including unused labels and empty levels.

    Args:
        ds: Dataset containing CF compression-by-gathering coordinates.
        index_names: Explicit gathered-coordinate name or names to decode.

    Returns:
        A new Dataset with the requested coordinates decoded as MultiIndexes.

    Raises:
        ValueError: If no names are supplied or a requested coordinate has
            missing, malformed, ambiguous, or inapplicable CF ``compress``
            metadata.
    """
    names = _normalise_cf_multiindex_names(index_names)
    normalised = ds
    all_level_names: set[str] = set()

    for name in names:
        if name not in ds.coords or name not in ds.dims:
            raise ValueError(f"CF gathered coordinate {name!r} is missing from the Dataset.")

        coordinate = ds[name]
        if coordinate.dims != (name,):
            raise ValueError(
                f"CF gathered coordinate {name!r} must be one-dimensional on dimension {name!r}."
            )
        if not pd.api.types.is_integer_dtype(coordinate.dtype):
            raise ValueError(f"CF gathered coordinate {name!r} must contain integer indices.")

        compress = coordinate.attrs.get("compress")
        if not isinstance(compress, str) or not compress.strip():
            raise ValueError(
                f"CF gathered coordinate {name!r} requires a non-empty string 'compress' attribute."
            )

        level_names = tuple(compress.split())
        if len(set(level_names)) != len(level_names):
            raise ValueError(f"CF gathered coordinate {name!r} has duplicate names in 'compress'.")

        repeated_level_names = all_level_names.intersection(level_names)
        if repeated_level_names:
            repeated = ", ".join(repr(level_name) for level_name in sorted(repeated_level_names))
            raise ValueError(f"CF gathered coordinates cannot share level names; repeated names: {repeated}.")
        all_level_names.update(level_names)

        for level_name in level_names:
            if level_name not in ds.coords:
                raise ValueError(
                    f"CF gathered coordinate {name!r} references missing level coordinate {level_name!r}."
                )
            if ds[level_name].dims != (level_name,):
                raise ValueError(
                    f"CF level coordinate {level_name!r} must be one-dimensional on its own dimension."
                )
            if ds.sizes[level_name] == 0 and coordinate.size:
                raise ValueError(f"CF level coordinate {level_name!r} cannot be empty.")

        canonical_compress = " ".join(level_names)
        if compress != canonical_compress:
            if normalised is ds:
                normalised = ds.copy()
            normalised[name].attrs = dict(normalised[name].attrs)
            normalised[name].attrs["compress"] = canonical_compress

    for level_name in all_level_names:
        coordinate = normalised[level_name]
        label_encoding = coordinate.attrs.get(CF_LABEL_ENCODING_ATTR)
        if label_encoding is None:
            continue
        if label_encoding != _TAGGED_JSON_VALUE_ENCODING:
            raise ValueError(f"CF level coordinate {level_name!r} has unsupported label encoding.")
        labels = np.empty(coordinate.size, dtype=object)
        try:
            labels[:] = [_decode_tagged_json_value(value) for value in coordinate.values]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Could not decode labels for CF level coordinate {level_name!r}: {exc}"
            ) from exc
        attrs = {key: value for key, value in coordinate.attrs.items() if key != CF_LABEL_ENCODING_ATTR}
        restored = coordinate.copy(data=labels)
        restored.attrs = attrs
        normalised = normalised.assign_coords({level_name: restored})

    try:
        decoded = decode_compress_to_multi_index(normalised, idxnames=names)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Could not decode CF MultiIndexes {names!r}: {exc}") from exc

    for name in names:
        index = decoded.indexes.get(name)
        if not isinstance(index, pd.MultiIndex):
            raise ValueError(f"Decoded CF coordinate {name!r} is not a pandas MultiIndex.")
        compress = normalised[name].attrs["compress"]
        if normalised.sizes[name] == 0:
            # Empty gathers carry no rows from which cf_xarray can recover unused
            # level labels. Retain their declared domains across repeated saves.
            levels = compress.split()
            index = pd.MultiIndex(
                levels=[normalised[level].to_index() for level in levels],
                codes=[[] for _ in levels], names=levels,
            )
            coordinates = xr.Coordinates.from_pandas_multiindex(index, name)
            for key in coordinates:
                coordinates[key].attrs = dict(decoded[key].attrs)
                coordinates[key].encoding = dict(decoded[key].encoding)
            decoded = decoded.drop_vars([name, *levels]).assign_coords(coordinates)
        _validate_multiindex(index, dim=name, level_names=compress.split())

    missing_coords = {
        name: coordinate
        for name, coordinate in normalised.coords.items()
        if name not in decoded.coords and all(dim not in all_level_names for dim in coordinate.dims)
    }
    if missing_coords:
        decoded = decoded.assign_coords(missing_coords)
    return decoded


def _netcdf_compatible_strings(dataset: xr.Dataset) -> xr.Dataset:
    """Return ``dataset`` with NumPy ``StringDType`` strings written as object strings.

    A Zarr reload can carry NumPy variable-width strings, in a variable's data
    or in its ``encoding["dtype"]`` after the data became objects; the netCDF
    backends cannot encode either. Affected variables become object arrays
    without that encoding entry, which netCDF writes as ordinary strings.
    Other variables are returned unchanged.
    """

    def is_string_dtype(dtype: Any) -> bool:
        """Whether ``dtype`` is NumPy's variable-width ``StringDType``."""
        return isinstance(dtype, np.dtype) and dtype.kind == "T"

    strings = {}
    for name, variable in dataset.variables.items():
        if is_string_dtype(variable.dtype) or is_string_dtype(variable.encoding.get("dtype")):
            converted = variable.astype(object)
            converted.attrs = dict(variable.attrs)
            converted.encoding = {key: value for key, value in variable.encoding.items() if key != "dtype"}
            strings[name] = converted
    if not strings:
        return dataset
    coords = {name: variable for name, variable in strings.items() if name in dataset.coords}
    data = {name: variable for name, variable in strings.items() if name not in dataset.coords}
    return dataset.assign_coords(coords).assign(data)


def save_datatree(
    dt: xr.DataTree,
    output_file: str | Path,
    output_format: Literal["netcdf", "zarr"] | None = None,
) -> None:
    """Save a DataTree to NetCDF or Zarr.

    This writes the tree, replacing an existing destination artifact. NetCDF
    uses xarray's default engine so callers that already loaded NetCDF inputs
    do not switch HDF5 bindings at the serialization boundary. Zarr artifacts
    use format 2 with either Zarr 2 or Zarr 3 packages. Zarr writes
    lazily rechunk arrays to their encoded storage chunks, or regular chunks
    sized to the largest existing chunk on each axis. NetCDF writes cast NumPy
    ``StringDType`` variables, as a Zarr reload can produce, to object strings.
    Inputs are not mutated.

    Args:
        dt: DataTree to persist.
        output_file: Requested artifact path. When ``output_format`` is
            supplied, the matching ``.nc`` or ``.zarr`` suffix is added or
            replaces an existing suffix as needed.
        output_format: Storage format. When omitted, infer the format from an
            existing ``.nc`` or ``.zarr`` suffix, case-insensitively. Matching
            suffixes retain their requested spelling.

    Raises:
        ValueError: If the format cannot be inferred or is unsupported.
    """
    output_path = Path(output_file)

    if output_format is None:
        try:
            output_format = {".nc": "netcdf", ".zarr": "zarr"}[output_path.suffix.lower()]  # type: ignore[assignment]
        except KeyError:
            raise ValueError(
                f"Output file {output_path} does not end in '.nc' or '.zarr'; please specify `output_format`."
            ) from None

    if output_format == "netcdf":
        if output_path.suffix.lower() != ".nc":
            output_path = output_path.with_suffix(".nc")
        dt.map_over_datasets(_netcdf_compatible_strings).to_netcdf(output_path)
    elif output_format == "zarr":
        if output_path.suffix.lower() != ".zarr":
            output_path = output_path.with_suffix(".zarr")

        def storage_chunks(dataset: xr.Dataset) -> xr.Dataset:
            variables = {}
            for name, variable in dataset.variables.items():
                if variable.chunks is None:
                    continue
                chunks = variable.encoding.get("chunks") or tuple(max(axis) for axis in variable.chunks)
                stored = variable.copy(deep=False, data=variable.data.rechunk(chunks))
                if 0 in variable.shape and not isinstance(chunks, (int, np.integer)) and 0 in chunks:
                    # Empty Dask axes have chunk 0; Zarr storage chunks must be positive.
                    storage_shape = tuple(
                        1 if n == 0 and length == 0 else n
                        for n, length in zip(chunks, variable.shape, strict=True)
                    )
                    stored.encoding = {**variable.encoding, "chunks": storage_shape}
                variables[name] = stored
            return dataset.assign(variables)

        dt = dt.map_over_datasets(storage_chunks)
        dt.to_zarr(output_path, mode="w", zarr_format=2)
    else:
        raise ValueError(f"Unsupported output_format: {output_format!r}")


# Decode timedeltas only from xarray's own ``dtype`` marker, not from time units.
_DECODE_SAVED_TIMEDELTAS = CFTimedeltaCoder(decode_via_units=False, decode_via_dtype=True)


def open_datatree_loaded(file_path: str | Path) -> xr.DataTree:
    """Open and eagerly load a DataTree artifact.

    NetCDF uses xarray's default engine, matching :func:`save_datatree` and the
    rest of the default data-loading path. Loading happens while the file
    context is open, so the returned tree owns its data and does not retain
    references to closed file handles.

    Only variables that xarray wrote as timedeltas (a ``dtype`` attribute of
    ``timedelta64[...]``) are decoded to ``timedelta64``. A numeric variable
    that merely carries a time unit, such as ``units="hours"`` on a fixed-OU
    time scale, keeps its saved numeric values. This is xarray's announced
    future default; without it, a float ``4.0`` in hours would be decoded to a
    timedelta whose integer nanosecond count is easily misread as hours.

    Args:
        file_path: NetCDF or Zarr DataTree artifact to load.

    Returns:
        Fully loaded DataTree.

    Raises:
        OSError: If no backend can open the artifact.
        RuntimeError: If opening fails due to a backend runtime error.
        ValueError: If no backend can interpret the artifact.
    """
    engine = "zarr" if Path(file_path).suffix.lower() == ".zarr" else None
    with xr.open_datatree(file_path, engine=engine, decode_timedelta=_DECODE_SAVED_TIMEDELTAS) as dt:
        return dt.load()


def open_datatree_lazy(file_path: str | Path) -> xr.DataTree:
    """Open a DataTree artifact with Dask-backed variables, loading nothing.

    Uses the same engine and timedelta decoding as
    :func:`open_datatree_loaded`. Attributes, dimensions and dtypes are
    available at once; values are read when they are computed. The file
    stays open while the returned tree, or any array taken from it, is in
    use, so do not overwrite it in the meantime.

    Args:
        file_path: NetCDF or Zarr DataTree artifact to open.

    Returns:
        Lazily backed DataTree.

    Raises:
        OSError: If no backend can open the artifact.
        RuntimeError: If opening fails due to a backend runtime error.
        ValueError: If no backend can interpret the artifact.
    """
    engine = "zarr" if Path(file_path).suffix.lower() == ".zarr" else None
    return xr.open_datatree(file_path, engine=engine, chunks={}, decode_timedelta=_DECODE_SAVED_TIMEDELTAS)


def trace_to_datatree(trace: xr.DataTree) -> xr.DataTree:
    """Prepare a native trace DataTree for serialization.

    Args:
        trace: Trace whose root dataset and direct child groups should be
            retained. MultiIndexes in child datasets are expanded into the
            project storage representation.

    Returns:
        A serialization copy with the same direct-root group layout.
    """
    return xr.DataTree.from_dict(
        {
            "/": trace.to_dataset(),
            **{
                group: reset_serialisation_multiindexes(child.to_dataset())
                for group, child in trace.children.items()
            },
        }
    )


def trace_from_datatree(dt: xr.DataTree) -> xr.DataTree:
    """Restore a native trace DataTree from its serialization form.

    Args:
        dt: DataTree containing trace groups directly below the root.

    Returns:
        A trace DataTree with root and group attributes retained and valid
        serialized MultiIndexes restored.
    """
    return xr.DataTree.from_dict(
        {
            "/": dt.to_dataset(),
            **{
                group: restore_serialisation_multiindexes(child.to_dataset())
                for group, child in dt.children.items()
            },
        }
    )


def save_trace(
    trace: xr.DataTree,
    output_file: str | Path,
    output_format: Literal["netcdf", "zarr"] | None = None,
) -> None:
    """Save a native trace through the declared MultiIndex boundary.

    Args:
        trace: Trace whose groups and root dataset should be saved.
        output_file: Destination NetCDF file or Zarr store.
        output_format: Explicit backend, or ``None`` to infer it from the path.

    Raises:
        ValueError: If the trace uses the reserved root ``schema`` attribute.
    """
    if "schema" in trace.attrs:
        raise ValueError("The trace root 'schema' attribute is reserved for artifact identification.")
    save_datatree(trace_to_datatree(trace), output_file, output_format)


def load_trace(file_path: str | Path) -> xr.DataTree:
    """Load a native trace and restore every valid declared MultiIndex.

    Malformed declarations are removed and left expanded rather than guessed,
    matching :func:`restore_declared_multiindexes`' forgiving default.

    Args:
        file_path: NetCDF file or Zarr store written by :func:`save_trace`.

    Returns:
        Fully loaded trace with valid semantic indexes reconstructed.

    Raises:
        ValueError: If the artifact has an incompatible schema or complete-artifact structure.
    """
    dt = open_datatree_loaded(file_path)
    schema = dt.attrs.get("schema")
    complete_artifact_groups = {"trace", "inv_inputs", "basis_functions"}
    if schema == "openghg_inversions.inversion_output" or complete_artifact_groups.issubset(dt.children):
        raise ValueError(
            "Expected a standalone trace artifact, but received a complete "
            "InversionOutput artifact; use InversionOutput.load() instead."
        )
    if schema is not None:
        raise ValueError(f"Expected a standalone trace artifact, got incompatible schema {schema!r}.")
    return trace_from_datatree(dt)


def save_inferencedata(
    trace: xr.DataTree,
    output_file: str | Path,
    output_format: Literal["netcdf", "zarr"] | None = None,
) -> None:
    """Forward the former trace-writer name to :func:`save_trace`.

    Args:
        trace: Native trace DataTree to save.
        output_file: Destination NetCDF file or Zarr store.
        output_format: Explicit backend, or ``None`` to infer it from the path.
    """
    save_trace(trace, output_file, output_format)


def load_inferencedata(file_path: str | Path) -> xr.DataTree:
    """Forward the former trace-loader name to :func:`load_trace`.

    Args:
        file_path: NetCDF file or Zarr store written by :func:`save_trace`.

    Returns:
        Fully loaded native trace DataTree.
    """
    return load_trace(file_path)


def encode_multiindexes_for_storage(ds: xr.Dataset) -> xr.Dataset:
    """Expand all semantic MultiIndexes and attach versioned schema metadata.

    Args:
        ds: Dataset containing zero or more pandas MultiIndex dimensions.

    Returns:
        A serialization copy with ordinary level coordinates and declarations
        of their owner, order, uniqueness, and reconstruction policy.

    Raises:
        ValueError: If an index has missing, repeated, or duplicate semantic
            labels.
    """
    result = ds
    records: list[dict[str, object]] = []
    for dim, index in ds.indexes.items():
        if dim not in result.dims or not isinstance(index, pd.MultiIndex):
            continue
        dim_name = str(dim)
        level_names = _validate_multiindex(index, dim=dim_name)
        result = result.reset_index(dim)
        if ds.coords[dim].attrs:
            result = result.assign_coords({
                dim: xr.DataArray(np.arange(ds.sizes[dim]), dims=dim, attrs=dict(ds.coords[dim].attrs)),
            })
        records.append(
            {
                "dim": dim_name,
                "levels": list(level_names),
                "reconstruct": True,
                "unique": True,
                "order": "preserve",
            }
        )

    if records:
        result = result.copy()
        result.attrs = dict(result.attrs)
        result.attrs[MULTIINDEX_DIMS_ATTR] = json.dumps(
            {"version": MULTIINDEX_SCHEMA_VERSION, "dims": records}
        )
    return result


def reset_serialisation_multiindexes(ds: xr.Dataset) -> xr.Dataset:
    """Expand xarray MultiIndexes before DataTree serialization.

    Args:
        ds: Dataset that may contain pandas MultiIndex dimensions.

    Returns:
        Dataset with MultiIndexes reset and restoration metadata stored in an
        attribute. The input dataset is not modified.

    Raises:
        ValueError: If a MultiIndex level is unnamed and cannot be restored
            unambiguously.
    """
    return encode_multiindexes_for_storage(ds)


def restore_serialisation_multiindexes(ds: xr.Dataset, *, strict: bool = False) -> xr.Dataset:
    """Restore valid MultiIndexes expanded during DataTree serialization.

    In the default non-strict mode, malformed restoration metadata is discarded
    instead of raising. This is a compatibility guarantee for existing
    ``InversionOutput`` artifacts: valid index records are restored, while
    invalid records leave their level coordinates expanded. Strict mode raises
    for missing, empty, malformed, or inapplicable records.

    Args:
        ds: Dataset that may carry ``MULTIINDEX_DIMS_ATTR`` metadata.
        strict: Raise for malformed restoration metadata instead of leaving
            index levels expanded. Strict restoration also requires at least
            one recorded MultiIndex dimension. The default preserves forgiving
            historical inversion-output loading.

    Returns:
        Dataset with valid recorded MultiIndexes restored and the private
        serialization attribute removed. The input dataset is not modified.

    Raises:
        ValueError: If ``strict`` is true and restoration metadata is malformed
            or cannot be applied to the dataset.
    """
    raw_multiindex_dims = ds.attrs.get(MULTIINDEX_DIMS_ATTR)
    if raw_multiindex_dims is None:
        if strict:
            raise ValueError("MultiIndex metadata is missing.")
        return ds

    result = ds.copy()
    result.attrs = dict(result.attrs)
    del result.attrs[MULTIINDEX_DIMS_ATTR]

    if isinstance(raw_multiindex_dims, bytes):
        try:
            raw_multiindex_dims = raw_multiindex_dims.decode()
        except UnicodeDecodeError:
            if strict:
                raise ValueError("MultiIndex metadata is not valid UTF-8.") from None
            return result
    if not isinstance(raw_multiindex_dims, str):
        if strict:
            raise ValueError("MultiIndex metadata must be a JSON string.")
        return result

    try:
        payload = json.loads(raw_multiindex_dims)
    except json.JSONDecodeError:
        if strict:
            raise ValueError("MultiIndex metadata is not valid JSON.") from None
        return result

    if isinstance(payload, dict):
        version = payload.get("version")
        if version is not None and version != MULTIINDEX_SCHEMA_VERSION:
            if strict:
                raise ValueError(f"Unsupported MultiIndex metadata version {version!r}.")
            return result

    records = payload.get("dims") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        if strict:
            raise ValueError("MultiIndex metadata must contain a 'dims' list.")
        return result
    if strict and not records:
        raise ValueError("MultiIndex metadata must contain at least one dimension record.")

    for record in records:
        if not isinstance(record, dict):
            if strict:
                raise ValueError("Each MultiIndex metadata record must be an object.")
            continue
        dim = record.get("dim")
        levels = record.get("levels")
        if not isinstance(dim, str) or not isinstance(levels, list):
            if strict:
                raise ValueError("MultiIndex records require string 'dim' and list 'levels' values.")
            continue
        if not levels or not all(isinstance(level, str) and level for level in levels):
            if strict:
                raise ValueError("MultiIndex level names must be non-empty strings.")
            continue
        if len(set(levels)) != len(levels):
            if strict:
                raise ValueError(f"MultiIndex metadata for dimension {dim!r} has duplicate levels.")
            continue

        reconstruct = record.get("reconstruct", True)
        unique = record.get("unique", True)
        order = record.get("order", "preserve")
        if reconstruct is not True or unique is not True or order != "preserve":
            if strict:
                raise ValueError(
                    f"MultiIndex metadata for dimension {dim!r} has unsupported semantic expectations."
                )
            continue
        try:
            result = normalise_declared_multiindex(result, dim, levels)
        except ValueError:
            if strict:
                raise
    return result


def restore_declared_multiindexes(ds: xr.Dataset, *, strict: bool = False) -> xr.Dataset:
    """Restore MultiIndexes from explicit storage declarations.

    Args:
        ds: Dataset carrying expanded coordinates and
            :data:`MULTIINDEX_DIMS_ATTR` metadata.
        strict: Raise a focused error for invalid metadata or semantic labels.
            By default, invalid declarations are removed and their coordinates
            remain expanded.

    Returns:
        Dataset with every valid declared MultiIndex restored explicitly.
    """
    return restore_serialisation_multiindexes(ds, strict=strict)
