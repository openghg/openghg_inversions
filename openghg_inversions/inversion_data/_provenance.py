"""Selected retrieval identities, independent of storage and scientific compatibility."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np
import xarray as xr

Identifier = str | int | tuple[str | int, ...]


@dataclass(frozen=True)
class InputProvenance:
    """Selected store, UUID and data version for one input or combined inputs.

    Missing identities remain ``"unknown"``. Tuples preserve the order of
    identifiers when retrieval combines several inputs.

    Attributes:
        store: Selected object-store identifier or identifiers.
        uuid: Selected OpenGHG object UUID or UUIDs.
        dataversion: Selected data version or versions, never a catalog guess.
    """

    store: Identifier = "unknown"
    uuid: Identifier = "unknown"
    dataversion: Identifier = "unknown"

    def __bool__(self) -> bool:
        """Whether at least one selected identifier is known."""
        return any(
            item != "unknown"
            for value in (self.store, self.uuid, self.dataversion)
            for item in (value if isinstance(value, tuple) else (value,))
        )


@dataclass(frozen=True)
class MergedDataProvenance:
    """OpenGHG software identity and selected inputs of a merged-data record.

    Input mappings are copied on construction; immutable input identities can
    be shared. These descriptive facts do not establish scientific compatibility.

    Attributes:
        openghg_version: OpenGHG package version used for retrieval, or unknown.
        openghg_commit: OpenGHG source revision used for retrieval, or unknown.
        observations: Observation identities keyed by retained site label.
        footprints: Footprint identities keyed by retained site label.
        flux: Flux identities keyed by source label.
        boundary: Boundary-condition identity, absent when no boundary was used.
        temporal_flux: Identities of additional full-month flux retrievals keyed
            by source.
    """

    openghg_version: str = "unknown"
    openghg_commit: str = "unknown"
    observations: Mapping[str, InputProvenance] = field(default_factory=dict)
    footprints: Mapping[str, InputProvenance] = field(default_factory=dict)
    flux: Mapping[str, InputProvenance] = field(default_factory=dict)
    boundary: InputProvenance | None = None
    temporal_flux: Mapping[str, InputProvenance] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("observations", "footprints", "flux", "temporal_flux"):
            object.__setattr__(self, name, dict(getattr(self, name)))

    def __bool__(self) -> bool:
        """Whether software or selected input identities are known."""
        return (
            self.openghg_version != "unknown" or self.openghg_commit != "unknown"
            or any(self.observations.values()) or any(self.footprints.values())
            or any(self.flux.values()) or bool(self.boundary) or any(self.temporal_flux.values())
        )

    @classmethod
    def from_retrieval(
        cls,
        *,
        observations: Mapping[str, InputProvenance],
        footprints: Mapping[str, InputProvenance],
        flux: Mapping[str, InputProvenance],
        boundary: InputProvenance | None = None,
        temporal_flux: Mapping[str, InputProvenance] | None = None,
    ) -> MergedDataProvenance:
        """Record currently installed OpenGHG identity for a fresh retrieval."""
        import openghg

        return cls(
            openghg_version=str(getattr(openghg, "__version__", None) or "unknown"),
            openghg_commit=str(getattr(openghg, "__revisionid__", None) or "unknown"),
            observations=observations,
            footprints=footprints,
            flux=flux,
            boundary=boundary,
            temporal_flux=temporal_flux if temporal_flux is not None else {},
        )

    def retain_sites(self, sites: Iterable[str]) -> MergedDataProvenance:
        """Keep site identities in selection order, owning new input mappings."""
        sites = tuple(sites)
        return replace(
            self,
            observations={site: self.observations[site] for site in sites},
            footprints={site: self.footprints[site] for site in sites},
        )


def selected_provenance(
    value: Any, store: Any = None, *, requested_version: str | None = None
) -> InputProvenance:
    """Keep selected identifiers; infer latest only for a known retrieval request.

    OpenGHG typed wrappers can lose the generic object's selected ``_version``.
    A retrieval owner may supply ``requested_version="latest"`` when its getter
    guarantees a single UUID. Catalog ``latest_version`` alone does not identify
    arbitrary supplied data, which may come from an older version.
    """
    metadata = {} if isinstance(value, xr.Dataset) else getattr(value, "metadata", {})
    attrs = (
        value.attrs if isinstance(value, xr.Dataset) else getattr(getattr(value, "data", None), "attrs", {})
    )
    selected: dict[str, Identifier] = {}
    for name, aliases in {
        "store": ("store", "object_store"),
        "uuid": ("uuid", "UUID"),
        "dataversion": ("dataversion", "data_version"),
    }.items():
        result = next(
            (source[key] for source in (metadata, attrs) for key in aliases if source.get(key) is not None),
            None,
        )
        if name == "store" and result is None:
            result = store
        if result is None and name in {"uuid", "dataversion"}:
            result = getattr(value, "_uuid" if name == "uuid" else "_version", None)
        if name == "dataversion" and result is None and requested_version is not None:
            result = metadata.get("latest_version") if requested_version == "latest" else requested_version
        if isinstance(result, np.integer):
            result = int(result)
        if isinstance(result, list | tuple):
            result = tuple(int(item) if isinstance(item, np.integer) else item for item in result)
        if isinstance(result, list | tuple) and all(type(item) in (str, int) for item in result):
            selected[name] = tuple(result)
        else:
            selected[name] = cast(str | int, result) if type(result) in (str, int) else "unknown"
    return InputProvenance(**selected)


def footprint_metadata(value: Any) -> dict[str, object]:
    """Normalize footprint identity, preferring usable dataset attributes."""
    attrs = value.attrs if isinstance(value, xr.Dataset) else value.data.attrs
    metadata = getattr(value, "metadata", {})
    result: dict[str, object] = {}
    for name, aliases in {
        "transport_model": ("model", "transport_model"),
        "transport_model_version": ("transport_model_version", "model_version"),
        "met_model": ("met_model", "metmodel"),
    }.items():
        for source in (attrs, metadata):
            for key in aliases:
                candidate = source.get(key)
                if isinstance(candidate, str) and candidate.strip() and candidate.strip().lower() not in {
                    "none", "not_set", "unknown"
                }:
                    result[name] = candidate.strip()
                    break
            if name in result:
                break
    for source in (attrs, metadata):
        level = source.get("max_level")
        if isinstance(level, (int, np.integer)) and not isinstance(level, (bool, np.bool_)):
            result["max_level"] = int(level)
            break
    return result
