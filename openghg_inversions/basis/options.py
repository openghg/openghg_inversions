"""Resolved choices shared by recipes that construct flux bases."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True, kw_only=True)
class RegionClassOptions:
    """Class map selected for region-constrained basis generation.

    Each distinct non-missing map value is one class, and generated basis
    regions never cross class boundaries. The map may be a land/sea map, a raw
    multiclass country or region map, or a direct mask. The external form is
    the nested ``region_classes`` mapping keyed by field name. Selection is
    data-free: the application preparation boundary reads the map.

    Attributes:
        path: Exact NetCDF class map. ``None`` selects ``landsea_path`` when
            set, otherwise the domain's packaged land/sea map.
        variable: Class variable in the map. ``None`` reads ``country`` when
            present, otherwise ``region``.
        unmapped_values: Class values, such as an ocean code, treated like
            missing cells: they stay outside every generated region and
            receive basis label ``0``.
    """

    path: Path | None = None
    variable: str | None = None
    unmapped_values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Reject selections that cannot name a class map."""
        if self.path is not None and not isinstance(self.path, Path):
            raise ValueError(f"`region_classes.path` must be a filesystem path; got {self.path!r}.")
        if self.variable is not None and (not isinstance(self.variable, str) or not self.variable.strip()):
            raise ValueError(f"`region_classes.variable` must be a non-empty name; got {self.variable!r}.")
        if not isinstance(self.unmapped_values, tuple):
            raise ValueError(
                f"`region_classes.unmapped_values` must be a tuple; got {type(self.unmapped_values).__name__}."
            )
        if any(
            isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value)
            for value in self.unmapped_values
        ):
            raise ValueError(
                f"`region_classes.unmapped_values` must be finite numbers; got {self.unmapped_values!r}."
            )

    @classmethod
    def from_params(cls, params: Mapping[str, Any] | RegionClassOptions) -> RegionClassOptions:
        """Resolve the nested ``region_classes`` mapping.

        Args:
            params: Field values keyed by field name, with a resolved
                filesystem path, or an already resolved selection. A list of
                unmapped values is accepted.

        Returns:
            The given selection, or a new resolved selection.

        Raises:
            ValueError: If ``params`` is not a mapping, names an unknown field,
                or holds an invalid value.
        """
        if isinstance(params, RegionClassOptions):
            return params
        if not isinstance(params, Mapping):
            raise ValueError(f"`region_classes` must be a mapping; got {type(params).__name__}.")
        unknown = sorted(set(params) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unsupported `region_classes` option(s): {unknown!r}")
        values = params.get("unmapped_values", ())
        if not isinstance(values, list | tuple):
            raise ValueError(f"`region_classes.unmapped_values` must be a list of numbers; got {values!r}.")
        return cls(**{**params, "unmapped_values": tuple(values)})

    def to_params(self) -> dict[str, Any]:
        """Return the nested mapping that :meth:`from_params` reads back, borrowing values."""
        return {"path": self.path, "variable": self.variable, "unmapped_values": list(self.unmapped_values)}


@dataclass(frozen=True, kw_only=True)
class FluxBasisOptions:
    """Select a saved flux basis or configure generation on a transport domain.

    Attributes:
        domain: Domain for selecting packaged support maps and labelling the basis.
        basis_path: Exact retained operator artifact.
        basis_partition_path: File containing a labelled grid partition.
        basis_partition_paths: Files containing a time-varying grid partition.
        landsea_path: Exact land/sea class map, overriding the packaged map.
            It is also the default region-constrained class map.
        outer_regions_path: Exact outer-region map, overriding the packaged map.
        basis_algorithm: Algorithm used when no saved basis or partition is selected.
        nbasis: Target number of generated regions, counting inner regions only
            when the outer regions are fixed.
        basis_seed: Optional seed for reproducible quadtree generation. Saved
            artifacts and partitions ignore the seed.
        fix_basis_outer_regions: Use fixed outer regions during generation.
        region_classes: Class map for ``"region_constrained"`` generation;
            ``None`` selects ``landsea_path`` or the domain's packaged land/sea
            map. A selection is rejected when generating with another
            algorithm and is inactive when a saved basis or partition is selected.
    """

    domain: str
    basis_path: Path | None = None
    basis_partition_path: Path | None = None
    basis_partition_paths: tuple[Path, ...] | None = None
    landsea_path: Path | None = None
    outer_regions_path: Path | None = None
    basis_algorithm: str | None = "weighted"
    nbasis: int = 100
    basis_seed: int | None = None
    fix_basis_outer_regions: bool = False
    region_classes: RegionClassOptions | None = None

    def __post_init__(self) -> None:
        """Reject a class map selected for generation by another algorithm."""
        generating = all(
            value is None for value in (self.basis_path, self.basis_partition_path, self.basis_partition_paths)
        )
        if self.region_classes is not None and generating and self.basis_algorithm != "region_constrained":
            raise ValueError(
                "`region_classes` applies only when generating with "
                f"`basis_algorithm = 'region_constrained'`; got {self.basis_algorithm!r}."
            )
