"""Basis-design diagnostics: which country borders a per-source basis preserves.

A country whose border no source's basis regions cross has a total that is the
sum of whole-region totals. :func:`check_border_preserving_countries` finds
those countries from per-source region labels, a membership matrix and a
support weight, and records for every other country which sources and regions
cross its border and how much of its flux they carry.
:func:`~openghg_inversions.basis.algorithms.country_border_classes` is the
generation side: a class layer that makes a region-constrained basis preserve
listed borders.

The check describes the basis only. It does not make a retained-state country
total complete: in a coherent reduction a country functional ``Q`` still loses
``Q x_perp`` unless it lies in the row space of the restriction ``Pi``. Complete
country totals come from ``co2_country_flux_outputs(..., unresolved=...)``.
:meth:`BorderCheck.leak_fraction_coordinate` attaches each country's border
leak to country outputs (``co2_country_flux_outputs(..., border_check=...)``).

"Country" means any row of a membership matrix with dimensions
``(country, lat, lon)``, such as :attr:`Countries.matrix`, or the classes a
region-constrained basis was built with (see :func:`region_class_membership`).
"""

from __future__ import annotations

import json
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import xarray as xr

from openghg_inversions.array_ops import to_dense
from openghg_inversions.basis.operators import BucketBasisOperator, MultiSourceBucketBasisOperator

from .countries import Countries

if TYPE_CHECKING:
    from openghg_inversions.rhime.co2.co2_affine_output import BoundCo2AffineFluxMap


__all__ = [
    "BorderCheck",
    "RegionLeak",
    "SourceBorder",
    "check_border_preserving_countries",
    "co2_border_check",
    "region_class_membership",
]

# Rounding slack, so that tolerance 0 accepts regions contained up to floating-point error.
_ROUNDING = 1e-12


@dataclass(frozen=True)
class RegionLeak:
    """A basis region with support in a country that is not contained in it.

    Attributes:
        source: Source (sector) whose labels define the region.
        region: Basis label of the region (never an inactive, negative label).
        leak_fraction: Share of the region's support weight outside the country.
        country_fraction: Share of the source's support in the country that
            lies in this region.
    """

    source: str
    region: int
    leak_fraction: float
    country_fraction: float


@dataclass(frozen=True)
class SourceBorder:
    """How one source's regions meet one country's border.

    Fractions are relative to the source's support weight in the country.

    Attributes:
        status: ``"preserved"`` (within tolerance), ``"exempt"`` (no support
            in the country), ``"negligible"`` (fails, but the source's share
            is within the opt-in threshold) or ``"fails"``.
        share: The source's share of the country's support summed over
            sources. Only comparable when supports share units, such as
            ``|flux| * area``.
        excess_fraction: Support of contained regions lying outside the
            country, which the region sum includes.
        missed_fraction: Country support in crossing regions, which the
            region sum omits.
        inactive_fraction: Country support on inactive cells (negative
            labels), which no region carries.
    """

    status: Literal["preserved", "exempt", "negligible", "fails"]
    share: float = 0.0
    excess_fraction: float = 0.0
    missed_fraction: float = 0.0
    inactive_fraction: float = 0.0

    @property
    def leak_fraction(self) -> float:
        """Return the total border leak of this source relative to its own country support."""
        return self.excess_fraction + self.missed_fraction + self.inactive_fraction


@dataclass(frozen=True)
class BorderCheck:
    """Which countries a per-source basis preserves, and why others fail.

    Attributes:
        tolerance: Allowed region leak and allowed country share in crossing
            regions and inactive cells, per source.
        negligible_source_share: Opt-in threshold below which a failing
            source does not disqualify a country. ``0`` disables it.
        qualifying: Countries whose total is a sum of whole regions, in
            membership order.
        regions: For every country, the contained regions per source.
        sources: For every country, the :class:`SourceBorder` of each source.
        failures: For each country with a failing or negligible source, the
            crossing regions of those sources, largest country fraction first
            per source. A failure caused only by inactive cells has no regions
            here; see ``sources``.
    """

    tolerance: float
    negligible_source_share: float
    qualifying: tuple[str, ...]
    regions: Mapping[str, Mapping[str, tuple[int, ...]]]
    sources: Mapping[str, Mapping[str, SourceBorder]]
    failures: Mapping[str, tuple[RegionLeak, ...]] = field(default_factory=dict)

    @property
    def non_qualifying(self) -> tuple[str, ...]:
        """Countries whose border at least one non-negligible source's regions cross."""
        return tuple(country for country in self.regions if country not in self.qualifying)

    @property
    def exempt_sources(self) -> dict[str, tuple[str, ...]]:
        """Sources with no support in each country."""
        return {
            country: tuple(source for source, border in borders.items() if border.status == "exempt")
            for country, borders in self.sources.items()
        }

    def failing_sources(self, country: str) -> tuple[str, ...]:
        """Return the sources that disqualify ``country``, in check order."""
        return tuple(source for source, border in self.sources[country].items() if border.status == "fails")

    def negligible_sources(self, country: str) -> tuple[str, ...]:
        """Return the failing sources ignored under ``negligible_source_share``."""
        return tuple(
            source for source, border in self.sources[country].items() if border.status == "negligible"
        )

    def exact_borders(self, country: str) -> bool:
        """Return whether ``country`` qualifies with no leak at all and no negligible source."""
        return (
            country in self.qualifying
            and not self.negligible_sources(country)
            and all(border.leak_fraction == 0.0 for border in self.sources[country].values())
        )

    def leak_fraction(self, country: str) -> float:
        """Return the country's border leak, as a share of its support summed over sources."""
        return float(sum(border.share * border.leak_fraction for border in self.sources[country].values()))

    def leak_fraction_coordinate(self, countries: Iterable[Hashable]) -> xr.DataArray:
        """Return :meth:`leak_fraction` of ``countries`` as a ``border_leak_fraction`` coordinate.

        Zero means every source's regions keep to the country's border, so its
        total is a sum of whole-region totals. The coordinate's attributes
        record the check's tolerances.

        Args:
            countries: Country labels, in the order of the output's
                ``country`` dimension. Each must have been checked.

        Returns:
            xarray.DataArray: Float leak fractions on ``country``.

        Raises:
            ValueError: If a country was not checked.
        """
        labels = [str(country) for country in countries]
        missing = [country for country in labels if country not in self.sources]
        if missing:
            raise ValueError(f"Countries {missing!r} are not in the border check.")
        return xr.DataArray(
            np.array([self.leak_fraction(country) for country in labels], dtype=float),
            dims="country",
            coords={"country": labels},
            name="border_leak_fraction",
            attrs={
                "long_name": "share of the country's support in basis regions crossing its border",
                "units": "1",
                "border_check_tolerance": float(self.tolerance),
                "border_check_negligible_source_share": float(self.negligible_source_share),
            },
        )

    def to_attrs(self) -> dict[str, str]:
        """Return NetCDF-safe output metadata describing this check.

        Returns:
            Tolerances, qualifying and non-qualifying countries (JSON lists),
            ``border_leak_fractions`` (JSON object per qualifying country),
            and ``border_check_details``: for each country that fails, leaks
            or has a negligible source, the record of each non-exempt source
            and its crossing regions.
        """
        details = {}
        for country, borders in self.sources.items():
            if self.exact_borders(country):
                continue
            regions_by_source: dict[str, list[dict[str, float | int]]] = {}
            for leak in self.failures.get(country, ()):
                regions_by_source.setdefault(leak.source, []).append(
                    {
                        "region": leak.region,
                        "leak_fraction": leak.leak_fraction,
                        "country_fraction": leak.country_fraction,
                    }
                )
            details[country] = {
                source: {
                    "status": border.status,
                    "share": border.share,
                    "excess_fraction": border.excess_fraction,
                    "missed_fraction": border.missed_fraction,
                    "inactive_fraction": border.inactive_fraction,
                    "crossing_regions": regions_by_source.get(source, []),
                }
                for source, border in borders.items()
                if border.status != "exempt"
            }
        return {
            "border_check_tolerance": repr(self.tolerance),
            "border_check_negligible_source_share": repr(self.negligible_source_share),
            "border_preserving_countries": json.dumps(list(self.qualifying)),
            "non_border_preserving_countries": json.dumps(list(self.non_qualifying)),
            "border_leak_fractions": json.dumps(
                {country: self.leak_fraction(country) for country in self.qualifying}
            ),
            "border_check_details": json.dumps(details, sort_keys=True),
        }


def _grid_values(array: xr.DataArray, reference: xr.DataArray, *, name: str) -> np.ndarray:
    """Return eager 2-D values of ``array`` on the exact ``(lat, lon)`` grid of ``reference``."""
    if set(array.dims) != {"lat", "lon"}:
        raise ValueError(f"{name} must have exactly lat/lon dimensions; got {array.dims!r}.")
    array, _ = xr.align(array, reference, join="exact", copy=False)
    return np.asarray(to_dense(array.transpose("lat", "lon")).values)


def check_border_preserving_countries(
    labels: Mapping[str, xr.DataArray],
    membership: xr.DataArray,
    support: Mapping[str, xr.DataArray] | None = None,
    *,
    tolerance: float = 0.0,
    negligible_source_share: float = 0.0,
) -> BorderCheck:
    """Find the countries whose total is a sum of whole basis regions for every source.

    For source ``s`` with non-negative support weight ``w`` (for example
    ``|flux| * area``) and country fractions ``f_c``, region ``r`` overlaps
    country ``c`` by ``O = sum_{i in r} f_c(i) w(i)``. It is *contained* in
    ``c`` when its leak ``1 - O / sum_{i in r} w(i)`` is at most
    ``tolerance``. A source preserves ``c`` when the share of its support in
    ``c`` lying in non-contained regions or on inactive cells is at most
    ``tolerance``. A country qualifies when every source preserves it, is
    exempt, or is negligible.

    A source with no support in a country, such as an ocean source whose
    regions hold only sea cells, or whose flux is zero on the country's cells,
    is exempt for that country. The exemption follows from labels, support and
    membership only; source names play no part.

    Args:
        labels: Integer basis labels per source on ``(lat, lon)``. Zero and
            positive labels are regions; negative labels mark inactive cells,
            as in :func:`~openghg_inversions.basis.covariance_products.absolute_weighted_regional_mean_restriction`.
            Sources may use different labels.
        membership: Country fractions in ``[0, 1]`` with dimensions
            ``(country, lat, lon)``, for example :attr:`Countries.matrix`. Its
            ``lat``/``lon`` coordinates define the grid.
        support: Optional non-negative weight per source on ``(lat, lon)``.
            ``None`` gives every cell weight one, which checks geometry only and
            does not exempt sources whose regions are mixed but whose flux is
            zero on land. Prefer ``|flux| * area`` summed over time.
        tolerance: Allowed leak per region and allowed share of the country
            in crossing regions and inactive cells. The default ``0`` is
            strict; fractional border cells need a positive tolerance.
        negligible_source_share: Opt-in. A source that fails for a country
            but carries at most this share of the country's support summed
            over sources is reported as ``"negligible"`` and does not
            disqualify it. Its leak still counts in
            :meth:`BorderCheck.leak_fraction`.

    Returns:
        BorderCheck: Qualifying countries, contained regions, per-source
        leaks and statuses, and the crossing regions of failing sources.

    Raises:
        ValueError: If inputs are not on one exact grid, support or membership
            is negative, labels are not integers, or a tolerance is outside
            ``[0, 1)``.

    Notes:
        Inputs are computed eagerly, one country row at a time.
    """
    if not 0 <= tolerance < 1 or not 0 <= negligible_source_share < 1:
        raise ValueError("tolerance and negligible_source_share must lie in [0, 1).")
    if set(membership.dims) != {"country", "lat", "lon"}:
        raise ValueError("membership must have dimensions country, lat and lon.")
    if not labels:
        raise ValueError("labels must contain at least one source.")
    grid = membership.isel(country=0, drop=True)
    countries = [str(country) for country in membership["country"].values]

    prepared = {}
    for source, source_labels in labels.items():
        values = _grid_values(source_labels, grid, name=f"labels[{source!r}]")
        if not np.issubdtype(values.dtype, np.integer):
            if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
                raise ValueError(f"labels[{source!r}] must hold finite integer labels.")
            values = values.astype(np.int64)
        if support is None:
            weight = np.ones(values.shape)
        else:
            weight = _grid_values(support[source], grid, name=f"support[{source!r}]").astype(float)
            if np.any(~np.isfinite(weight)) or np.any(weight < 0):
                raise ValueError(f"support[{source!r}] must be finite and non-negative.")
        values, weight = values.ravel(), weight.ravel()
        active = values >= 0
        region_ids, codes = np.unique(values[active], return_inverse=True)
        region_weight = np.bincount(codes, weights=weight[active], minlength=len(region_ids))
        prepared[str(source)] = (active, region_ids, codes, weight, region_weight)

    qualifying = []
    regions: dict[str, dict[str, tuple[int, ...]]] = {}
    sources: dict[str, dict[str, SourceBorder]] = {}
    failures: dict[str, tuple[RegionLeak, ...]] = {}
    for index, country in enumerate(countries):
        fraction = np.asarray(to_dense(membership.isel(country=index)).transpose("lat", "lon").values, float)
        if np.any(fraction < 0) or np.any(fraction > 1 + 1e-6):
            raise ValueError(f"membership of {country!r} must lie in [0, 1].")
        fraction = fraction.ravel()
        regions[country] = {}
        records: dict[str, tuple[float, SourceBorder, list[RegionLeak]]] = {}
        for source, (active, region_ids, codes, weight, region_weight) in prepared.items():
            weighted = fraction * weight
            country_weight = float(weighted.sum())
            if country_weight <= 0:
                regions[country][source] = ()
                records[source] = (0.0, SourceBorder("exempt"), [])
                continue
            overlap = np.bincount(codes, weights=weighted[active], minlength=len(region_ids))
            touched = overlap > 0
            leak = np.zeros_like(overlap)
            leak[touched] = 1 - overlap[touched] / region_weight[touched]
            contained = touched & (leak <= tolerance + _ROUNDING)
            crossing = touched & ~contained
            regions[country][source] = tuple(int(region) for region in region_ids[contained])
            missed = float(overlap[crossing].sum()) / country_weight
            inactive = float(weighted[~active].sum()) / country_weight
            excess = float((region_weight[contained] - overlap[contained]).sum()) / country_weight
            fails = missed + inactive > tolerance + _ROUNDING
            order = np.argsort(-overlap[crossing], kind="stable")
            leaks = [
                RegionLeak(source, int(region), float(region_leak), float(region_overlap / country_weight))
                for region, region_leak, region_overlap in zip(
                    region_ids[crossing][order], leak[crossing][order], overlap[crossing][order]
                )
            ]
            border = SourceBorder("fails" if fails else "preserved", 0.0, excess, missed, inactive)
            records[source] = (country_weight, border, leaks)

        total = sum(country_weight for country_weight, _, _ in records.values())
        sources[country] = {}
        country_failures: list[RegionLeak] = []
        for source, (country_weight, border, leaks) in records.items():
            share = country_weight / total if total > 0 else 0.0
            status = border.status
            if status == "fails" and share <= negligible_source_share:
                status = "negligible"
            sources[country][source] = SourceBorder(
                status, share, border.excess_fraction, border.missed_fraction, border.inactive_fraction
            )
            if status in ("fails", "negligible"):
                country_failures.extend(leaks)
        if country_failures:
            failures[country] = tuple(country_failures)
        if not any(border.status == "fails" for border in sources[country].values()):
            qualifying.append(country)
    return BorderCheck(
        tolerance=float(tolerance),
        negligible_source_share=float(negligible_source_share),
        qualifying=tuple(qualifying),
        regions=regions,
        sources=sources,
        failures=failures,
    )


def region_class_membership(
    region_classes: xr.DataArray,
    *,
    unmapped_values: tuple[Hashable, ...] = (),
) -> xr.DataArray:
    """Return a membership matrix with one row per class of a region-class map.

    Use it in place of a country matrix to report totals for exactly the
    classes a region-constrained basis was built with.

    Args:
        region_classes: Class field on ``(lat, lon)``, as passed to
            :func:`~openghg_inversions.basis.algorithms.region_constrained_basis`.
            Null cells and ``unmapped_values`` belong to no class.
        unmapped_values: Additional class values without a row.

    Returns:
        xarray.DataArray: Zero-one membership on ``(country, lat, lon)``. The
        ``country`` coordinate holds ``str(class)`` in sorted order.
    """
    values = region_classes.transpose("lat", "lon").values
    unmapped = set(unmapped_values)
    text = np.empty(values.shape, dtype=object)
    for index, value in np.ndenumerate(values):
        missing = not isinstance(value, tuple) and bool(pd.isna(value))
        text[index] = "" if missing or value in unmapped else str(value)
    classes = sorted({name for name in text.ravel() if name})
    rows = np.stack([(text == name).astype("float64") for name in classes])
    return xr.DataArray(
        rows,
        dims=("country", "lat", "lon"),
        coords={"country": classes, "lat": region_classes["lat"], "lon": region_classes["lon"]},
        name="region_class_membership",
    )


def _affine_labels(bound: BoundCo2AffineFluxMap) -> dict[str, xr.DataArray]:
    """Return per-source labels from a bucket prolongation."""
    prolongation = bound.affine_map.prolongation
    if isinstance(prolongation, MultiSourceBucketBasisOperator):
        return {str(source): bf for source, bf in prolongation.basis_flat.items()}
    if isinstance(prolongation, BucketBasisOperator):  # AffineFluxMap allows it only without a source axis.
        return {"total": prolongation.basis_flat}
    raise ValueError("Explicit affine maps need their basis region labels passed as `labels`.")


def _flux_support(
    bound: BoundCo2AffineFluxMap, area: xr.DataArray, source_dim: str | None
) -> dict[str, xr.DataArray]:
    """Return ``|F| * area`` summed over non-native axes, per source."""
    flux = bound.affine_map.flux
    extra = [dim for dim in flux.dims if dim not in ("lat", "lon", source_dim)]
    magnitude = (abs(to_dense(flux)).sum(extra).astype("float64") * area).compute()
    if source_dim is None:
        return {"total": magnitude}
    return {str(source): magnitude.sel({source_dim: source}, drop=True) for source in flux[source_dim].values}


def co2_border_check(
    bound: BoundCo2AffineFluxMap,
    countries: Countries,
    labels: Mapping[str, xr.DataArray] | None = None,
    *,
    membership: xr.DataArray | None = None,
    support: Mapping[str, xr.DataArray] | None = None,
    tolerance: float = 0.0,
    negligible_source_share: float = 0.0,
) -> tuple[dict[str, xr.DataArray], BorderCheck]:
    """Check which countries a CO2 affine map's per-source regions preserve.

    Args:
        bound (openghg_inversions.rhime.co2.co2_affine_output.BoundCo2AffineFluxMap):
            Reconstruction bound to its prepared reference.
        countries: Country membership and cell areas on the map's grid.
        labels: Region labels per native source,
            keyed by the map's native source labels (one key, any name, for a
            map without a source axis). ``None`` reads a bucket
            prolongation; an explicit map must pass the labels of the regions
            its prolongation was built from. Negative labels are inactive cells.
        membership: Optional membership replacing ``countries.matrix``.
        support: Optional support per source. ``None`` uses ``|flux| * area``
            summed over non-native axes such as time. That assumes the
            multiplicative scaling of the affine map: a cell with zero
            reference flux carries no flux in any draw.
        tolerance: See :func:`check_border_preserving_countries`.
        negligible_source_share: See :func:`check_border_preserving_countries`.

    Returns:
        The resolved labels, keyed by native source, and the border check.

    Raises:
        ValueError: If labels are missing or not keyed by the native sources.
    """
    native_dims = bound.affine_map.native_dims
    source_dim = native_dims[0] if len(native_dims) == 3 else None
    resolved = dict(_affine_labels(bound) if labels is None else labels)
    if source_dim is not None:
        expected = [str(source) for source in bound.affine_map.native_mean.indexes[source_dim]]
        if list(map(str, resolved)) != expected:
            raise ValueError(f"labels must be keyed by the native sources {expected!r} in order.")
    elif len(resolved) != 1:
        raise ValueError("A map without a source axis takes labels for exactly one source.")
    if support is None:
        support = _flux_support(bound, countries.area_grid, source_dim)
        if source_dim is None:  # The single source may take any label key.
            support = dict.fromkeys(resolved, support["total"])
    matrix = countries.matrix if membership is None else membership
    check = check_border_preserving_countries(
        resolved, matrix, support, tolerance=tolerance, negligible_source_share=negligible_source_share
    )
    return resolved, check
