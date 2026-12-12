"""Prepare delta(O2/N2) observations and responses in per meg (#1137).

A delta(O2/N2) site is prepared from O2 amounts, then expressed in per meg::

    delta = 1e6 * ((x_O2 / x_N2) / R - 1)

Boundary O2 and N2 are mixed through the particle endpoints first (a ratio of
weighted means), and only then formed into delta. Regional O2 and N2
responses are amounts per mole of arriving air (ppm); CO2 exchange dilutes O2
and N2 equally and cancels. The regional terms are linearised about each
release's mixed boundary parcel::

    delta ~= delta_b + k_O q_O2 + k_N q_N2
    k_O =  1e6 (R_b / R) / x_O2_b      [per meg per ppm, x in ppm]
    k_N = -1e6 (R_b / R) / x_N2_b

The gains are applied once, to native release responses, before observation
averaging. The exact prior delta is kept beside the linear one so the
linearisation can be checked.

The reference ratio ``R`` comes from the O2 boundary product's metadata or from
:class:`DeltaO2N2Preparation`; a missing ``R`` is an error. ``R`` realises a
named delta scale. Observations on another scale need an explicit
:class:`DeltaScaleConversion`; no scale relation is ever assumed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import xarray as xr

from ._boundary import BoundaryTimeMethod
from ._units import mole_fraction_unit_scale
from .o2n2 import (
    DELTA_O2_N2,
    DELTA_O2_N2_ATTR_PREFIX,
    O2_OBSERVABLE_ATTR,
    DeltaO2N2Declaration,
    is_per_meg_unit,
)

#: Units of every per-meg array this module writes.
PER_MEG = "per meg"
#: Amount units used for O2/N2 boundary and regional terms.
AMOUNT_UNITS = "ppm"
#: Observation attributes that may name the calibration scale.
SCALE_ATTRS = ("scale", "calibration_scale", DELTA_O2_N2_ATTR_PREFIX + "scale")
#: O2 boundary attribute naming the delta scale realised by the reference ratio.
REFERENCE_SCALE_ATTR = DELTA_O2_N2_ATTR_PREFIX + "reference_scale"


def _text(value: object, name: str) -> str:
    """Require a nonempty metadata string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _finite(value: object, name: str) -> float:
    """Check a scalar configuration value without accepting booleans."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return float(value)


@dataclass(frozen=True)
class DeltaScaleConversion:
    """Declared affine conversion of delta(O2/N2) between two scales.

    ``delta_target = slope * delta_source + offset`` in per meg. Uncertainties
    are multiplied by ``abs(slope)``. A change of reference ratio alone is
    ``slope = R_source / R_target`` and ``offset = 1e6 * (slope - 1)``; span
    corrections need the provider's values. Nothing here is defaulted.

    Attributes:
        source_scale: Scale of the supplied observations.
        target_scale: Scale realised by the reference ratio.
        slope: Finite, positive dimensionless slope.
        offset: Finite offset in per meg.
        source: Where the conversion comes from.
    """

    source_scale: str
    target_scale: str
    slope: float
    offset: float
    source: str

    def __post_init__(self) -> None:
        for name in ("source_scale", "target_scale", "source"):
            _text(getattr(self, name), f"DeltaScaleConversion.{name}")
        if self.source_scale == self.target_scale:
            raise ValueError("DeltaScaleConversion needs two different scales.")
        if _finite(self.slope, "DeltaScaleConversion.slope") <= 0:
            raise ValueError("DeltaScaleConversion.slope must be positive.")
        _finite(self.offset, "DeltaScaleConversion.offset")

    def to_record(self) -> dict[str, Any]:
        """Return the conversion parameters and source as a JSON-ready mapping."""
        return {
            "source_scale": self.source_scale, "target_scale": self.target_scale,
            "slope": float(self.slope), "offset": float(self.offset), "units": PER_MEG, "source": self.source,
        }


@dataclass(frozen=True)
class N2Curtain:
    """N2 boundary curtains mixed through the same particle endpoints as O2.

    Attributes:
        boundary: ``vmr_n/e/s/w`` N2 curtains on the O2 curtain grid and times,
            with mole-fraction units and ``time_period`` metadata.
        source: Where the curtains come from.
    """

    boundary: xr.Dataset
    source: str
    label = "curtain"

    def __post_init__(self) -> None:
        if not isinstance(self.boundary, xr.Dataset):
            raise TypeError("N2Curtain.boundary must be an xarray Dataset.")
        _text(self.source, "N2Curtain.source")


@dataclass(frozen=True)
class N2Station:
    """An N2 mole-fraction series at the site, used for the boundary parcel.

    The series replaces the mixed curtain N2 at each footprint release time; it
    carries no directional N2 information.

    Attributes:
        series: Mixed N2 on an indexed ``time`` covering every footprint release,
            with mole-fraction units. For mean-age timing the series must
            already use the same cell-wise lags and declare
            ``bc_time_method="mean_age"``.
        source: Where the series comes from.
    """

    series: xr.DataArray
    source: str
    label = "station"

    def __post_init__(self) -> None:
        if not isinstance(self.series, xr.DataArray) or self.series.dims != ("time",):
            raise ValueError("N2Station.series must be a DataArray on ('time',).")
        _text(self.series.attrs.get("units"), "N2Station.series units")
        _text(self.source, "N2Station.source")


@dataclass(frozen=True)
class N2MassBalance:
    """N2 from a constant N2 share of the inert remainder (#903 fallback).

    ``x_N2 = s * (1 - x_O2 - x_CO2)`` with ``s = n2 / (1 - o2 - co2)`` from the
    declared reference composition. It accounts for dilution by O2/CO2 exchange
    and omits any independent N2 exchange.

    Attributes:
        co2: Mixed boundary CO2 on an indexed ``time`` covering every footprint
            release, with mole-fraction units. For mean-age timing supply CO2
            prepared with the same lags and labelled ``bc_time_method="mean_age"``.
        reference_composition: ``o2``, ``n2`` and ``co2`` in mol/mol.
        source: Where the composition comes from.
    """

    co2: xr.DataArray
    reference_composition: Mapping[str, float]
    source: str
    label = "mass_balance"

    def __post_init__(self) -> None:
        if not isinstance(self.co2, xr.DataArray) or self.co2.dims != ("time",):
            raise ValueError("N2MassBalance.co2 must be a DataArray on ('time',).")
        _text(self.co2.attrs.get("units"), "N2MassBalance.co2 units")
        composition = dict(self.reference_composition)
        if set(composition) != {"o2", "n2", "co2"}:
            raise ValueError("N2MassBalance.reference_composition needs exactly o2, n2 and co2 (mol/mol).")
        values = {name: _finite(value, f"reference_composition[{name!r}]") for name, value in composition.items()}
        if any(value <= 0 for value in values.values()) or math.fsum(values.values()) > 1:
            raise ValueError("N2MassBalance.reference_composition must be positive fractions summing to at most one.")
        object.__setattr__(self, "reference_composition", values)
        _text(self.source, "N2MassBalance.source")


N2Policy = N2Curtain | N2Station | N2MassBalance


@dataclass(frozen=True)
class DeltaO2N2Preparation:
    """Explicit choices for preparing a per-meg delta(O2/N2) surface site.

    Attributes:
        n2: N2 policy for the mixed boundary parcel.
        mass_tolerance: Allowed absolute deviation of total particle mass from
            one before joint normalisation; ``0 <= tolerance < 1``.
        reference_ratio: O2/N2 reference ratio, unless the O2 boundary product
            declares ``delta_o2_n2_reference_ratio``. Both must agree if given.
        reference_ratio_source: Where ``reference_ratio`` comes from.
        reference_scale: Delta scale that ``reference_ratio`` realises, unless
            the O2 boundary product declares ``delta_o2_n2_reference_scale``.
        observation_scale: Observation calibration scale, unless the
            observations declare ``scale`` or ``calibration_scale``. Seek it
            from the data provider; it is never guessed.
        scale_conversion: Required when the observation scale differs from
            ``reference_scale``; applied to observations and their errors.
        n2_sources: Flux sources that are N2 rather than O2 fluxes.
    """

    n2: N2Policy
    mass_tolerance: float
    reference_ratio: float | None = None
    reference_ratio_source: str | None = None
    reference_scale: str | None = None
    observation_scale: str | None = None
    scale_conversion: DeltaScaleConversion | None = None
    n2_sources: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.n2, N2Curtain | N2Station | N2MassBalance):
            raise TypeError("n2 must be N2Curtain, N2Station or N2MassBalance.")
        tolerance = _finite(self.mass_tolerance, "mass_tolerance")
        if not 0 <= tolerance < 1:
            raise ValueError("mass_tolerance must satisfy 0 <= tolerance < 1.")
        object.__setattr__(self, "n2_sources", tuple(self.n2_sources))


@dataclass(frozen=True)
class ResolvedDeltaO2N2:
    """Checked declaration and preparation metadata for a site.

    Attributes:
        declaration: Observable on the target scale.
        reference_scale: Scale realised by the boundary ratio.
        observation_scale: Original observation scale.
        conversion: Transformation applied to the measured values, if required.
        reference_composition: Mole fractions used by the mass-balance policy.
    """

    declaration: DeltaO2N2Declaration
    reference_scale: str
    observation_scale: str
    conversion: DeltaScaleConversion | None
    reference_composition: Mapping[str, float] | None = None

    def provenance(self) -> dict[str, Any]:
        """Return JSON-ready scale, conversion and nitrogen preparation details."""
        record = {
            **self.declaration.to_provenance(),
            "reference_scale": self.reference_scale,
            "observation_scale": self.observation_scale,
            "scale_conversion": None if self.conversion is None else self.conversion.to_record(),
        }
        if self.reference_composition is not None:
            record["reference_composition"] = dict(self.reference_composition)
        return record


def _one(values: Mapping[str, object], name: str) -> object | None:
    """Resolve agreeing scalar declarations, including NumPy attributes from NetCDF."""
    present = {key: value for key, value in values.items() if value is not None}
    first = next(iter(present.values()), None)
    if any(value != first for value in present.values()):
        raise ValueError(f"Conflicting {name}: {present}.")
    return first


def resolve_delta_o2_n2(
    observations: xr.Dataset, primary: str, boundary: xr.Dataset, options: DeltaO2N2Preparation,
) -> ResolvedDeltaO2N2:
    """Check the observable, reference ratio and scales before any arrays are built.

    Args:
        observations: Supplied observations (attributes only are read).
        primary: Name of the primary observation variable.
        boundary: O2 boundary product (attributes only are read).
        options: Explicit choices.

    Returns:
        The declaration OGI writes for the prepared rows.

    Raises:
        ValueError: If the observations are not per meg or declare another
            observable, the reference ratio or a scale is missing or conflicts,
            or the scales differ without a matching conversion.
    """
    units = observations[primary].attrs.get("units")
    if not is_per_meg_unit(units):
        raise ValueError(f"delta(O2/N2) observations must be in per meg, not {units!r}.")
    for attrs in (observations.attrs, observations[primary].attrs):
        observable = attrs.get(O2_OBSERVABLE_ATTR)
        if observable is not None and observable != DELTA_O2_N2:
            raise ValueError(f"Observations declare observable {observable!r}, not {DELTA_O2_N2!r}.")
    ratio = _one({
        "boundary metadata": boundary.attrs.get(DELTA_O2_N2_ATTR_PREFIX + "reference_ratio"),
        "configuration": options.reference_ratio,
    }, "delta(O2/N2) reference ratios")
    if ratio is None:
        raise ValueError(
            "delta(O2/N2) needs the reference ratio R from the O2/N2 boundary product metadata "
            "or from configuration; it is never defaulted."
        )
    if options.reference_ratio is not None:
        ratio_source = _text(options.reference_ratio_source, "reference_ratio_source")
    else:
        ratio_source = _text(
            boundary.attrs.get(DELTA_O2_N2_ATTR_PREFIX + "reference_ratio_source"),
            "O2 boundary delta_o2_n2_reference_ratio_source",
        )
    reference_scale = _one({
        "boundary metadata": boundary.attrs.get(REFERENCE_SCALE_ATTR),
        "configuration": options.reference_scale,
    }, "delta(O2/N2) reference scales")
    if reference_scale is None:
        raise ValueError(
            "Declare the delta scale that the reference ratio realises (reference_scale or the O2 "
            f"boundary attribute {REFERENCE_SCALE_ATTR!r}) so it can be checked against the observations."
        )
    observation_scale = _one({
        **{f"observation attribute {name!r}": observations.attrs.get(name) for name in SCALE_ATTRS},
        **{f"{primary} attribute {name!r}": observations[primary].attrs.get(name) for name in SCALE_ATTRS},
        "configuration": options.observation_scale,
    }, "observation calibration scales")
    if observation_scale is None:
        raise ValueError(
            "delta(O2/N2) observations need their calibration scale from metadata or observation_scale; "
            "seek it from the data provider."
        )
    reference_scale = _text(reference_scale, "reference scale")
    observation_scale = _text(observation_scale, "observation scale")
    conversion = options.scale_conversion
    if observation_scale == reference_scale:
        ratio_attr = DELTA_O2_N2_ATTR_PREFIX + "reference_ratio"
        _one({
            "reference": ratio,
            "observation metadata": observations.attrs.get(ratio_attr),
            primary: observations[primary].attrs.get(ratio_attr),
        }, "delta(O2/N2) reference ratios")
        if conversion is not None:
            raise ValueError("scale_conversion was given, but the observation and reference scales match.")
    elif (
        conversion is None
        or conversion.source_scale != observation_scale
        or conversion.target_scale != reference_scale
    ):
        raise ValueError(
            f"Observation scale {observation_scale!r} differs from the reference-ratio scale "
            f"{reference_scale!r}; supply a DeltaScaleConversion between them."
        )
    declaration = DeltaO2N2Declaration(
        reference_ratio=_finite(ratio.item() if hasattr(ratio, "item") else ratio, "reference ratio"),
        reference_ratio_source=ratio_source,
        units=PER_MEG,
        n2_policy=f"{options.n2.label}: {options.n2.source}",
        scale=reference_scale,
    )
    composition = options.n2.reference_composition if isinstance(options.n2, N2MassBalance) else None
    return ResolvedDeltaO2N2(declaration, reference_scale, observation_scale, conversion, composition)


def convert_delta_observations(
    observations: xr.Dataset, resolved: ResolvedDeltaO2N2,
) -> xr.Dataset:
    """Return per-meg observation roles on the reference scale with declaration attributes.

    Args:
        observations: Observations with roles already named ``mf``, ``mf_error``,
            ``mf_repeatability`` and ``mf_variability``.
        resolved: Checked declaration and conversion.

    Returns:
        A shallow copy; converted roles are new arrays.
    """
    result = observations.copy(deep=False)
    conversion = resolved.conversion
    for name in ("mf", "mf_error", "mf_repeatability", "mf_variability"):
        if name not in result:
            continue
        units = result[name].attrs.get("units", result.mf.attrs.get("units"))
        if not is_per_meg_unit(units):
            raise ValueError(f"delta(O2/N2) {name} must be in per meg, not {units!r}.")
        value = result[name]
        if conversion is not None:
            value = value * conversion.slope + conversion.offset if name == "mf" else value * conversion.slope
        scales = {key: resolved.reference_scale for key in SCALE_ATTRS if key in result[name].attrs}
        result[name] = value.assign_attrs({**result[name].attrs, **scales, "units": PER_MEG})
    result["mf"].attrs.update(resolved.declaration.to_attrs())
    result.attrs.update(resolved.declaration.to_attrs())
    if conversion is not None:
        result.attrs.update({key: resolved.reference_scale for key in SCALE_ATTRS if key in result.attrs})
        result.attrs["delta_preparation_original_scale"] = conversion.source_scale
    return result


def _ppm(values: xr.DataArray, context: str) -> xr.DataArray:
    """Express mole fractions in ppm without Pint (per meg must not parse as 1e-6)."""
    units = _text(values.attrs.get("units"), f"{context} units")
    scale = mole_fraction_unit_scale(units, context=context) / 1e-6
    return (values.astype("float64") * scale).assign_attrs(units=AMOUNT_UNITS)


def _at_releases(
    series: xr.DataArray, release_times: xr.DataArray, context: str, bc_time_method: BoundaryTimeMethod,
) -> xr.DataArray:
    """Select parcels already mixed with the requested timing, indexed by release."""
    # A mixed series has no curtain cells left to lag. Applying an average
    # shift here would also double-lag a correctly prepared series.
    if series.attrs.get("bc_time_method", "release_time") != bc_time_method:
        raise ValueError(
            f"{context} must be prepared with bc_time_method={bc_time_method!r} to match O2. "
            "Supply a release-indexed series with the same boundary timing recorded in its attributes."
        )
    try:
        return _ppm(series, context).sel(time=release_times)
    except KeyError as exc:
        raise ValueError(f"{context} must cover every footprint release time exactly.") from exc


def _boundary_operands(
    boundary: xr.Dataset, footprint: xr.Dataset, *, species: str, mass_tolerance: float, bc_time_method: BoundaryTimeMethod,
) -> tuple[xr.Dataset, xr.DataArray, float]:
    """Return per-cell anomaly/mass operands, the mixed parcel (ppm) and the numerical centre."""
    from ._boundary import baseline_reference_sensitivities

    # Numerical centres cancel in the mixed parcel. Keep them near atmospheric
    # values without reading an arbitrary (possibly unused) curtain cell.
    centre = 0.21 if species == "o2" else 0.78
    operands = baseline_reference_sensitivities(
        boundary, footprint, species=species, reference=centre,
        reference_units="mol/mol", mass_tolerance=mass_tolerance,
        bc_time_method=bc_time_method,
    )
    scale = mole_fraction_unit_scale(operands.bc_reference.attrs["units"], context=f"{species} boundary") / 1e-6
    anomalies = {direction: operands[f"bc_anomaly_{direction}"] * scale for direction in "nesw"}
    reference = float(operands.bc_reference.values) * scale
    totals = [value.sum([dim for dim in value.dims if dim != "time"], skipna=False) for value in anomalies.values()]
    parcel = reference + sum(totals[1:], start=totals[0])
    result = xr.Dataset({
        **{f"anomaly_{direction}": value for direction, value in anomalies.items()},
        **{f"mass_{direction}": operands[f"bc_mass_{direction}"] for direction in "nesw"},
    })
    return result, parcel.assign_attrs(units=AMOUNT_UNITS), reference


def _positive_parcel(parcel: xr.DataArray, species: str) -> xr.DataArray:
    """Validate mixed amounts blockwise so Dask-backed parcels stay lazy."""
    def check(values: np.ndarray) -> np.ndarray:
        """Reject invalid denominators before evaluating the ratio or gains."""
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Mixed {species} mole fractions must be finite and positive.")
        return values

    return xr.apply_ufunc(check, parcel, dask="parallelized", output_dtypes=[parcel.dtype])


def delta_boundary(
    o2_boundary: xr.Dataset,
    footprint: xr.Dataset,
    *,
    n2: N2Policy,
    reference_ratio: float,
    mass_tolerance: float,
    bc_time_method: BoundaryTimeMethod,
) -> xr.Dataset:
    """Form boundary delta after mixing, with per-release gains, on native releases.

    O2 (and, for :class:`N2Curtain`, N2) curtains are mixed through the joint,
    mass-normalised particle endpoints at each native release. Delta is formed
    from the mixed parcel, then split over curtain cells to first order::

        bc_c = m_c delta_b + k_O (a_O,c - m_c (x_O2_b - c_O)) + k_N (a_N,c - m_c (x_N2_b - c_N))

    where ``m_c`` is the normalised particle mass, ``a_c = m_c (x_c - c)`` the
    centred amount anomaly and ``c`` a numerical centre. The cell terms sum
    exactly to ``delta_b``. Station and mass-balance N2 carry no directional
    information, so their N2 term is zero.

    Args:
        o2_boundary: O2 ``vmr_n/e/s/w`` curtains.
        footprint: Native site footprint with ``particle_locations_n/e/s/w``.
        n2: N2 policy.
        reference_ratio: O2/N2 reference ratio.
        mass_tolerance: Allowed absolute deviation of total mass from one.
        bc_time_method: ``"release_time"`` or ``"mean_age"`` for all boundary
            concentrations. Supplied mixed series must use the same method.

    Returns:
        Dataset on native releases with per-meg ``bc_n/e/s/w``, ``bc_mass_n/e/s/w``
        and ``delta_boundary``; ppm ``o2_boundary`` and ``n2_boundary``; and
        ``o2_per_meg_gain``/``n2_per_meg_gain`` in per meg per ppm.
    """
    o2_operands, o2_b, o2_centre = _boundary_operands(
        o2_boundary, footprint, species="o2", mass_tolerance=mass_tolerance, bc_time_method=bc_time_method,
    )
    n2_operands = None
    if isinstance(n2, N2Curtain):
        n2_operands, n2_b, n2_centre = _boundary_operands(
            n2.boundary, footprint, species="n2", mass_tolerance=mass_tolerance, bc_time_method=bc_time_method,
        )
    elif isinstance(n2, N2Station):
        n2_b = _at_releases(n2.series, footprint.time, "N2 station series", bc_time_method)
    else:
        co2 = _at_releases(n2.co2, footprint.time, "N2 mass-balance CO2", bc_time_method)
        composition = n2.reference_composition
        share = composition["n2"] / (1.0 - composition["o2"] - composition["co2"])
        n2_b = share * (1e6 - o2_b - co2)
    o2_b = _positive_parcel(o2_b, "O2")
    n2_b = _positive_parcel(n2_b, "N2")
    ratio = (o2_b / n2_b) / reference_ratio
    delta_b = 1e6 * (ratio - 1.0)
    k_o2 = 1e6 * ratio / o2_b
    k_n2 = -1e6 * ratio / n2_b
    result: dict[str, xr.DataArray] = {}
    for direction in "nesw":
        mass = o2_operands[f"mass_{direction}"]
        cell = mass * delta_b + k_o2 * (o2_operands[f"anomaly_{direction}"] - mass * (o2_b - o2_centre))
        if n2_operands is not None:
            cell = cell + k_n2 * (n2_operands[f"anomaly_{direction}"] - mass * (n2_b - n2_centre))
        result[f"bc_{direction}"] = cell.assign_attrs(units=PER_MEG)
        result[f"bc_mass_{direction}"] = mass.assign_attrs(units="1")
    result["delta_boundary"] = delta_b.assign_attrs(units=PER_MEG, bc_time_method=bc_time_method)
    result["o2_boundary"] = o2_b.assign_attrs(units=AMOUNT_UNITS, bc_time_method=bc_time_method)
    result["n2_boundary"] = n2_b.assign_attrs(units=AMOUNT_UNITS, bc_time_method=bc_time_method)
    result["o2_per_meg_gain"] = k_o2.assign_attrs(units=f"{PER_MEG} / {AMOUNT_UNITS}")
    result["n2_per_meg_gain"] = k_n2.assign_attrs(units=f"{PER_MEG} / {AMOUNT_UNITS}")
    return xr.Dataset(result)


def exact_delta(
    boundary: xr.Dataset, regional_o2: xr.DataArray, regional_n2: xr.DataArray, reference_ratio: float,
) -> xr.DataArray:
    """Calculate exact delta after adding regional amounts to the mixed parcel.

    Args:
        boundary: Mixed O₂ and N₂ mole fractions from ``delta_boundary``.
        regional_o2: Total regional O₂ response in ppm at each release.
        regional_n2: Total regional N₂ response in ppm at each release.
        reference_ratio: O₂/N₂ mole ratio defining the target scale.

    Returns:
        The combined prior response in per meg on the native releases.
    """
    o2 = boundary.o2_boundary + regional_o2
    n2 = _positive_parcel(boundary.n2_boundary + regional_n2, "N2")
    return (1e6 * ((o2 / n2) / reference_ratio - 1.0)).assign_attrs(units=PER_MEG)


def centered_delta_boundary(boundary: xr.Dataset, reference: float) -> xr.Dataset:
    """Return centered-v1 operands from absolute per-meg cell terms.

    ``bc_anomaly = bc - reference * mass``, so ``anomaly + reference * mass``
    restores the absolute terms.

    Args:
        boundary: Mixed boundary terms from ``delta_boundary``.
        reference: Finite centring value in per meg.

    Returns:
        Directional anomalies, masses and the scalar reference.
    """
    reference = _finite(reference, "Boundary reference")
    result = {
        f"bc_anomaly_{direction}": (boundary[f"bc_{direction}"] - reference * boundary[f"bc_mass_{direction}"])
        .assign_attrs(units=PER_MEG)
        for direction in "nesw"
    }
    result.update({f"bc_mass_{direction}": boundary[f"bc_mass_{direction}"] for direction in "nesw"})
    result["bc_reference"] = xr.DataArray(np.float64(reference), attrs={"units": PER_MEG})
    return xr.Dataset(result)


__all__ = [
    "AMOUNT_UNITS",
    "PER_MEG",
    "DeltaO2N2Preparation",
    "DeltaScaleConversion",
    "N2Curtain",
    "N2MassBalance",
    "N2Policy",
    "N2Station",
    "ResolvedDeltaO2N2",
    "centered_delta_boundary",
    "convert_delta_observations",
    "delta_boundary",
    "exact_delta",
    "resolve_delta_o2_n2",
]
