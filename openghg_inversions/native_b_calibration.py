"""Calibrate native prior covariance amplitudes against functional SD targets.

The native state is a grid of dimensionless flux scaling perturbations ``x``
for each source ``s``, with prior covariance

``B_s = D_s K_s D_s``,

where ``K_s`` is a unit-amplitude native covariance action supplied by the
caller (any :class:`~openghg_inversions.native_covariance.NativeCovarianceAction`
with a unit diagonal, for example a
:class:`~openghg_inversions.native_covariance.SeparableExponentialCovariance`
with ``sigma=1``, with or without class blocking) and ``D_s`` is diagonal,
holding the native grid-cell standard deviation of each cell.  With one
amplitude per source ``D_s = a_s I`` and ``B_s = a_s**2 K_s``, so the
calibrated amplitude is the ``sigma`` of the source's covariance.  With
amplitude classes, ``D_s`` holds ``a_{s,c}`` on the cells of class ``c``;
the targeted functionals must then see no correlation between amplitude
classes, as when ``K_s`` is blocked by the same classes.
The calibration never inspects how ``K_s`` is built; only the action is used,
so the kernel (separable or geodesic, blocked or class-mixed) is the caller's
choice.  Sources are independent, as in
:class:`~openghg_inversions.source_covariance.IndependentSourceCovariance`, so
a cross-source correlation (for example between GPP and TER) is not modelled.

A declared functional ``r`` (for example a country or regional mask multiplied
by cell area) and a source flux ``f_s`` define the native total-flux weights
``q_{s,r} = f_s * w_r``.  The implied prior standard deviation of that total is

``SD_{s,r} = sqrt(q_{s,r}^T B_s q_{s,r}) = sqrt(sum_{c,c'} a_{s,c} a_{s,c'} v_{s,r,c,c'})``,

with ``v_{s,r,c,c'} = (M_c q)^T K_s (M_{c'} q)`` and ``M_c`` the indicator of
amplitude class ``c``.  Each class costs one application of ``K_s``, so the
dense native covariance is never formed.  Per-class amplitudes are refused when
the cross terms ``c != c'`` do not vanish: ``SD**2`` is then quadratic in the
amplitudes and the same targets can be met by very different amplitudes.
Without cross terms ``SD**2`` is linear in the squared amplitudes, so targets
that separate the classes determine them uniquely.

Relative targets refer to the cancellation-stabilized scale
``max(abs(sum q), cancellation_floor * sum abs(q))``, so a mixed-sign total
that nearly cancels does not demand a near-zero SD.  ``cancellation_floor``
has no default because it changes the prior of mixed-sign sources such as
ocean: ``0`` gives the plain ``abs(sum q)`` scale.

Because ``SD`` is linear in a shared amplitude, calibration is simple:

* one amplitude per source, combining the log residuals
  ``log(achieved_sd / target_sd)`` of its targets in one of three ways
  (``statistic``, which has no default):

  - ``"minimax"`` makes the largest and smallest residual equal and opposite,
    so it minimises the worst region's miss; it is the most sensitive to an
    outlying region and never lets one drift far from its target;
  - ``"geometric-mean"`` makes the mean residual zero, the least-squares fit
    in log SD;
  - ``"median"`` makes the median residual zero, so it ignores how far the
    outlying regions are; for a shared relative target it equals the
    ``target / median(unit relative SD)`` rule of
    :func:`~openghg_inversions.basis.prior_uncertainty.calibrate_basis_prior_stdev`
    and the verification-games prototype.

  All three are exact for one target;
* one amplitude per source and amplitude class: a bounded least-squares fit
  in log SD, which requires the targeted functionals to identify every class.
  A class that the targets push towards zero stops at a floor and is
  reported.

Every target is classified as ``met`` or ``unmet`` against ``target_rtol``,
or ``at_bound`` when it depends on a class driven towards zero.  Two kinds of
target cannot be met by any amplitude.  They are left out of the fit, so that
the other targets of the source are still met, and each kind raises one
warning:

* ``no_flux``: a target on a functional whose SD is zero for any amplitude,
  because the source has no weighted flux there;
* ``zero_reference``: a relative target on a functional whose target scale is
  zero although the source has flux there.  This happens only with
  ``cancellation_floor=0`` and a signed total of exactly zero; use a positive
  floor or an absolute target.

A relative target on a functional without weighted flux asks for zero SD and
is met; it is reported ``zero``.

Each source fit (``fit_status``) is judged by its worst declared target: it is
``met`` only when every targeted region is within ``target_rtol``.  It is
``unmet`` or ``at_bound`` when a fitted region fails, otherwise ``no_flux`` or
``zero_reference`` when a declared target cannot be met, so an impossible
target never gives a passing fit.  ``strict`` raises on any of these.  The
worst absolute log residual covers every declared target (it is infinite for
an impossible one); the RMS log residual beside it covers the fitted targets.

Every combination of the flux's remaining dimensions (for example ``time``) is
calibrated independently, so per-month calibration is the default.  Amplitudes
record the slice they were calibrated for, as a dimension or as a scalar
coordinate named in ``slice_coords``, and :func:`evaluate_native_b_amplitudes`
refuses to apply them to another slice unless ``allow_broadcast=True`` (for
example to evaluate one month's amplitudes, scaled by a factor, on every
month).  Other scalar coordinates of the flux, such as an inlet height, are
not calibration provenance.

Inputs are densified and loaded into memory once at entry, so a Dask-backed
or sparse flux or mask is computed once rather than once per kernel
application.

Native amplitudes calibrated here define ``B`` before any coherent reduction.
A retained-prior recalibration applied afterwards to the same sources would
calibrate their uncertainty twice; use one or the other for a source.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
import scipy.optimize

from openghg_inversions.array_ops import to_dense
from openghg_inversions.native_covariance import NativeCovarianceAction

__all__ = [
    "NativeBAmplitudeCalibration",
    "calibrate_native_b_amplitudes",
    "evaluate_native_b_amplitudes",
]

AmplitudeStatistic = Literal["minimax", "geometric-mean", "median"]
AMPLITUDE_STATISTICS = ("minimax", "geometric-mean", "median")

STATUS_MET = "met"
STATUS_UNMET = "unmet"
STATUS_AT_BOUND = "at_bound"
STATUS_DIAGNOSTIC = "diagnostic"
STATUS_ZERO = "zero"
STATUS_NO_FLUX = "no_flux"
STATUS_ZERO_REFERENCE = "zero_reference"
IMPOSSIBLE_STATUSES = (STATUS_NO_FLUX, STATUS_ZERO_REFERENCE)
TOTAL_OK = "ok"
TOTAL_CANCELLATION = "cancellation"
TOTAL_ZERO = "zero"

# Per-class amplitudes may not fall below this fraction of the common
# single-amplitude solution that starts the fit.
CLASS_AMPLITUDE_FLOOR = 1.0e-6
# A per-class amplitude below this fraction of the common solution has been
# driven towards zero by the targets and is reported as ``at_bound``.  It is
# well above the floor because the bounded solver stops short of the bound.
CLASS_AT_BOUND_FRACTION = 1.0e-3
# Internal second class dimension of the class matrix of unit variances.
CLASS_PAIR_DIM = "_class_pair"
# Cross-class unit variances below this fraction of the geometric mean of the
# two classes' own unit variances are treated as zero (a blocked kernel gives
# exact zeros).
CROSS_CLASS_TOLERANCE = 1.0e-10


@dataclass(frozen=True)
class NativeBAmplitudeCalibration:
    """Calibrated native grid-cell standard deviations and their diagnostics.

    Attributes:
        amplitudes: Native grid-cell standard deviations with dimensions
            ``(source, *slice_dims)``, plus the class dimension when amplitudes
            were calibrated per amplitude class.  A class absent from a
            source's labels has a missing amplitude; a class at the floor has
            the floor value.  Scalar slice coordinates of the flux, such as the
            ``time`` left by ``flux.isel(time=0)``, are kept as scalar
            coordinates.
        diagnostics: Dataset over ``(source, functional, *slice_dims)`` with
            signed and absolute totals, the target scale and ``total_status``,
            unit-amplitude SDs, requested and achieved SDs, their ratio and log
            residual, the per-functional ``status`` and the per-source
            ``fit_status`` with its worst and RMS log residuals.  A relative
            target on a zero target scale is recorded as a requested SD of
            zero.  ``to_dataframe()`` gives a table.
        calibration_slices: Labels of every slice dimension that was
            calibrated, in order, and the one label of every scalar slice
            coordinate.  ``amplitudes`` carries the same labels.
        class_at_bound: Boolean ``(source, *slice_dims, class)`` mask of
            per-class amplitudes at the floor, or ``None`` for one amplitude
            per source.
        statistic: Statistic combining several targets of one source.
        cancellation_floor: Cancellation floor of the target scale.
        per_class: Whether amplitudes were calibrated per amplitude class.
    """

    amplitudes: xr.DataArray
    diagnostics: xr.Dataset
    calibration_slices: Mapping[str, tuple[object, ...]]
    class_at_bound: xr.DataArray | None
    statistic: str
    cancellation_floor: float
    per_class: bool


CovarianceInput = NativeCovarianceAction | Mapping[str, NativeCovarianceAction]
"""One unit-amplitude covariance action for every source, or one per source."""


def calibrate_native_b_amplitudes(
    flux: xr.DataArray,
    functional_weights: xr.DataArray,
    *,
    covariance: CovarianceInput,
    statistic: AmplitudeStatistic,
    cancellation_floor: float,
    target_relative_sd: xr.DataArray | float | None = None,
    target_sd: xr.DataArray | float | None = None,
    amplitude_classes: xr.DataArray | None = None,
    target_rtol: float = 0.05,
    strict: bool = False,
    source_dim: str = "source",
    functional_dim: str = "functional",
    class_dim: str = "class",
    slice_coords: Sequence[str] = ("time",),
) -> NativeBAmplitudeCalibration:
    """Calibrate native ``B`` amplitudes so functional SDs match targets.

    Each source, and each combination of the flux's remaining dimensions, is
    calibrated independently.  Functionals with a missing target are reported
    as diagnostics only.  Relative targets are converted to absolute SD
    targets with the cancellation-stabilized scale described in the module
    docstring.  Functionals with no weighted flux or zero unit variance cannot
    carry a target.

    With several targets per source the statistic decides which regions miss
    their targets (see the module docstring): ``"minimax"`` bounds the worst
    region, ``"geometric-mean"`` is the least-squares fit in log SD and
    ``"median"`` ignores how far outlying regions are.  None can meet
    inconsistent targets: such targets, and the fit, are reported ``unmet``.

    Args:
        flux: Native flux with the source and native grid dimensions.  Any
            other dimension (for example ``time``) is a slice dimension and is
            calibrated independently.  Scalar coordinates named in
            ``slice_coords``, such as the ``time`` left by
            ``flux.isel(time=0)``, label the calibrated slice.
        functional_weights: Functional weights, such as region masks times
            cell area, with the functional and native grid dimensions.  An
            optional source dimension gives per-source weights.
        covariance: Unit-amplitude native covariance action ``K``, shared by
            every source, or a mapping from source label to each source's
            action (extra labels are ignored, so
            ``IndependentSourceCovariance.source_covariances`` of a unit-sigma
            composite can be passed).  The action defines the correlation
            structure, including its correlation length, distance and any
            class blocking; the calibration only applies it.  It must have a
            unit diagonal so that amplitudes are grid-cell SDs; an action
            exposing ``sigma`` must have ``sigma == 1``.
        statistic: ``"minimax"``, ``"geometric-mean"`` or ``"median"``,
            combining several targets into one amplitude per source.  It is
            required because it changes the prior whenever a source has more
            than one target.
        cancellation_floor: Fraction of the absolute weighted total below
            which a signed total is treated as cancelling, between zero and
            one.  It is required because it changes the target of every
            mixed-sign total; ``0`` uses the plain ``abs(sum q)`` scale.
        target_relative_sd: Requested SD relative to the target scale, a
            scalar or labelled array broadcastable over source, functional and
            slice dimensions.  Missing values are diagnostic-only functionals.
        target_sd: Requested absolute SD in the units of ``flux *
            functional_weights`` summed over the grid.  Supply exactly one of
            ``target_relative_sd`` and ``target_sd``.
        amplitude_classes: Optional native class labels, with an optional
            source dimension, giving one amplitude per source and class.  The
            functionals used in the fit must see no correlation between these
            classes in ``covariance``, as when it is blocked by the same
            classes; diagnostic-only functionals may span correlated classes,
            and their SDs include the cross-class terms.  Only the
            geometric-mean statistic applies.
        target_rtol: Relative tolerance on achieved over target SD.  It
            applies to each region's ``status``, and a source fit
            (``fit_status``) is ``met`` only when every targeted region is
            within it.
        strict: Raise if any source fit is not ``met``: ``unmet``,
            ``at_bound``, ``no_flux`` or ``zero_reference``.
        source_dim: Source dimension name.
        functional_dim: Functional dimension name.
        class_dim: Name of the class dimension of per-class amplitudes.
        slice_coords: Names of scalar flux coordinates, such as the ``time``
            left by ``flux.isel(time=0)``, that label the calibrated slice.
            Other scalar coordinates are ignored.

    Returns:
        Amplitudes, slice provenance and achieved-versus-target diagnostics.

    Raises:
        ValueError: If inputs are misaligned or non-finite, the covariance
            does not have unit amplitude, the targets are ambiguous or
            invalid, a source has no usable target, per-class amplitudes are
            not identified or the fitted functionals see correlation between
            classes, or ``strict`` and a source fit is not met.
    """
    if (target_relative_sd is None) == (target_sd is None):
        raise ValueError("Supply exactly one of target_relative_sd and target_sd")
    if statistic not in AMPLITUDE_STATISTICS:
        raise ValueError(f"statistic must be one of {AMPLITUDE_STATISTICS}")
    per_class = amplitude_classes is not None
    if per_class and statistic != "geometric-mean":
        raise ValueError("amplitude_classes support only statistic='geometric-mean'")
    _check_tolerances(cancellation_floor, target_rtol)
    components = _unit_components(
        flux,
        functional_weights,
        covariance=covariance,
        amplitude_classes=amplitude_classes,
        source_dim=source_dim,
        functional_dim=functional_dim,
        class_dim=class_dim,
        cancellation_floor=cancellation_floor,
    )
    targets = _absolute_targets(components, target_relative_sd=target_relative_sd, target_sd=target_sd)
    totals = components["native_signed_total"]
    unit_variance = components["unit_class_variance"]
    # A target is fitted where some amplitude gives its functional a positive
    # SD.  With per-class amplitudes that is judged per class: correlated
    # classes can cancel at equal amplitudes but not at others.
    fitted = (targets > 0.0) & _responsive(unit_variance, per_class=per_class, class_dim=class_dim)
    if per_class:
        _require_uncorrelated_classes(unit_variance.where(fitted), class_dim=class_dim)
    slice_dims = [str(dim) for dim in totals.dims if dim not in (source_dim, functional_dim)]
    scalar_slices = _scalar_coords(flux, include=slice_coords)
    class_values = unit_variance[class_dim].values
    amplitude_dims = [source_dim, *slice_dims] + ([class_dim] if per_class else [])
    amplitudes = xr.DataArray(
        np.full([unit_variance.sizes[dim] for dim in amplitude_dims], np.nan),
        dims=amplitude_dims,
        coords={**{dim: unit_variance[dim] for dim in amplitude_dims}, **scalar_slices},
        name="native_grid_cell_stdev",
    )
    at_bound = xr.zeros_like(components["class_present"]) if per_class else None

    for index in _slice_indices(totals, [source_dim, *slice_dims]):
        variance = unit_variance.isel(index).transpose(functional_dim, class_dim, CLASS_PAIR_DIM).values
        target = targets.isel(index).transpose(functional_dim).values
        present = components["class_present"].isel(index).transpose(class_dim).values
        total_variance = variance.sum(axis=(1, 2))
        usable = fitted.isel(index).transpose(functional_dim).values
        where = ", ".join(f"{dim}={totals[dim].values[i]}" for dim, i in index.items())
        if not usable.any():
            raise ValueError(f"No usable target functional for {where}")
        if per_class and at_bound is not None:
            values, bound = _per_class_amplitudes(
                variance[usable][:, present][:, :, present], target[usable], where=where
            )
            class_amplitudes = np.full(class_values.size, np.nan)
            class_amplitudes[present] = values
            class_bound = np.zeros(class_values.size, dtype=bool)
            class_bound[present] = bound
            amplitudes[index] = class_amplitudes
            at_bound[index] = class_bound
        else:
            ratio = np.sqrt(total_variance[usable]) / target[usable]
            if statistic == "median":
                # Median of the ratios themselves (not their logs), as in the
                # prototype rule; the two differ only for an even count.
                amplitudes[index] = float(1.0 / np.median(ratio))
            else:
                log_ratio = np.log(ratio)
                if statistic == "minimax":
                    centre = 0.5 * (log_ratio.max() + log_ratio.min())
                else:
                    centre = np.mean(log_ratio)
                amplitudes[index] = float(np.exp(-centre))

    diagnostics = _diagnostics(
        components,
        amplitudes,
        targets=targets,
        class_at_bound=at_bound,
        per_class=per_class,
        target_rtol=target_rtol,
        functional_dim=functional_dim,
        class_dim=class_dim,
    )
    _warn_if_impossible(diagnostics)
    if strict:
        _raise_if_not_met(diagnostics)
    return NativeBAmplitudeCalibration(
        amplitudes=amplitudes,
        diagnostics=diagnostics,
        calibration_slices={
            **{dim: tuple(totals[dim].values) for dim in slice_dims},
            **{name: (coord.values[()],) for name, coord in scalar_slices.items()},
        },
        class_at_bound=None if at_bound is None else at_bound.astype(bool),
        statistic=statistic,
        cancellation_floor=float(cancellation_floor),
        per_class=per_class,
    )


def evaluate_native_b_amplitudes(
    flux: xr.DataArray,
    functional_weights: xr.DataArray,
    amplitudes: xr.DataArray,
    *,
    covariance: CovarianceInput,
    cancellation_floor: float,
    target_relative_sd: xr.DataArray | float | None = None,
    target_sd: xr.DataArray | float | None = None,
    allow_broadcast: bool = False,
    amplitude_classes: xr.DataArray | None = None,
    target_rtol: float = 0.05,
    source_dim: str = "source",
    functional_dim: str = "functional",
    class_dim: str = "class",
    slice_coords: Sequence[str] = ("time",),
) -> xr.Dataset:
    """Report the functional SDs implied by supplied native amplitudes.

    This is the diagnostic half of :func:`calibrate_native_b_amplitudes`.  It
    also shows what a frozen policy implies, for example one month's
    amplitudes, scaled by a factor, applied to every month::

        january = calibrate_native_b_amplitudes(flux.sel(time=["2021-01"]), ...)
        frozen = january.amplitudes.isel(time=0) * factor
        evaluate_native_b_amplitudes(flux, weights, frozen, allow_broadcast=True, ...)

    Amplitudes calibrated for one slice must not silently stand in for
    another.  Slice labels are compared whether they are dimensions or scalar
    coordinates of ``flux`` and ``amplitudes``.  Applying amplitudes to a
    different slice, to several slices, or to a flux without the slice label
    they record requires ``allow_broadcast=True``.  Unlabelled amplitudes may
    be evaluated on one slice only.  Targets are optional here and only
    fill the requested, ratio and status columns.

    Args:
        flux: Native flux, as in :func:`calibrate_native_b_amplitudes`.
        functional_weights: Functional weights, as in
            :func:`calibrate_native_b_amplitudes`.
        amplitudes: Positive native grid-cell standard deviations over the
            source dimension, optionally with slice and class dimensions.
        covariance: Unit-amplitude covariance action(s), as in
            :func:`calibrate_native_b_amplitudes`.
        cancellation_floor: As in :func:`calibrate_native_b_amplitudes`.
        target_relative_sd: Optional relative SD references.
        target_sd: Optional absolute SD references.
        allow_broadcast: Permit amplitudes from one slice to be applied to
            other slices.
        amplitude_classes: Native class labels of per-class amplitudes.
        target_rtol: As in :func:`calibrate_native_b_amplitudes`.
        source_dim: Source dimension name.
        functional_dim: Functional dimension name.
        class_dim: Class dimension name of per-class amplitudes.
        slice_coords: As in :func:`calibrate_native_b_amplitudes`; scalar
            coordinates of ``flux`` or ``amplitudes`` not named here are not
            compared.

    Returns:
        Diagnostics dataset with the layout described in
        :class:`NativeBAmplitudeCalibration`.

    Raises:
        ValueError: If inputs are misaligned, amplitudes would be broadcast
            across slices without ``allow_broadcast``, amplitudes are
            missing, non-positive, or non-finite for a source or class in use.
    """
    if target_relative_sd is not None and target_sd is not None:
        raise ValueError("Supply at most one of target_relative_sd and target_sd")
    _check_tolerances(cancellation_floor, target_rtol)
    if source_dim not in amplitudes.dims:
        raise ValueError(f"amplitudes must have the {source_dim!r} dimension")
    if class_dim in amplitudes.dims and amplitude_classes is None:
        raise ValueError("per-class amplitudes require amplitude_classes")
    components = _unit_components(
        flux,
        functional_weights,
        covariance=covariance,
        amplitude_classes=amplitude_classes,
        source_dim=source_dim,
        functional_dim=functional_dim,
        class_dim=class_dim,
        cancellation_floor=cancellation_floor,
    )
    if target_relative_sd is None and target_sd is None:
        targets = xr.full_like(components["native_signed_total"], np.nan)
    else:
        targets = _absolute_targets(components, target_relative_sd=target_relative_sd, target_sd=target_sd)
    in_use = components["class_present"]
    slice_dims = [dim for dim in in_use.dims if dim not in (source_dim, class_dim)]
    flux_labels = {
        name: coord.values[()] for name, coord in _scalar_coords(flux, include=slice_coords).items()
    }
    amplitudes = _checked_slice_provenance(
        amplitudes,
        in_use,
        slice_dims,
        flux_labels,
        source_dim=source_dim,
        class_dim=class_dim,
        slice_coords=slice_coords,
        allow_broadcast=allow_broadcast,
    )
    # A per-source amplitude broadcast over classes gives the same SD, so one
    # per-class layout serves both cases.  Supplied amplitudes give one SD,
    # cross-class terms included, so correlated classes are allowed here.
    per_class = class_dim in amplitudes.dims
    amplitudes = _labelled_on(amplitudes, in_use, name="amplitudes")
    values = np.asarray(amplitudes.where(in_use, 1.0).values, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("amplitudes must be positive and finite for every source, slice and class in use")
    diagnostics = _diagnostics(
        components,
        amplitudes,
        targets=targets,
        class_at_bound=None,
        per_class=per_class,
        target_rtol=target_rtol,
        functional_dim=functional_dim,
        class_dim=class_dim,
    )
    _warn_if_impossible(diagnostics)
    return diagnostics


def _same_label(first: object, second: object) -> bool:
    """Return whether two scalar coordinate labels are equal.

    Labels are compared as one-element pandas indexes, so a NumPy
    ``datetime64`` and a pandas ``Timestamp`` of the same instant match.
    """
    try:
        return bool(pd.Index([first]).equals(pd.Index([second])))
    except (TypeError, ValueError):
        return False


def _check_tolerances(cancellation_floor: float, target_rtol: float) -> None:
    """Validate the cancellation floor and target tolerance."""
    if not np.isfinite(cancellation_floor) or not 0.0 <= cancellation_floor <= 1.0:
        raise ValueError("cancellation_floor must lie between zero and one")
    if not np.isfinite(target_rtol) or target_rtol <= 0.0:
        raise ValueError("target_rtol must be positive and finite")


def _source_actions(
    covariance: CovarianceInput, sources: Sequence[Hashable], source_dim: str
) -> tuple[dict[Hashable, NativeCovarianceAction], tuple[str, ...]]:
    """Return each source's covariance action and their shared native dimensions.

    Raises:
        ValueError: If a source has no action, the actions disagree on their
            native dimensions, or an action exposes a ``sigma`` other than one.
    """
    if isinstance(covariance, Mapping):
        missing = [str(source) for source in sources if str(source) not in covariance]
        if missing:
            raise ValueError(f"covariance has no action for {source_dim} {missing}")
        actions = {source: covariance[str(source)] for source in sources}
    else:
        actions = {source: covariance for source in sources}
    native_dims = {tuple(map(str, action.native_dims)) for action in actions.values()}
    if len(native_dims) != 1:
        raise ValueError(f"covariance actions must share native dimensions, got {sorted(native_dims)}")
    for source, action in actions.items():
        sigma = getattr(action, "sigma", None)
        if sigma is not None and not np.isclose(float(sigma), 1.0, rtol=1.0e-12, atol=0.0):
            raise ValueError(
                f"covariance for {source_dim} {source!r} must have unit amplitude (sigma=1), got {sigma}; "
                "the calibrated amplitudes take the place of sigma"
            )
    return actions, native_dims.pop()


def _unit_components(
    flux: xr.DataArray,
    functional_weights: xr.DataArray,
    *,
    covariance: CovarianceInput,
    amplitude_classes: xr.DataArray | None,
    source_dim: str,
    functional_dim: str,
    class_dim: str,
    cancellation_floor: float,
) -> xr.Dataset:
    """Return totals and unit-amplitude class variances of every functional.

    Args:
        flux: Native flux over source, grid and slice dimensions.
        functional_weights: Functional weights over functional and grid
            dimensions, optionally per source.
        covariance: Unit-amplitude covariance action(s).
        amplitude_classes: Optional amplitude class labels, optionally per
            source.
        source_dim: Source dimension name.
        functional_dim: Functional dimension name.
        class_dim: Class dimension name.
        cancellation_floor: Fraction of the absolute total below which the
            signed total is treated as cancelling.

    Returns:
        A dataset with ``native_signed_total``, ``native_absolute_total``,
        ``target_scale`` and ``total_status`` over ``(source, functional,
        *slice)``; ``unit_class_variance``, the class matrix
        ``(M_c q)^T K (M_c' q)`` over two added dimensions ``class`` and
        ``CLASS_PAIR_DIM``; and the Boolean ``class_present`` over
        ``(source, *slice, class)``.  Without amplitude classes there is one
        class covering the grid.

    Notes:
        Work is done one slice and one class at a time, with one covariance
        application per source, class and slice; peak memory is a few arrays
        of ``n_source * n_functional * n_lat * n_lon`` values.
    """
    for name, array in (("flux", flux), ("functional_weights", functional_weights)):
        if not isinstance(array, xr.DataArray):
            raise ValueError(f"{name} must be an xarray.DataArray")
    if source_dim not in flux.dims:
        raise ValueError(f"flux is missing dimension {source_dim!r}")
    actions, native_dims = _source_actions(covariance, list(flux.indexes[source_dim]), source_dim)
    for name, array, required in (
        ("flux", flux, native_dims),
        ("functional_weights", functional_weights, (functional_dim, *native_dims)),
    ):
        missing = [dim for dim in required if dim not in array.dims]
        if missing:
            raise ValueError(f"{name} is missing dimensions {missing}")
    if functional_dim in flux.dims:
        raise ValueError(f"flux must not have the functional dimension {functional_dim!r}")
    extra = set(functional_weights.dims) - set(flux.dims) - {functional_dim}
    if extra:
        raise ValueError(f"functional_weights has unexpected dimensions {sorted(map(str, extra))}")
    # Load once: every class and slice applies the covariance to these arrays,
    # and a lazy graph would be recomputed for each application.
    # Sparse payloads (eager or in Dask chunks) are densified first, because
    # covariance actions convert their right-hand sides to NumPy.
    flux = to_dense(flux.astype(float)).compute()
    functional_weights = to_dense(functional_weights.astype(float)).compute()
    if amplitude_classes is not None:
        amplitude_classes = to_dense(amplitude_classes).compute()
    try:
        flux, functional_weights = xr.align(flux, functional_weights, join="exact")
    except ValueError as error:
        raise ValueError("flux and functional_weights coordinates must align exactly") from error
    for name, array in (("flux", flux), ("functional_weights", functional_weights)):
        if not bool(np.isfinite(array).all()):
            raise ValueError(f"{name} must be finite")

    slice_dims = [dim for dim in flux.dims if dim not in (source_dim, *native_dims)]
    if amplitude_classes is None:
        labels = xr.zeros_like(flux.isel({dim: 0 for dim in slice_dims}, drop=True), dtype=int)
        class_values = np.array([0])
    else:
        allowed = ({*native_dims}, {source_dim, *native_dims})
        if set(amplitude_classes.dims) not in allowed:
            raise ValueError(
                f"amplitude_classes must have dimensions {native_dims} and optionally {source_dim!r}"
            )
        try:
            labels = xr.align(amplitude_classes, flux, join="exact")[0]
        except ValueError as error:
            raise ValueError("amplitude_classes coordinates must align with flux exactly") from error
        if bool(labels.isnull().any()):
            raise ValueError("amplitude_classes must assign every native cell to a class")
        class_values = np.unique(np.asarray(labels.values).reshape(-1))

    def apply(rhs: xr.DataArray) -> xr.DataArray:
        return xr.concat(
            [action.apply(rhs.sel({source_dim: [source]})) for source, action in actions.items()],
            dim=source_dim,
        )

    totals = []
    absolute = []
    variances = []
    for index in _slice_indices(flux, slice_dims):
        weights = flux.isel(index) * functional_weights.isel(
            {dim: i for dim, i in index.items() if dim in functional_weights.dims}
        )
        totals.append(weights.sum(native_dims))
        absolute.append(abs(weights).sum(native_dims))
        rows = []
        for value in class_values:
            applied = apply(weights.where(labels == value, 0.0))
            product = weights * applied
            rows.append(
                xr.concat(
                    [product.where(labels == other, 0.0).sum(native_dims) for other in class_values],
                    dim=CLASS_PAIR_DIM,
                )
            )
        variances.append(xr.concat(rows, dim=class_dim))
    class_coords = {class_dim: class_values, CLASS_PAIR_DIM: class_values}
    order = (source_dim, functional_dim, *slice_dims)
    total = _restack(totals, flux, slice_dims).transpose(*order)
    absolute_total = _restack(absolute, flux, slice_dims).transpose(*order)
    variance = (
        _restack(variances, flux, slice_dims)
        .assign_coords(class_coords)
        .transpose(*order, class_dim, CLASS_PAIR_DIM)
    )
    tolerance = 1.0e-12 * float(np.abs(variance).max())
    diagonal = np.diagonal(variance.values, axis1=-2, axis2=-1)
    if np.any(diagonal < -tolerance) or bool((variance.sum([class_dim, CLASS_PAIR_DIM]) < -tolerance).any()):
        raise ValueError("native B produced a materially negative functional variance")
    present = xr.concat([(labels == value).any(native_dims) for value in class_values], dim=class_dim)
    present = present.assign_coords({class_dim: class_values}).broadcast_like(
        total.isel({functional_dim: 0}, drop=True)
    )
    floor = cancellation_floor * absolute_total
    total_status = xr.where(
        absolute_total <= 0.0,
        TOTAL_ZERO,
        xr.where(abs(total) <= floor, TOTAL_CANCELLATION, TOTAL_OK),
    )
    return xr.Dataset(
        {
            "native_signed_total": total,
            "native_absolute_total": absolute_total,
            "target_scale": xr.where(abs(total) > floor, abs(total), floor),
            "total_status": total_status.astype(str),
            "unit_class_variance": variance,
            "class_present": present.transpose(source_dim, *slice_dims, class_dim),
        }
    )


def _slice_indices(array: xr.DataArray, dims: Sequence[Hashable]) -> list[dict[Hashable, int]]:
    """Return positional index dictionaries over every combination of ``dims``."""
    return [
        dict(zip(dims, combination, strict=True))
        for combination in itertools.product(*(range(array.sizes[dim]) for dim in dims))
    ]


def _scalar_coords(
    array: xr.DataArray, *, include: Sequence[Hashable] | None = None
) -> dict[str, xr.Variable]:
    """Return the scalar coordinates of ``array``, such as a selected ``time``.

    With ``include``, only scalar coordinates with those names are returned.
    """
    return {
        str(name): coord.variable
        for name, coord in array.coords.items()
        if coord.ndim == 0 and (include is None or name in include)
    }


def _restack(pieces: list[xr.DataArray], flux: xr.DataArray, slice_dims: Sequence[Hashable]) -> xr.DataArray:
    """Reassemble per-slice results, in slice order, along the slice dimensions.

    The scalar slice coordinates left by positional selection are dropped
    first, so that slice dimensions of any size, including one, are rebuilt
    from ``flux``'s own coordinates.  ``flux``'s own scalar coordinates are
    kept, as they are when there is no slice dimension.
    """
    if not slice_dims:
        return pieces[0]
    stacked = xr.concat([piece.reset_coords(drop=True) for piece in pieces], dim="_slice")
    index = np.arange(stacked.sizes["_slice"]).reshape(tuple(flux.sizes[dim] for dim in slice_dims))
    result = stacked.isel(_slice=xr.DataArray(index, dims=list(slice_dims)))
    return result.assign_coords({dim: flux[dim].values for dim in slice_dims}).assign_coords(
        _scalar_coords(flux)
    )


def _absolute_targets(
    components: xr.Dataset,
    *,
    target_relative_sd: xr.DataArray | float | None,
    target_sd: xr.DataArray | float | None,
) -> xr.DataArray:
    """Broadcast targets to the functional layout as absolute SDs.

    Relative targets become ``relative * target_scale``, which is zero where
    the target scale is zero: such a target asks for zero SD.
    """
    totals = components["native_signed_total"]
    supplied = target_relative_sd if target_sd is None else target_sd
    if supplied is None:
        raise ValueError("Supply target_relative_sd or target_sd")
    requested = _labelled_on(supplied, totals, name="targets")
    finite = requested.values[np.isfinite(requested.values)]
    if np.any(finite <= 0.0):
        raise ValueError("targets must be positive where supplied")
    if target_sd is not None:
        return requested
    return requested * components["target_scale"]


def _labelled_on(
    value: xr.DataArray | float, layout: xr.DataArray, *, name: str, missing: float = np.nan
) -> xr.DataArray:
    """Select labelled ``value`` onto ``layout`` and broadcast it.

    Every dimension of ``value`` must be a labelled dimension of ``layout``.
    Labels absent from ``value`` are filled with ``missing``; labels absent
    from ``layout`` raise, so a misspelt source or functional is not ignored.
    """
    array = value if isinstance(value, xr.DataArray) else xr.DataArray(value)
    for dim in array.dims:
        if dim not in layout.dims or dim not in array.indexes:
            raise ValueError(f"{name} dimension {dim!r} must be a labelled dimension of {list(layout.dims)}")
        unknown = set(array[dim].values.tolist()) - set(layout[dim].values.tolist())
        if unknown:
            raise ValueError(f"{name} has unknown {dim!r} labels {sorted(map(str, unknown))}")
    selected = array.astype(float).reindex(
        {dim: layout[dim].values for dim in array.dims}, fill_value=missing
    )
    return selected.reset_coords(drop=True).broadcast_like(layout)


def _checked_slice_provenance(
    amplitudes: xr.DataArray,
    layout: xr.DataArray,
    slice_dims: Sequence[Hashable],
    flux_labels: Mapping[str, object],
    *,
    source_dim: str,
    class_dim: str,
    slice_coords: Sequence[str],
    allow_broadcast: bool,
) -> xr.DataArray:
    """Refuse to apply one slice's amplitudes to other slices unless allowed.

    Args:
        amplitudes: Supplied amplitudes, possibly varying over slice
            dimensions or with scalar slice labels recording their slice.
        layout: Array carrying the flux slice dimensions.
        slice_dims: Slice dimensions of the flux.
        flux_labels: Scalar coordinates of the flux.
        source_dim: Source dimension name.
        class_dim: Class dimension name.
        slice_coords: Scalar coordinate names that record a slice.
        allow_broadcast: Permit broadcasting across slices.

    Returns:
        ``amplitudes`` selected at the flux's scalar slice labels and without
        scalar coordinates.
    """
    amplitude_slices = [dim for dim in amplitudes.dims if dim not in (source_dim, class_dim)]
    recorded = {
        name: coord.values[()] for name, coord in _scalar_coords(amplitudes, include=slice_coords).items()
    }

    def refuse(origin: str, used: str) -> None:
        if not allow_broadcast:
            raise ValueError(
                f"amplitudes from {origin} would be applied to {used}; "
                "pass allow_broadcast=True to evaluate a frozen-slice policy"
            )

    for dim in amplitude_slices:
        if dim in slice_dims:
            missing = layout.indexes[dim].difference(amplitudes.indexes[dim])
            if len(missing):
                raise ValueError(f"amplitudes have no {dim!r} slice for {list(map(str, missing))}")
            # Each requested slice uses its own amplitudes; others are unused.
            amplitudes = amplitudes.sel({dim: layout.indexes[dim]})
        elif str(dim) in flux_labels:
            label = flux_labels[str(dim)]
            if not any(_same_label(label, value) for value in amplitudes[dim].values):
                raise ValueError(f"amplitudes have no {dim!r} slice for {label}")
            amplitudes = amplitudes.sel({dim: label})
        else:
            raise ValueError(
                f"amplitudes vary over {dim!r} but the flux has no {dim!r} label; select a slice"
            )

    for name, origin in recorded.items():
        if name in amplitude_slices:
            continue
        if name in slice_dims:
            labels = layout.indexes[name]
            if len(labels) != 1 or not _same_label(labels[0], origin):
                refuse(f"{name}={origin}", f"{name} {list(map(str, labels))}")
        elif name in flux_labels:
            if not _same_label(flux_labels[name], origin):
                refuse(f"{name}={origin}", f"{name}={flux_labels[name]}")
        else:
            refuse(f"{name}={origin}", f"a flux without a {name!r} label")

    for dim in slice_dims:
        if dim not in amplitude_slices and str(dim) not in recorded and layout.sizes[dim] > 1:
            refuse("an unrecorded slice", f"{dim} {list(map(str, layout.indexes[dim]))}")
    return amplitudes.reset_coords(drop=True)


def _per_class_amplitudes(
    variance: np.ndarray, target: np.ndarray, *, where: str
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-class amplitudes by bounded least squares in log SD.

    The squared SD of target ``r`` is ``a^T V_r a`` for the class amplitudes
    ``a``; ``V_r`` is diagonal when the covariance is blocked by the same
    classes.

    Args:
        variance: Unit variance class matrices ``V_r``, shaped targets by
            present classes by present classes.
        target: Absolute SD targets.
        where: Slice and source description for error messages.

    Returns:
        Amplitudes of the present classes, bounded below by
        ``CLASS_AMPLITUDE_FLOOR`` times the common single-amplitude solution,
        and a mask of those below ``CLASS_AT_BOUND_FRACTION`` times it.
    """
    scaled = variance / target[:, None, None] ** 2
    scaled = 0.5 * (scaled + scaled.transpose(0, 2, 1))
    # Jacobian of the log SDs at equal amplitudes: each target's share of its
    # variance attributable to each class.
    shares = scaled.sum(axis=2) / scaled.sum(axis=(1, 2))[:, None]
    if np.linalg.matrix_rank(shares) < scaled.shape[1]:
        raise ValueError(
            f"Per-class amplitudes are not identified for {where}: the targeted "
            "functionals do not separate every class"
        )

    def residual(log_amplitude: np.ndarray) -> np.ndarray:
        amplitude = np.exp(log_amplitude)
        return 0.5 * np.log(np.einsum("i,rij,j->r", amplitude, scaled, amplitude))

    def jacobian(log_amplitude: np.ndarray) -> np.ndarray:
        amplitude = np.exp(log_amplitude)
        applied = np.einsum("rij,j->ri", scaled, amplitude)
        return amplitude * applied / (applied @ amplitude)[:, None]

    common = -0.5 * np.log(np.mean(scaled.sum(axis=(1, 2))))
    lower = common + np.log(CLASS_AMPLITUDE_FLOOR)
    start = np.full(scaled.shape[1], common)
    # scipy-stubs resolves least_squares to its private module of that name.
    fit = scipy.optimize.least_squares(  # type: ignore[operator]
        residual,
        start,
        jac=jacobian,
        bounds=(np.full_like(start, lower), np.full_like(start, np.inf)),
        xtol=1.0e-14,
        ftol=1.0e-14,
        gtol=1.0e-14,
    )
    if fit.status <= 0 or not np.all(np.isfinite(fit.x)):
        raise ValueError(f"Per-class amplitude fit failed for {where}: {fit.message}")
    return np.exp(fit.x), fit.x <= common + np.log(CLASS_AT_BOUND_FRACTION)


def _diagnostics(
    components: xr.Dataset,
    amplitudes: xr.DataArray,
    *,
    targets: xr.DataArray,
    class_at_bound: xr.DataArray | None,
    per_class: bool,
    target_rtol: float,
    functional_dim: str,
    class_dim: str,
) -> xr.Dataset:
    """Return achieved-versus-target SDs and statuses.

    ``status`` judges each region; ``fit_status`` judges each source and
    slice by its worst declared target, and is ``met`` only when every
    targeted region is.  Regions are scored on the achieved SD of the
    amplitudes.  A positive target on a functional that no amplitude gives a
    positive SD (see :func:`_responsive`) is ``no_flux``, and a zero target
    (a relative target on a zero target scale) with a positive achieved SD is
    ``zero_reference``.  Neither is part of the fit, but either keeps the
    source fit from being ``met``.  The worst log residual covers every
    declared target and is infinite for these; the RMS log residual covers
    the fitted targets.
    """
    totals = components["native_signed_total"]
    unit_variance = components["unit_class_variance"]
    scale = components["target_scale"]
    positive_scale = scale.where(scale > 0.0)
    pair = [class_dim, CLASS_PAIR_DIM]
    unit_sd = unit_variance.sum(pair).clip(min=0.0) ** 0.5
    if class_dim in amplitudes.dims:
        amplitude = amplitudes.fillna(0.0)
        paired = amplitude.rename({class_dim: CLASS_PAIR_DIM})
        achieved = (amplitude * unit_variance * paired).sum(pair).clip(min=0.0) ** 0.5
    else:
        achieved = amplitudes * unit_sd
    achieved = achieved.transpose(*totals.dims)
    responsive = _responsive(unit_variance, per_class=per_class, class_dim=class_dim)
    used = (targets > 0.0) & responsive
    no_flux = (targets > 0.0) & ~responsive
    zero_reference = (targets == 0.0) & (achieved > 0.0)
    impossible = no_flux | zero_reference
    # Impossible targets have achieved/target ratio 0 (no flux) or infinity
    # (zero reference); they are set explicitly to avoid dividing by zero.
    # Supplied per-class amplitudes may still give a fitted target zero SD.
    fitted_ratio = achieved / targets.where(used)
    ratio = xr.where(no_flux, 0.0, xr.where(zero_reference, np.inf, fitted_ratio))
    fitted_log_ratio = xr.where(
        fitted_ratio == 0.0,
        -np.inf,
        xr.apply_ufunc(np.log, fitted_ratio.where(fitted_ratio > 0.0), dask="allowed"),
    )
    log_ratio = xr.where(no_flux, -np.inf, xr.where(zero_reference, np.inf, fitted_log_ratio))
    within = abs(log_ratio) <= np.log1p(target_rtol)
    if class_at_bound is None:
        touches_bound = xr.zeros_like(used)
    else:
        own_variance = unit_variance.where(
            unit_variance[class_dim] == unit_variance[CLASS_PAIR_DIM], 0.0
        ).sum(CLASS_PAIR_DIM)
        touches_bound = ((own_variance > 0.0) & class_at_bound).any(class_dim)
    n_used = used.sum(functional_dim)
    n_declared = (used | impossible).sum(functional_dim)
    rms = ((fitted_log_ratio.fillna(0.0) ** 2).sum(functional_dim) / n_used.where(n_used > 0)) ** 0.5
    fitted_worst = abs(fitted_log_ratio).fillna(0.0).max(functional_dim)
    worst = xr.where(impossible.any(functional_dim), np.inf, fitted_worst).where(n_declared > 0)
    fit_status = xr.where(
        (touches_bound & used).any(functional_dim),
        STATUS_AT_BOUND,
        xr.where(
            (n_used > 0) & (fitted_worst > np.log1p(target_rtol)),
            STATUS_UNMET,
            xr.where(
                no_flux.any(functional_dim),
                STATUS_NO_FLUX,
                xr.where(
                    zero_reference.any(functional_dim),
                    STATUS_ZERO_REFERENCE,
                    xr.where(n_used > 0, STATUS_MET, STATUS_DIAGNOSTIC),
                ),
            ),
        ),
    )
    status = xr.where(
        no_flux,
        STATUS_NO_FLUX,
        xr.where(
            zero_reference,
            STATUS_ZERO_REFERENCE,
            xr.where(
                ~responsive | (targets == 0.0),
                STATUS_ZERO,
                xr.where(
                    ~used,
                    STATUS_DIAGNOSTIC,
                    xr.where(touches_bound, STATUS_AT_BOUND, xr.where(within, STATUS_MET, STATUS_UNMET)),
                ),
            ),
        ),
    )
    return xr.Dataset(
        {
            "native_signed_total": totals,
            "native_absolute_total": components["native_absolute_total"],
            "target_scale": scale,
            "total_status": components["total_status"],
            "unit_sd": unit_sd,
            "unit_relative_sd": unit_sd / positive_scale,
            "target_relative_sd": targets / positive_scale,
            "target_sd": targets,
            "achieved_sd": achieved,
            "achieved_relative_sd": achieved / positive_scale,
            "achieved_cv": achieved / abs(totals).where(totals != 0.0),
            "achieved_to_target_ratio": ratio,
            "log_sd_residual": log_ratio,
            "used_for_calibration": used,
            "status": status.astype(str),
            "fit_max_abs_log_residual": worst,
            "fit_rms_log_residual": rms,
            "fit_status": fit_status.astype(str),
        }
    )


def _responsive(unit_variance: xr.DataArray, *, per_class: bool, class_dim: str) -> xr.DataArray:
    """Return whether some amplitude gives each functional a positive SD.

    With one amplitude per source the SD is the amplitude times the unit SD,
    so it is positive exactly when the unit SD is.  With per-class
    amplitudes the class matrix ``V`` is positive semi-definite, so
    ``a^T V a`` vanishes for every ``a`` only when ``V`` does, that is when
    every class's own variance is zero.  Correlated classes can cancel at
    equal amplitudes (zero unit SD) and still respond to unequal ones.
    """
    if not per_class:
        return unit_variance.sum([class_dim, CLASS_PAIR_DIM]) > 0.0
    own = unit_variance.where(unit_variance[class_dim] == unit_variance[CLASS_PAIR_DIM], 0.0)
    return (own.sum(CLASS_PAIR_DIM) > 0.0).any(class_dim)


def _raise_if_not_met(diagnostics: xr.Dataset) -> None:
    """Raise when a source fit is not met: unmet, at the floor, or with an impossible target."""
    fit_status = diagnostics["fit_status"]
    failed = ~fit_status.isin([STATUS_MET, STATUS_DIAGNOSTIC])
    if bool(failed.any()):
        columns = ["fit_status", "fit_max_abs_log_residual", "fit_rms_log_residual"]
        table = diagnostics[columns].where(failed).to_dataframe()
        table = table[table["fit_status"].isin([STATUS_UNMET, STATUS_AT_BOUND, *IMPOSSIBLE_STATUSES])]
        impossible = [
            f"{status}: {label}"
            for status in IMPOSSIBLE_STATUSES
            for label in _status_labels(diagnostics, status)
        ]
        detail = f"\nTargets no amplitude can meet: {impossible[:10]}" if impossible else ""
        raise ValueError(f"{len(table)} source calibration fits were not met:\n{table.head(10)}{detail}")


def _status_labels(diagnostics: xr.Dataset, value: str) -> list[str]:
    """Return a label for every target whose region status is ``value``."""
    status = diagnostics["status"]
    flagged = np.argwhere(np.asarray(status.values) == value)
    return [
        ", ".join(f"{dim}={status[dim].values[i]}" for dim, i in zip(status.dims, index, strict=True))
        for index in flagged
    ]


def _warn_if_impossible(diagnostics: xr.Dataset) -> None:
    """Warn once for each kind of target that no amplitude can meet."""
    reasons = {
        STATUS_NO_FLUX: "are on functionals where the source has no weighted flux",
        STATUS_ZERO_REFERENCE: (
            "are relative targets on functionals with flux but a zero target scale (a signed total "
            "of exactly zero with cancellation_floor=0), so they ask for zero SD; use a positive "
            "cancellation_floor or an absolute target"
        ),
    }
    for status, reason in reasons.items():
        labels = _status_labels(diagnostics, status)
        if labels:
            warnings.warn(
                f"{len(labels)} targets {reason}. No amplitude can meet them: they are reported "
                f"{status!r}, left out of the fit, and keep the source fit from being 'met' "
                f"(strict=True raises): {labels[:10]}",
                UserWarning,
                stacklevel=3,
            )


def _require_uncorrelated_classes(unit_variance: xr.DataArray, *, class_dim: str) -> None:
    """Refuse per-class amplitudes when the targeted functionals see cross-class correlation.

    With cross terms the squared SD is quadratic in the class amplitudes and
    the same targets can be met by very different amplitudes; without them it
    is linear in the squared amplitudes and identified by a rank check.
    """
    values = np.asarray(unit_variance.transpose(..., class_dim, CLASS_PAIR_DIM).values)
    own = np.diagonal(values, axis1=-2, axis2=-1)
    scale = np.sqrt(np.clip(own[..., :, None] * own[..., None, :], 0.0, None))
    off_diagonal = ~np.eye(values.shape[-1], dtype=bool)
    cross = np.abs(values) > CROSS_CLASS_TOLERANCE * scale
    if np.any(cross & off_diagonal):
        raise ValueError(
            "Per-class amplitudes need a covariance with no correlation between amplitude classes on "
            "the targeted functionals (for example one blocked by the same classes); with it, the "
            "targets do not determine the class amplitudes uniquely"
        )
