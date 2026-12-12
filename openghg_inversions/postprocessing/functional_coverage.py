"""Score posterior country and sector-total uncertainties against a known truth.

:func:`functional_coverage` is a per-run building block for synthetic (OSSE)
inversions, where the true value of each reported functional is known. It checks
that the reported posterior spread is calibrated: that the z-scores have unit
RMS, that the probability integral transform (PIT) values are uniform, and that
the central intervals contain the truth about as often as their nominal
probability says. The user guide page :doc:`/usage/posterior_calibration_checks`
explains what each score means and how to read it.

Grouped functionals, such as a country group or a sum over sectors, are formed
by summing **joint draws** before any statistic is calculated. Means and SDs
of the members must never be combined, because that ignores their posterior
correlation.

Three things are flagged because they are known to make a score misleading:

* ``sd_below_floor``: the posterior SD is below an absolute floor or below a
  fraction of the prior SD. A tiny country with a near-zero SD gives an
  enormous z-score for a negligible absolute error.
* ``retained_only``: the draws only carry the uncertainty of the retained
  states, so the SD leaves out the unresolved native variance. The scope is
  read from the ``uncertainty_scope`` attribute of ``draws`` or from an
  ``uncertainty_scope`` coordinate (scalar, or along non-sample dimensions).
  ``"retained_state_conditional"``, the scope of current CO2 country products
  built without unresolved conditioning, is retained-only, so for those
  products every functional is flagged and the unflagged ``rms_z`` is NaN by
  design.
* A non-finite z-score, for example from a zero SD or a missing truth.

The function is eager and read-only: inputs are borrowed and never modified,
and Dask-backed draws are loaded.
"""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import xarray as xr
from scipy.stats import norm

from openghg_inversions.basis.affine_flux_map import RETAINED_STATE_CONDITIONAL

__all__ = ["RETAINED_ONLY_SCOPES", "functional_coverage", "wilson_interval"]

#: ``uncertainty_scope`` values that mark draws as missing the unresolved native
#: variance. ``"retained_state_conditional"`` is the scope written by the CO2
#: affine flux map and by ``co2_country_flux_outputs`` without ``unresolved``;
#: ``"complete_native"`` (with ``unresolved``) and any other value count as complete.
RETAINED_ONLY_SCOPES: tuple[str, ...] = (RETAINED_STATE_CONDITIONAL,)

_SCOPE = "uncertainty_scope"


def wilson_interval(successes: xr.DataArray, trials: xr.DataArray, confidence: float = 0.95) -> xr.Dataset:
    """Wilson score interval for a binomial proportion.

    Args:
        successes: Number of successes.
        trials: Number of trials, broadcast against ``successes``.
        confidence: Probability content of the interval, in (0, 1).

    Returns:
        Dataset with ``proportion``, ``lower`` and ``upper``, all NaN where
        ``trials`` is zero.

    Raises:
        ValueError: If ``confidence`` is not in (0, 1).
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1); got {confidence!r}.")
    z = norm.ppf(0.5 + confidence / 2.0)
    n = trials.where(trials > 0)
    p = successes / n
    denominator = 1.0 + z**2 / n
    centre = (p + z**2 / (2.0 * n)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denominator
    return xr.Dataset({"proportion": p, "lower": centre - half, "upper": centre + half})


def _sample_dims(draws: xr.DataArray, sample_dims: Sequence[Hashable]) -> list[Hashable]:
    """Return the sample dimensions present in ``draws``, requiring at least one."""
    present = [dim for dim in sample_dims if dim in draws.dims]
    if not present:
        raise ValueError(f"Draws have none of the sample dimensions {tuple(sample_dims)}.")
    return present


def _sum_per_draw(draws: xr.DataArray, dims: Sequence[Hashable]) -> xr.DataArray:
    """Sum over ``dims`` that are present, propagating NaN rather than skipping it."""
    present = [dim for dim in dims if dim in draws.dims]
    return draws.sum(present, skipna=False) if present else draws


def _group_sums(draws: xr.DataArray, dim: Hashable, groups: Mapping[str, Sequence[Hashable]]) -> xr.DataArray:
    """Sum the members of each group per draw, giving ``dim`` the group names."""
    available = set(draws[dim].values.tolist())
    pieces = []
    for name, members in groups.items():
        members = list(members)
        if not members:
            raise ValueError(f"Group {name!r} has no members.")
        if len(set(members)) != len(members):
            raise ValueError(f"Group {name!r} lists a member more than once.")
        missing = [member for member in members if member not in available]
        if missing:
            raise ValueError(f"Group {name!r} has members not in {dim!r}: {missing}.")
        total = draws.sel({dim: members}).sum(dim, skipna=False)
        pieces.append(total.expand_dims({dim: [name]}))
    if not pieces:
        raise ValueError("groups must contain at least one group.")
    return xr.concat(pieces, dim=dim)


def _missing_scope_message() -> str:
    return (
        "draws declare no uncertainty_scope, so retained-only uncertainty cannot be detected. "
        "Declare it with draws.assign_attrs(uncertainty_scope=...) or "
        "draws.assign_coords(uncertainty_scope=...), using 'retained_state_conditional' for draws of "
        "retained states only and, for example, 'complete_native' for draws that include the unresolved "
        "native variance. xarray arithmetic drops attributes unless keep_attrs is set, so attach the "
        "scope after forming the draws. Pass require_scope=False to score undeclared draws as complete."
    )


def _scope_flags(
    draws: xr.DataArray,
    dim: Hashable,
    sum_dims: Sequence[Hashable],
    sample_dims: Sequence[Hashable],
    groups: Mapping[str, Sequence[Hashable]] | None,
    scopes: Sequence[str],
    require_scope: bool,
) -> xr.DataArray:
    """Flag functionals whose uncertainty scope is retained-state only.

    The scope comes from an ``uncertainty_scope`` coordinate (scalar or along
    non-sample dimensions) or from ``draws.attrs``. A sum or group is flagged
    if any member is, because its SD then also leaves out unresolved
    variance. A missing scope raises, or warns if not required.
    """
    scopes = list(scopes)
    attr = draws.attrs.get(_SCOPE)
    if _SCOPE in draws.coords:
        scope = draws.coords[_SCOPE]
        varying = [d for d in scope.dims if d in sample_dims]
        if varying:
            raise ValueError(
                f"The uncertainty_scope coordinate must not vary along sample dimensions {varying}."
            )
        if attr is not None and set(np.unique(scope.values).tolist()) != {attr}:
            raise ValueError(
                f"draws declare uncertainty_scope {attr!r} as an attribute and "
                f"{sorted(set(np.unique(scope.values).tolist()))} as a coordinate; remove one."
            )
        flags = xr.DataArray(
            np.isin(scope.values, scopes),
            dims=scope.dims,
            coords={d: draws.indexes[d] for d in scope.dims if d in draws.indexes},
        )
    elif attr is not None:
        flags = xr.DataArray(attr in scopes)
    else:
        if require_scope:
            raise ValueError(_missing_scope_message())
        warnings.warn(
            "draws declare no uncertainty_scope (attribute or coordinate), so retained-only uncertainty "
            "cannot be detected and the functionals are scored as complete.",
            UserWarning,
            stacklevel=3,
        )
        flags = xr.DataArray(False)
    flags = flags.any([d for d in sum_dims if d in flags.dims])
    if groups is None or dim not in flags.dims:
        return flags
    return xr.DataArray(
        np.stack([flags.sel({dim: list(members)}).any(dim).values for members in groups.values()], axis=0),
        dims=(dim, *(d for d in flags.dims if d != dim)),
        coords={dim: list(groups)}
        | {d: flags.indexes[d] for d in flags.dims if d != dim and d in flags.indexes},
    )


def _align_truth(
    truth: xr.DataArray, draws: xr.DataArray, sample_dims: Sequence[Hashable], sum_dims: Sequence[Hashable]
) -> xr.DataArray:
    """Reindex the truth to the draws' labels, raising on missing or extra labels.

    This runs before any summing so that a label missing from the truth cannot
    be dropped silently by a sum. The truth may already be summed over any of
    ``sum_dims``; those dimensions are then not checked.
    """
    expected = [dim for dim in draws.dims if dim not in sample_dims]
    presummed = [dim for dim in expected if dim in sum_dims and dim not in truth.dims]
    expected = [dim for dim in expected if dim not in presummed]
    if set(truth.dims) != set(expected):
        raise ValueError(
            f"truth dimensions {truth.dims} must match the non-sample draw dimensions {tuple(expected)}, "
            f"optionally without dimensions in sum_dims {tuple(sum_dims)}."
        )
    labelled = {}
    for dim in expected:
        if dim not in draws.indexes:
            if truth.sizes[dim] != draws.sizes[dim]:
                raise ValueError(f"truth and draws differ in the size of {dim!r}.")
        elif dim not in truth.indexes:
            raise ValueError(f"truth has no labels on {dim!r}.")
        else:
            missing = draws.indexes[dim].difference(truth.indexes[dim])
            extra = truth.indexes[dim].difference(draws.indexes[dim])
            if len(missing) or len(extra):
                raise ValueError(
                    f"truth and draws disagree on {dim!r}: missing from truth {list(missing)}, "
                    f"not in draws {list(extra)}."
                )
            labelled[dim] = draws.indexes[dim]
    return truth.reindex(labelled).transpose(*expected)


def _warn_if_overlapping(groups: Mapping[str, Sequence[Hashable]]) -> None:
    """Warn when a member belongs to more than one group."""
    seen: set[Hashable] = set()
    shared: set[Hashable] = set()
    for members in groups.values():
        shared |= seen & set(members)
        seen |= set(members)
    if shared:
        warnings.warn(
            f"Groups overlap on {sorted(shared, key=str)}; overlapping or nested groups are correlated, "
            "so the Wilson intervals on coverage, which assume independent functionals, are too narrow.",
            UserWarning,
            stacklevel=3,
        )


def _prepare(
    draws: xr.DataArray,
    dim: Hashable,
    sum_dims: Sequence[Hashable],
    groups: Mapping[str, Sequence[Hashable]] | None,
) -> xr.DataArray:
    """Sum over ``sum_dims`` and then over each group, per draw."""
    draws = _sum_per_draw(draws, sum_dims).compute()
    return draws if groups is None else _group_sums(draws, dim, groups)


def _central_interval_membership(
    draws: xr.DataArray, truth: xr.DataArray, intervals: Sequence[float], sample_dims: list[Hashable]
) -> xr.DataArray:
    """Whether the truth lies in each central interval of the draws."""
    members = []
    for probability in intervals:
        tail = (1.0 - probability) / 2.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bounds = draws.quantile([tail, 1.0 - tail], dim=sample_dims).reset_coords(drop=True)
        inside = (truth >= bounds.isel(quantile=0, drop=True)) & (truth <= bounds.isel(quantile=1, drop=True))
        members.append(inside.expand_dims(interval=[probability]))
    return xr.concat(members, dim="interval")


def functional_coverage(
    draws: xr.DataArray,
    truth: xr.DataArray,
    groups: Mapping[str, Sequence[Hashable]] | None = None,
    intervals: Sequence[float] = (0.68, 0.95),
    min_sd: float | None = None,
    min_sd_fraction_of_prior: float | None = None,
    prior_draws: xr.DataArray | None = None,
    *,
    functional_dim: Hashable = "country",
    sum_dims: Sequence[Hashable] = (),
    sample_dims: Sequence[Hashable] = ("chain", "draw"),
    aggregate_by: Sequence[Hashable] = (),
    confidence: float = 0.95,
    retained_only_scopes: str | Sequence[str] = RETAINED_ONLY_SCOPES,
    require_scope: bool = True,
) -> xr.Dataset:
    """Score the calibration of posterior functionals against a known truth.

    Order of operations: sum over ``sum_dims`` per draw, sum each group's
    members per draw, then calculate every statistic from the resulting draws.
    The truth is summed in the same way. See
    :doc:`/usage/posterior_calibration_checks` for what the scores mean.

    The draws must be joint posterior draws of the functionals, for example
    country totals calculated from the posterior samples in the trace. Posterior
    summaries (means and SDs), such as the output of
    ``co2_country_flux_outputs``, cannot be used: they carry no joint draws.

    A NaN in any draw of a functional makes that functional unscorable: its
    statistics are NaN and it is flagged ``nan_draws``, on grouped and
    ungrouped paths alike.

    The aggregates pool every functional over every remaining dimension: with
    a ``time`` dimension, each country-month is one more trial. Coverage
    Wilson intervals treat these trials as independent, which countries,
    overlapping groups (FRA within EU within ALL) and successive times of one
    inversion are not, so the intervals are optimistic; a warning is raised
    for overlapping groups. Use ``aggregate_by`` to keep a dimension unpooled.

    Args:
        draws: Posterior draws of the functionals, with the ``sample_dims``
            present and ``functional_dim``; for example country totals, with a
            ``sector`` dimension to sum over. Declare whether they are complete
            with ``attrs["uncertainty_scope"]`` or an ``uncertainty_scope``
            coordinate (scalar, or along non-sample dimensions, so it may
            differ by country or sector); see ``retained_only_scopes``.
        truth: True values in the units of ``draws``, with the dimensions of
            ``draws`` apart from the sample dimensions. Dimensions in
            ``sum_dims`` may be present, and are then summed, or already
            summed away. Labels are checked against ``draws`` before summing
            and reordered to match; missing or extra labels raise.
        groups: Optional mapping from a group name to the members of
            ``functional_dim`` it sums, such as ``{"EU": ["FRA", "DEU"]}``.
            Only the named groups are scored. Groups may overlap, but then the
            Wilson intervals are too narrow and a warning is raised. Without
            it every member of ``functional_dim`` is scored on its own.
        intervals: Probabilities of the central posterior intervals to check.
        min_sd: Flag functionals whose posterior SD is below this absolute
            value, in the units of ``draws``.
        min_sd_fraction_of_prior: Flag functionals whose posterior SD is below
            this fraction of the prior SD. Requires ``prior_draws``, and every
            scored functional must then have a finite prior SD.
        prior_draws: Prior draws of the same functionals as ``draws``, with at
            least two draws; they are summed and grouped in the same way.
        functional_dim: Dimension of the functionals, or of the members that
            ``groups`` combine.
        sum_dims: Dimensions, such as ``sector``, to sum per draw before
            grouping. Those absent from an input are ignored.
        sample_dims: Draw dimensions; those absent from ``draws`` are ignored.
        aggregate_by: Dimensions of the result, such as ``time`` or
            ``functional_dim`` itself, along which the aggregates are reported
            separately instead of pooled.
        confidence: Probability content of the Wilson intervals on coverage.
        retained_only_scopes: ``uncertainty_scope`` values that count as
            retained-only; a single string is one value. Any other declared
            value counts as complete.
        require_scope: Raise if ``draws`` declare no ``uncertainty_scope``.
            If false, undeclared draws are scored as complete with a warning.

    Returns:
        Dataset with, per functional (on ``functional_dim`` and any other
        dimension left in ``draws``): ``mean``, ``sd`` (ddof 1), ``truth``,
        ``z`` = ``(mean - truth) / sd``, ``pit`` (fraction of draws below the
        truth, counting ties as half), ``in_interval`` (on ``interval``),
        ``sd_below_floor``, ``retained_only``, ``nan_draws`` and ``excluded``,
        true where the functional is flagged or has a non-finite ``z``.
        ``prior_sd`` is included when ``prior_draws`` is given.

        Aggregates for ``subset`` ``"all"`` (every functional with a finite
        ``z``) and ``"unflagged"`` (also excluding ``excluded``), pooled over
        every dimension not in ``aggregate_by``: ``n``, ``coverage``,
        ``coverage_lower`` and ``coverage_upper`` (Wilson, per ``interval``)
        and ``rms_z``. Coverage and ``rms_z`` use the same functionals within
        a subset. ``n_unscored`` counts the functionals left out of ``"all"``
        because ``z`` is not finite (zero SD, NaN draws or missing truth). The
        Wilson confidence level is in ``attrs``.

    Raises:
        ValueError: If the draws have no sample dimension or fewer than two
            draws, ``intervals`` or ``confidence`` are outside (0, 1),
            ``min_sd_fraction_of_prior`` is given without ``prior_draws``,
            ``prior_draws`` have fewer than two draws or a scored functional
            has a non-finite prior SD under ``min_sd_fraction_of_prior``, a
            group is empty or has unknown members, ``require_scope`` is true
            and no scope is declared, the attribute and coordinate scopes
            disagree, ``aggregate_by`` names an unknown dimension, or the
            truth does not align with the draws.
    """
    if any(not 0.0 < probability < 1.0 for probability in intervals):
        raise ValueError(f"intervals must be in (0, 1); got {tuple(intervals)!r}.")
    if min_sd_fraction_of_prior is not None and prior_draws is None:
        raise ValueError("min_sd_fraction_of_prior requires prior_draws.")
    if functional_dim not in draws.dims:
        raise ValueError(f"draws have no {functional_dim!r} dimension; got {draws.dims}.")
    if isinstance(retained_only_scopes, str):
        retained_only_scopes = (retained_only_scopes,)
    sdims = _sample_dims(draws, sample_dims)
    if np.prod([draws.sizes[dim] for dim in sdims]) < 2:
        raise ValueError("At least two draws are needed to estimate a posterior SD.")
    result_dims = [dim for dim in draws.dims if dim not in sdims and dim not in sum_dims]
    unknown = [dim for dim in aggregate_by if dim not in result_dims]
    if unknown:
        raise ValueError(f"aggregate_by dimensions {unknown} are not in the scored dimensions {result_dims}.")

    truth = _align_truth(truth, draws, sdims, sum_dims)
    if groups is not None:
        _warn_if_overlapping(groups)
    grouped = _prepare(draws, functional_dim, sum_dims, groups)  # validates the groups first
    retained = _scope_flags(
        draws, functional_dim, sum_dims, sdims, groups, retained_only_scopes, require_scope
    )
    truth = _prepare(truth, functional_dim, sum_dims, groups)
    grouped, truth = xr.align(grouped, truth.reset_coords(drop=True), join="exact")
    grouped = grouped.reset_coords(drop=True)
    # A NaN in any draw makes the functional unscorable, on the grouped and ungrouped paths alike.
    nan_draws = grouped.isnull().any(sdims)
    grouped = grouped.where(~nan_draws)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN functionals are flagged, not warned about
        mean = grouped.mean(sdims)
        sd = grouped.std(sdims, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mean - truth) / sd
    z = z.where(sd > 0)
    n_draws = float(np.prod([grouped.sizes[dim] for dim in sdims]))
    pit = ((grouped < truth).sum(sdims) + 0.5 * (grouped == truth).sum(sdims)) / n_draws
    pit = pit.where(truth.notnull() & ~nan_draws)
    in_interval = _central_interval_membership(grouped, truth, intervals, sdims)

    below_floor = xr.zeros_like(sd, dtype=bool)
    result = {"mean": mean, "sd": sd, "truth": truth, "z": z, "pit": pit}
    if prior_draws is not None:
        prior_sd = _prior_sd(prior_draws, functional_dim, sum_dims, sample_dims, groups)
        prior_sd, sd = xr.align(prior_sd, sd, join="exact")
        result["prior_sd"] = prior_sd
        if min_sd_fraction_of_prior is not None:
            # A NaN prior SD would make the comparison False and silently switch the floor off.
            missing = ~np.isfinite(prior_sd) & np.isfinite(z)
            if missing.any():
                labels = np.unique(sd.where(missing, drop=True)[functional_dim].values).tolist()
                raise ValueError(
                    "min_sd_fraction_of_prior needs a finite prior SD for every scored functional, but the "
                    f"prior draws give none (NaN prior draws) for {functional_dim!r} {labels}."
                )
            below_floor = below_floor | (sd < min_sd_fraction_of_prior * prior_sd)
    if min_sd is not None:
        below_floor = below_floor | (sd < min_sd)
    retained = retained.broadcast_like(sd)

    excluded = below_floor | retained | nan_draws | ~np.isfinite(z)
    result.update(
        in_interval=in_interval,
        sd_below_floor=below_floor,
        retained_only=retained,
        nan_draws=nan_draws,
        excluded=excluded,
    )
    dataset = xr.Dataset(result)
    dataset = xr.merge([dataset, _aggregate(dataset, confidence, aggregate_by)])
    dataset.attrs.update(
        intervals=[float(probability) for probability in intervals],
        wilson_confidence=confidence,
        n_draws=int(n_draws),
        aggregate_by=[str(dim) for dim in aggregate_by],
    )
    return dataset


def _prior_sd(
    prior_draws: xr.DataArray,
    dim: Hashable,
    sum_dims: Sequence[Hashable],
    sample_dims: Sequence[Hashable],
    groups: Mapping[str, Sequence[Hashable]] | None,
) -> xr.DataArray:
    """Prior SD of each functional, NaN where any of its prior draws is NaN."""
    prior_dims = _sample_dims(prior_draws, sample_dims)
    if np.prod([prior_draws.sizes[d] for d in prior_dims]) < 2:
        raise ValueError("At least two prior draws are needed to estimate a prior SD.")
    prior = _prepare(prior_draws, dim, sum_dims, groups).reset_coords(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return prior.where(~prior.isnull().any(prior_dims)).std(prior_dims, ddof=1)


def _aggregate(scores: xr.Dataset, confidence: float, aggregate_by: Sequence[Hashable]) -> xr.Dataset:
    """Coverage with Wilson intervals and RMS z over all and unflagged functionals."""
    dims = [dim for dim in scores["sd"].dims if dim not in aggregate_by]
    pieces = []
    scored = np.isfinite(scores["z"])
    for subset, keep in (("all", scored), ("unflagged", ~scores["excluded"])):
        trials = keep.sum(dims)
        hits = (scores["in_interval"] & keep).sum(dims)
        wilson = wilson_interval(hits, trials, confidence)
        kept_z = scores["z"].where(keep)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an empty subset has no RMS
            rms_z = np.sqrt((kept_z**2).mean(dims))
        piece = xr.Dataset(
            {
                "n": trials,
                "coverage": wilson["proportion"],
                "coverage_lower": wilson["lower"],
                "coverage_upper": wilson["upper"],
                "rms_z": rms_z,
            }
        )
        pieces.append(piece.expand_dims(subset=[subset]))
    aggregate = xr.concat(pieces, dim="subset")
    aggregate["n_unscored"] = (~scored).sum(dims)
    return aggregate
