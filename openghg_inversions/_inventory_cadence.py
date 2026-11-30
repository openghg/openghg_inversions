"""Resolve time-labelled inventory cadences from ``time_period`` metadata or labels.

Flux and boundary-condition inventories label each value with the start of the
interval it applies to. Their width is declared by OpenGHG ``time_period``
metadata (``"1 year"``, ``"monthly"``, ``"3h"``, ...) or, failing that, implied
by regularly spaced labels. Every consumer uses these rules so that missing
values, aliases and invalid values are treated alike.
"""

from __future__ import annotations

from itertools import pairwise

import pandas as pd


Offset = pd.DateOffset | pd.Timedelta

_MISSING_PERIODS = {"", "nan", "nat", "<na>", "none", "varies"}
# Spellings OpenGHG's parser rejects but inventories use.
_PERIOD_ALIASES = {"annually": "yearly"}
_CALENDAR_OFFSETS = (pd.DateOffset(years=1), pd.DateOffset(months=1))


def period_is_missing(period: object) -> bool:
    """Return whether ``time_period`` metadata declares no usable cadence.

    ``None``, NaN/NaT and the strings ``""``, ``"nan"``, ``"nat"``, ``"none"``
    and ``"varies"`` (case-insensitive, ignoring surrounding whitespace) are
    missing. OpenGHG writes ``"varies"`` for irregular data.

    Args:
        period: Metadata value as read from attrs, metadata or a search catalog.

    Returns:
        True if the value declares no cadence.
    """
    # None, NaN, NaT and pd.NA all print as one of these spellings.
    return str(period).strip().casefold() in _MISSING_PERIODS


def declared_period[T](*candidates: T | None) -> T | None:
    """Return the first non-missing ``time_period``, in the caller's precedence order.

    Callers pass variable attrs before dataset attrs before retrieval metadata,
    since the more specific value describes the data actually used.

    Args:
        *candidates: Possible period values, most specific first.

    Returns:
        The first value that is not missing, or ``None``.
    """
    return next((period for period in candidates if not period_is_missing(period)), None)


def period_offset(period: object, *, name: str) -> Offset | None:
    """Parse declared ``time_period`` metadata into a positive interval width.

    Args:
        period: Declared period in OpenGHG period syntax.
        name: Description of the inventory, used in error messages.

    Returns:
        A calendar ``DateOffset`` (years, months, weeks) or a fixed
        ``Timedelta``, or ``None`` if ``period`` is missing.

    Raises:
        ValueError: If ``period`` is present but cannot be parsed or is not positive.
    """
    from openghg.util import relative_time_offset

    if period_is_missing(period):
        return None
    text = str(period).strip()
    # Pandas codes are case-sensitive ("MS" is not "ms"), so lower case is only a fallback.
    for spelling in (text, _PERIOD_ALIASES.get(text.casefold(), text.casefold())):
        try:
            offset = relative_time_offset(period=spelling)
            break
        except (ValueError, TypeError) as exc:
            error = exc
    else:
        raise ValueError(f"{name} has an invalid time_period {period!r}.") from error
    reference = pd.Timestamp("2000-01-01")
    if reference + offset <= reference:
        raise ValueError(f"{name} has a non-positive time_period {period!r}.")
    return offset


def label_offset(times: pd.DatetimeIndex) -> Offset | None:
    """Infer a regular cadence from increasing, unique interval-start labels.

    Whole calendar years or months are preferred, so ``2020-01-01`` and
    ``2020-02-01`` are one month apart rather than 31 days.

    Args:
        times: Interval-start labels.

    Returns:
        The calendar offset or common fixed spacing between every pair of
        adjacent labels, or ``None`` for fewer than two labels or irregular spacing.
    """
    if len(times) < 2:
        return None
    for offset in _CALENDAR_OFFSETS:
        if all(start + offset == end for start, end in pairwise(times)):
            return offset
    steps = times[1:] - times[:-1]
    return steps[0] if (steps == steps[0]).all() else None


def resolve_cadence(times: pd.DatetimeIndex, period: object, *, name: str) -> Offset | None:
    """Return the declared inventory cadence, or infer it from its labels.

    Args:
        times: Increasing, unique interval-start labels.
        period: Declared ``time_period``, usually from :func:`declared_period`.
        name: Description of the inventory, used in error messages.

    Returns:
        The declared interval width if present, else :func:`label_offset`.

    Raises:
        ValueError: If ``period`` is present but invalid.
    """
    offset = period_offset(period, name=name)
    return offset if offset is not None else label_offset(times)
