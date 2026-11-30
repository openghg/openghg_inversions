"""Shared rules for turning inventory ``time_period`` metadata and labels into cadences."""

import numpy as np
import pandas as pd
import pytest

from openghg_inversions._inventory_cadence import (
    declared_period,
    label_offset,
    period_offset,
    resolve_cadence,
)


@pytest.mark.parametrize("period", [None, np.nan, pd.NaT, "", " NaN ", "none", "varies"])
def test_missing_periods_declare_no_cadence(period: object) -> None:
    assert period_offset(period, name="Flux") is None


def test_declared_period_takes_first_non_missing_candidate() -> None:
    assert declared_period("nan", None, "monthly", "yearly") == "monthly"


@pytest.mark.parametrize(
    ("period", "expected"),
    [
        ("annually", pd.DateOffset(years=1)),
        ("1 Year", pd.DateOffset(years=1)),
        ("monthly", pd.DateOffset(months=1)),
        ("hourly", pd.Timedelta(hours=1)),
        ("3h", pd.Timedelta(hours=3)),
    ],
)
def test_period_offset_parses_openghg_spellings(period: str, expected: object) -> None:
    assert period_offset(period, name="Flux") == expected


@pytest.mark.parametrize(("period", "message"), [("fortnightly", "invalid"), ("0h", "non-positive")])
def test_period_offset_rejects_unusable_declared_periods(period: str, message: str) -> None:
    with pytest.raises(ValueError, match=f"Flux source 'x' has an? {message} time_period"):
        period_offset(period, name="Flux source 'x'")


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (["2020-01-01", "2020-02-01"], pd.DateOffset(months=1)),
        (["2019-07-01", "2020-07-01", "2021-07-01"], pd.DateOffset(years=1)),
        (["2020-01-01 00:00", "2020-01-01 03:00", "2020-01-01 06:00"], pd.Timedelta(hours=3)),
        (["2020-01-01", "2020-01-02", "2020-01-04"], None),
        (["2020-01-01"], None),
    ],
)
def test_label_offset_prefers_calendar_steps_and_rejects_irregular_labels(
    labels: list[str], expected: object
) -> None:
    assert label_offset(pd.DatetimeIndex(labels)) == expected


def test_missing_time_period_metadata_infers_cadence_from_labels() -> None:
    """Missing-value sentinels are no declaration, not an invalid period."""
    times = pd.DatetimeIndex(["2020-01-01", "2020-02-01", "2020-03-01"])

    for missing in (np.nan, "nan", ""):
        assert resolve_cadence(times, missing, name="Flux") == pd.DateOffset(months=1)
    assert resolve_cadence(times, "yearly", name="Flux") == pd.DateOffset(years=1)
