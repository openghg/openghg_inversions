"""Tests for the functional coverage helper, using small synthetic oracles."""

import numpy as np
import pytest
import xarray as xr
from scipy.stats import kstest

from openghg_inversions.basis.affine_flux_map import RETAINED_STATE_CONDITIONAL
from openghg_inversions.postprocessing.functional_coverage import (
    RETAINED_ONLY_SCOPES,
    functional_coverage,
    wilson_interval,
)


def _draws(values, dim="country", labels=None):
    """Wrap draws of shape (chain, draw, functional) in a DataArray."""
    values = np.asarray(values, dtype=float)
    labels = labels if labels is not None else list(range(values.shape[-1]))
    return xr.DataArray(
        values, dims=("chain", "draw", dim), coords={dim: labels}, attrs={"uncertainty_scope": "complete"}
    )


def _truth(values, dim="country", labels=None):
    values = np.asarray(values, dtype=float)
    labels = labels if labels is not None else list(range(values.shape[-1]))
    return xr.DataArray(values, dims=(dim,), coords={dim: labels})


def test_gaussian_toy_is_calibrated_and_overconfidence_is_caught():
    rng = np.random.default_rng(20261112)
    n_functionals, n_chains, n_draws, noise_sd = 2000, 2, 200, 0.7
    theta = rng.normal(size=n_functionals)
    estimate = theta + noise_sd * rng.normal(size=n_functionals)  # flat-prior posterior mean
    posterior = estimate + noise_sd * rng.normal(size=(n_chains, n_draws, n_functionals))
    truth = _truth(theta)

    result = functional_coverage(_draws(posterior), truth, intervals=(0.68, 0.95))

    coverage = result["coverage"].sel(subset="all")
    lower = result["coverage_lower"].sel(subset="all")
    upper = result["coverage_upper"].sel(subset="all")
    for interval in (0.68, 0.95):
        assert lower.sel(interval=interval) <= interval <= upper.sel(interval=interval)
        assert abs(coverage.sel(interval=interval) - interval) < 0.03
    assert result["rms_z"].sel(subset="unflagged") == pytest.approx(1.0, abs=0.06)
    assert result["n"].sel(subset="all") == n_functionals
    # PIT is uniform for a calibrated posterior: its whole distribution, not just its mean.
    pit = result["pit"].values
    assert pit.mean() == pytest.approx(0.5, abs=0.02)
    assert kstest(pit, "uniform").pvalue > 0.01
    counts, _ = np.histogram(pit, bins=10, range=(0.0, 1.0))
    expected = n_functionals / 10
    assert np.all(np.abs(counts - expected) < 4 * np.sqrt(expected))

    overconfident = functional_coverage(_draws(estimate + 0.4 * (posterior - estimate)), truth)
    assert overconfident["coverage_upper"].sel(subset="all", interval=0.95) < 0.95
    assert overconfident["rms_z"].sel(subset="all") > 1.5
    # Too-narrow posteriors pile PIT values into both tails (a U shape) ...
    narrow_pit = overconfident["pit"].values
    assert kstest(narrow_pit, "uniform").pvalue < 1e-6
    assert np.mean((narrow_pit < 0.1) | (narrow_pit > 0.9)) > 0.4
    # ... too-wide ones into the middle (a hump) ...
    underconfident = functional_coverage(_draws(estimate + 2.5 * (posterior - estimate)), truth)
    wide_pit = underconfident["pit"].values
    assert np.mean((wide_pit > 0.25) & (wide_pit < 0.75)) > 0.75
    assert underconfident["rms_z"].sel(subset="all") < 0.6
    assert underconfident["coverage_lower"].sel(subset="all", interval=0.68) > 0.68
    # ... and a posterior biased high puts the truth low in the draws: PIT shifts towards 0, z > 0.
    biased = functional_coverage(_draws(posterior + 1.0), truth)
    assert biased["pit"].mean() < 0.5 - 0.1
    assert biased["z"].mean() > 1.0


def test_grouped_total_uses_joint_draws_not_summed_moments():
    rng = np.random.default_rng(3)
    shared = rng.normal(size=(2, 500))
    # Two members that trade off against each other: their sum is well constrained.
    member_a = 5.0 + shared
    member_b = 3.0 - shared + 0.05 * rng.normal(size=(2, 500))
    draws = _draws(np.stack([member_a, member_b], axis=-1), labels=["A", "B"])
    truth = _truth([5.0, 3.0], labels=["A", "B"])

    result = functional_coverage(draws, truth, groups={"AB": ["A", "B"]})

    joint_sd = (member_a + member_b).std(ddof=1)
    naive_sd = np.sqrt(member_a.var(ddof=1) + member_b.var(ddof=1))
    assert result["sd"].sel(country="AB") == pytest.approx(joint_sd)
    assert joint_sd < 0.1 * naive_sd
    assert result["mean"].sel(country="AB") == pytest.approx((member_a + member_b).mean())
    assert result["truth"].sel(country="AB") == 8.0
    assert list(result["country"].values) == ["AB"]
    # Treating the members as independent would have given a much smaller z.
    naive_z = (result["mean"].sel(country="AB") - 8.0) / naive_sd
    assert abs(result["z"].sel(country="AB")) > 5 * abs(naive_z)


def test_sum_over_sectors_then_groups_and_overlapping_groups():
    rng = np.random.default_rng(4)
    values = rng.normal(size=(2, 100, 3, 2))
    draws = xr.DataArray(
        values,
        dims=("chain", "draw", "country", "sector"),
        coords={"country": ["FRA", "DEU", "GBR"], "sector": ["energy", "waste"]},
        attrs={"uncertainty_scope": "complete"},
    )
    truth = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        dims=("country", "sector"),
        coords=draws.coords["country"].coords | draws.coords["sector"].coords,
    )

    with pytest.warns(UserWarning, match="Groups overlap on"):
        result = functional_coverage(
            draws,
            truth,
            groups={"FRA": ["FRA"], "EU": ["FRA", "DEU"], "ALL": ["FRA", "DEU", "GBR"]},
            sum_dims=("sector",),
        )

    expected = values.sum(-1)
    assert result["mean"].sel(country="EU") == pytest.approx(expected[..., :2].sum(-1).mean())
    assert result["sd"].sel(country="ALL") == pytest.approx(expected.sum(-1).std(ddof=1))
    assert result["truth"].sel(country=["FRA", "EU", "ALL"]).values.tolist() == [3.0, 10.0, 21.0]
    assert draws.dims == ("chain", "draw", "country", "sector")  # input untouched


def test_tiny_sd_is_flagged_and_excluded_from_rms_z():
    rng = np.random.default_rng(5)
    labels = ["FRA", "DEU", "LUX"]
    sds = np.array([1.0, 1.0, 1e-5])
    draws = _draws(rng.normal(size=(2, 400, 3)) * sds, labels=labels)
    prior = _draws(rng.normal(size=(2, 400, 3)) * np.array([1.0, 1.0, 0.5]), labels=labels)
    truth = _truth([0.0, 0.0, 0.2], labels=labels)  # LUX is wrong by 0.2, enormous in z

    absolute = functional_coverage(draws, truth, min_sd=1e-3)
    relative = functional_coverage(draws, truth, min_sd_fraction_of_prior=0.01, prior_draws=prior)

    for result in (absolute, relative):
        assert result["sd_below_floor"].values.tolist() == [False, False, True]
        assert result["excluded"].values.tolist() == [False, False, True]
        assert abs(result["z"].sel(country="LUX")) > 1e3
        assert result["rms_z"].sel(subset="unflagged") < 1.5
        assert result["rms_z"].sel(subset="all") > 1e3
        assert result["n"].sel(subset="unflagged") == 2
        assert result["coverage"].sel(subset="all", interval=0.95) == pytest.approx(2 / 3, abs=0.2)
        assert result["coverage_upper"].sel(subset="unflagged", interval=0.95) <= 1.0
    assert relative["prior_sd"].sel(country="LUX") == pytest.approx(0.5, rel=0.1)

    unflagged = functional_coverage(draws, truth)
    assert not unflagged["sd_below_floor"].any()


@pytest.mark.parametrize(
    ("truth_value", "pit"),
    [(-100.0, 0.0), (100.0, 1.0), (0.0, 0.5), (0.5, 0.75)],
)
def test_pit_edge_cases(truth_value, pit):
    draws = _draws(np.linspace(-1.0, 1.0, 4).reshape(2, 2, 1))
    result = functional_coverage(draws, _truth([truth_value]))
    assert result["pit"].item() == pit


def test_pit_ties_and_degenerate_draws():
    constant = _draws(np.full((2, 5, 1), 2.0))
    result = functional_coverage(constant, _truth([2.0]))
    assert result["pit"].item() == 0.5
    assert np.isnan(result["z"].item())  # zero SD gives no z
    assert bool(result["excluded"].item())
    assert result["in_interval"].all()  # the truth sits on the degenerate interval
    assert np.isnan(result["rms_z"].sel(subset="unflagged").item())
    # Zero-SD functionals leave both coverage and rms_z of "all", and are counted.
    assert result["n"].sel(subset="all") == 0
    assert result["n_unscored"] == 1
    assert np.isnan(result["coverage"].sel(subset="all", interval=0.95).item())

    ties = _draws([[[0.0], [1.0]], [[1.0], [2.0]]])
    assert functional_coverage(ties, _truth([1.0]))["pit"].item() == 0.5


def _ramp(n_functionals):
    """Draws 0..99 for every functional, on (chain=2, draw=50, functional)."""
    ramp = np.arange(100.0).reshape(2, 50, 1)
    return np.repeat(ramp, n_functionals, axis=-1)


def test_missing_truth_is_not_counted():
    # The truth is inside the interval for functional 0, outside for 2, and missing for 1.
    result = functional_coverage(_draws(_ramp(3)), _truth([50.0, np.nan, 1000.0]))
    assert np.isnan(result["pit"].sel(country=1).item())
    assert result["n"].sel(subset="all") == 2
    assert result["n_unscored"] == 1
    for interval in (0.68, 0.95):
        assert result["coverage"].sel(subset="all", interval=interval).item() == 0.5
        assert result["coverage"].sel(subset="unflagged", interval=interval).item() == 0.5


def test_coverage_counts_hits_exactly():
    # Four functionals with draws 0..99: truth 50 is inside, 1000 is outside every interval.
    draws = _draws(_ramp(4))
    truth = _truth([50.0, 50.0, 50.0, 1000.0])
    result = functional_coverage(draws, truth)
    assert result["n"].sel(subset="all") == 4
    for interval in (0.68, 0.95):
        assert result["coverage"].sel(subset="all", interval=interval).item() == 0.75
    assert (
        result["coverage_lower"].sel(subset="all", interval=0.95)
        < 0.75
        < result["coverage_upper"].sel(subset="all", interval=0.95)
    )


def test_retained_only_from_attrs_and_coordinate():
    rng = np.random.default_rng(7)
    draws = _draws(rng.normal(size=(2, 100, 3)), labels=["A", "B", "C"])
    truth = _truth([0.0, 0.0, 0.0], labels=["A", "B", "C"])

    assert not functional_coverage(draws, truth)["retained_only"].any()

    assert RETAINED_ONLY_SCOPES == (RETAINED_STATE_CONDITIONAL,)
    # Current retained CO2 products: every functional is flagged and unflagged rms_z is NaN by design.
    flagged = draws.assign_attrs(uncertainty_scope=RETAINED_STATE_CONDITIONAL)
    result = functional_coverage(flagged, truth)
    assert result["retained_only"].all()
    assert result["n"].sel(subset="unflagged") == 0
    assert np.isnan(result["rms_z"].sel(subset="unflagged").item())
    assert np.isfinite(result["rms_z"].sel(subset="all").item())

    # The invented "retained_only" scope is no longer special; complete_native is complete.
    for scope in ("retained_only", "complete_native"):
        assert not functional_coverage(draws.assign_attrs(uncertainty_scope=scope), truth)[
            "retained_only"
        ].any()

    per_functional = draws.assign_coords(
        uncertainty_scope=("country", ["complete_native", RETAINED_STATE_CONDITIONAL, "complete_native"])
    )
    per_functional.attrs.clear()
    with pytest.warns(UserWarning, match="Groups overlap"):
        result = functional_coverage(
            per_functional, truth, groups={"B": ["B"], "AC": ["A", "C"], "ABC": ["A", "B", "C"]}
        )
    assert result["retained_only"].values.tolist() == [True, False, True]


def test_stacked_sample_dimension():
    rng = np.random.default_rng(8)
    draws = xr.DataArray(
        rng.normal(size=(300, 2)),
        dims=("sample", "country"),
        coords={"country": ["A", "B"]},
        attrs={"uncertainty_scope": "complete"},
    )
    result = functional_coverage(draws, _truth([0.0, 0.0], labels=["A", "B"]), sample_dims=("sample",))
    assert result["sd"].sel(country="A") == pytest.approx(draws.sel(country="A").std(ddof=1).item())


def test_wilson_interval_known_values():
    result = wilson_interval(xr.DataArray(5), xr.DataArray(10), confidence=0.95)
    assert result["proportion"].item() == 0.5
    assert result["lower"].item() == pytest.approx(0.2366, abs=1e-3)
    assert result["upper"].item() == pytest.approx(0.7634, abs=1e-3)
    assert np.isnan(wilson_interval(xr.DataArray(0), xr.DataArray(0))["lower"].item())


def test_input_validation():
    draws = _draws(np.random.default_rng(9).normal(size=(2, 20, 2)), labels=["A", "B"])
    truth = _truth([0.0, 0.0], labels=["A", "B"])

    with pytest.raises(ValueError, match="requires prior_draws"):
        functional_coverage(draws, truth, min_sd_fraction_of_prior=0.1)
    with pytest.raises(ValueError, match="intervals"):
        functional_coverage(draws, truth, intervals=(1.0,))
    with pytest.raises(ValueError, match="not in 'country'"):
        functional_coverage(draws, truth, groups={"X": ["A", "Z"]})
    with pytest.raises(ValueError, match="no members"):
        functional_coverage(draws, truth, groups={"X": []})
    with pytest.raises(ValueError, match="sample dimensions"):
        functional_coverage(draws.rename(chain="a", draw="b"), truth)
    with pytest.raises(ValueError, match="two draws"):
        functional_coverage(draws.isel(chain=[0], draw=[0]), truth)
    with pytest.raises(ValueError, match="no 'region' dimension"):
        functional_coverage(draws, truth, functional_dim="region")
    with pytest.raises(ValueError):  # truth on different countries
        functional_coverage(draws, _truth([0.0, 0.0], labels=["A", "C"]))


def _sector_draws(values, sectors=("energy", "waste")):
    return xr.DataArray(
        values,
        dims=("chain", "draw", "country", "sector"),
        coords={"country": ["FRA", "DEU"], "sector": list(sectors)},
        attrs={"uncertainty_scope": "complete"},
    )


def test_truth_missing_a_sector_label_raises_before_summing():
    draws = _sector_draws(np.random.default_rng(10).normal(size=(2, 20, 2, 2)))
    full = xr.DataArray(
        np.ones((2, 2)),
        dims=("country", "sector"),
        coords={"country": ["FRA", "DEU"], "sector": ["energy", "waste"]},
    )
    with pytest.raises(ValueError, match="missing from truth.*waste"):
        functional_coverage(draws, full.sel(sector=["energy"]), sum_dims=("sector",))
    extra = full.reindex(sector=["energy", "waste", "transport"], fill_value=0.0)
    with pytest.raises(ValueError, match="not in draws.*transport"):
        functional_coverage(draws, extra, sum_dims=("sector",))
    with pytest.raises(ValueError, match="truth dimensions"):
        functional_coverage(draws, full.sum("sector"))  # pre-summed, but sector is not in sum_dims


def test_truth_in_a_different_order_is_reindexed():
    rng = np.random.default_rng(11)
    draws = _sector_draws(rng.normal(size=(2, 30, 2, 2)))
    truth = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("country", "sector"),
        coords={"country": ["FRA", "DEU"], "sector": ["energy", "waste"]},
    )
    shuffled = truth.sel(country=["DEU", "FRA"], sector=["waste", "energy"]).transpose("sector", "country")
    expected = functional_coverage(draws, truth, sum_dims=("sector",))
    result = functional_coverage(draws, shuffled, sum_dims=("sector",))
    xr.testing.assert_identical(result, expected)
    assert result["truth"].sel(country="FRA").item() == 3.0


@pytest.mark.parametrize("groups", [None, {"AB": ["A", "B"]}])
def test_nan_draw_makes_the_functional_unscorable_on_both_paths(groups):
    values = np.random.default_rng(12).normal(size=(2, 40, 2))
    values[1, 7, 1] = np.nan  # one NaN draw in member B
    result = functional_coverage(
        _draws(values, labels=["A", "B"]), _truth([0.0, 0.0], labels=["A", "B"]), groups=groups
    )
    bad = "B" if groups is None else "AB"
    good = "A" if groups is None else "AB"
    assert result["nan_draws"].sel(country=bad)
    for name in ("mean", "sd", "z", "pit"):
        assert np.isnan(result[name].sel(country=bad).item())
    assert not result["in_interval"].sel(country=bad).any()
    assert result["excluded"].sel(country=bad)
    assert result["n_unscored"] == 1
    if groups is None:
        assert not result["nan_draws"].sel(country=good)
        assert np.isfinite(result["z"].sel(country=good).item())
        assert result["n"].sel(subset="all") == 1
    else:
        assert result["n"].sel(subset="all") == 0


def test_missing_scope_raises_by_default_and_can_be_relaxed():
    draws = _draws(np.random.default_rng(13).normal(size=(2, 20, 2)))
    draws.attrs.clear()
    truth = _truth([0.0, 0.0])
    with pytest.raises(ValueError, match="no uncertainty_scope.*assign_attrs.*require_scope=False"):
        functional_coverage(draws, truth)
    with pytest.warns(UserWarning, match="no uncertainty_scope"):
        result = functional_coverage(draws, truth, require_scope=False)
    assert not result["retained_only"].any()
    # A declared scope, attribute or coordinate, neither warns nor raises.
    draws.attrs["uncertainty_scope"] = "complete"
    functional_coverage(draws, truth, require_scope=True)
    coordinate = draws.copy()
    coordinate.attrs.clear()
    coordinate = coordinate.assign_coords(uncertainty_scope=("country", ["complete", "complete"]))
    functional_coverage(coordinate, truth, require_scope=True)


def test_overlapping_groups_warn_but_disjoint_groups_do_not(recwarn):
    draws = _draws(np.random.default_rng(14).normal(size=(2, 20, 3)), labels=["A", "B", "C"])
    truth = _truth([0.0, 0.0, 0.0], labels=["A", "B", "C"])
    functional_coverage(draws, truth, groups={"AB": ["A", "B"], "C": ["C"]})
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    with pytest.warns(UserWarning, match="Groups overlap on \\['B'\\]"):
        functional_coverage(draws, truth, groups={"AB": ["A", "B"], "BC": ["B", "C"]})


def test_prior_draws_need_two_draws_and_finite_sds_for_the_relative_floor():
    rng = np.random.default_rng(15)
    labels = ["FRA", "LUX"]
    draws = _draws(rng.normal(size=(2, 200, 2)) * np.array([1.0, 1e-6]), labels=labels)
    truth = _truth([0.0, 0.0], labels=labels)
    prior = _draws(rng.normal(size=(2, 200, 2)), labels=labels)

    with pytest.raises(ValueError, match="two prior draws"):
        functional_coverage(
            draws, truth, min_sd_fraction_of_prior=0.01, prior_draws=prior.isel(chain=[0], draw=[0])
        )

    nan_prior = prior.copy()
    nan_prior[0, 3, 1] = np.nan  # one NaN prior draw for LUX, the functional the floor should catch
    with pytest.raises(ValueError, match=r"finite prior SD.*\['LUX'\]"):
        functional_coverage(draws, truth, min_sd_fraction_of_prior=0.01, prior_draws=nan_prior)
    # Without the relative floor the NaN prior SD is only reported.
    reported = functional_coverage(draws, truth, prior_draws=nan_prior)
    assert np.isnan(reported["prior_sd"].sel(country="LUX").item())
    # The absolute floor still works alongside it, and the clean prior floors LUX as intended.
    assert functional_coverage(draws, truth, min_sd=1e-3, prior_draws=nan_prior)["sd_below_floor"].sel(
        country="LUX"
    )
    floored = functional_coverage(draws, truth, min_sd_fraction_of_prior=0.01, prior_draws=prior)
    assert floored["sd_below_floor"].values.tolist() == [False, True]


def test_prior_nan_is_ignored_where_the_posterior_is_unscorable():
    rng = np.random.default_rng(16)
    values = rng.normal(size=(2, 50, 2))
    values[0, 0, 1] = np.nan
    prior = rng.normal(size=(2, 50, 2))
    prior[0, 0, 1] = np.nan
    result = functional_coverage(
        _draws(values), _truth([0.0, 0.0]), min_sd_fraction_of_prior=0.01, prior_draws=_draws(prior)
    )
    assert result["nan_draws"].values.tolist() == [False, True]


def test_scalar_scope_coordinate_and_string_scopes():
    rng = np.random.default_rng(17)
    draws = _draws(rng.normal(size=(2, 50, 2)), labels=["A", "B"])
    draws.attrs.clear()
    truth = _truth([0.0, 0.0], labels=["A", "B"])

    scalar = draws.assign_coords(uncertainty_scope=RETAINED_STATE_CONDITIONAL)
    result = functional_coverage(scalar, truth)  # require_scope defaults to True: no warning, no error
    assert result["retained_only"].values.tolist() == [True, True]
    assert not functional_coverage(draws.assign_coords(uncertainty_scope="complete_native"), truth)[
        "retained_only"
    ].any()

    # A bare string is one scope, not a container for a substring test.
    only = draws.assign_attrs(uncertainty_scope="only")
    assert not functional_coverage(only, truth, retained_only_scopes="retained_only")["retained_only"].any()
    assert functional_coverage(only, truth, retained_only_scopes="only")["retained_only"].all()

    with pytest.raises(ValueError, match="attribute.*coordinate"):
        functional_coverage(scalar.assign_attrs(uncertainty_scope="complete_native"), truth)
    per_functional = draws.assign_coords(uncertainty_scope=("country", ["complete_native"] * 2))
    with pytest.raises(ValueError, match="not in 'country'"):
        functional_coverage(per_functional, truth, groups={"X": ["A", "Z"]})


def test_per_sector_scope_flags_the_sector_total():
    rng = np.random.default_rng(18)
    draws = _sector_draws(rng.normal(size=(2, 50, 2, 2)))
    draws.attrs.clear()
    scope = xr.DataArray(
        [["complete_native", RETAINED_STATE_CONDITIONAL], ["complete_native", "complete_native"]],
        dims=("country", "sector"),
    )
    draws = draws.assign_coords(uncertainty_scope=scope)
    truth = xr.zeros_like(draws.isel(chain=0, draw=0, drop=True)).reset_coords(drop=True)
    result = functional_coverage(draws, truth, sum_dims=("sector",))
    assert result["retained_only"].sel(country=["FRA", "DEU"]).values.tolist() == [True, False]
    grouped = functional_coverage(draws, truth, sum_dims=("sector",), groups={"EU": ["FRA", "DEU"]})
    assert bool(grouped["retained_only"].sel(country="EU"))


def test_truth_already_summed_over_sum_dims():
    rng = np.random.default_rng(19)
    draws = _sector_draws(rng.normal(size=(2, 40, 2, 2)))
    truth = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("country", "sector"),
        coords={"country": ["FRA", "DEU"], "sector": ["energy", "waste"]},
    )
    expected = functional_coverage(draws, truth, sum_dims=("sector",), groups={"EU": ["FRA", "DEU"]})
    presummed = functional_coverage(
        draws, truth.sum("sector"), sum_dims=("sector",), groups={"EU": ["FRA", "DEU"]}
    )
    xr.testing.assert_identical(presummed, expected)
    assert presummed["truth"].sel(country="EU").item() == 10.0


def _time_draws(rng, n_times=3):
    values = rng.normal(size=(2, 200, 4, n_times))
    return xr.DataArray(
        values,
        dims=("chain", "draw", "country", "time"),
        coords={"country": list("ABCD"), "time": np.arange(n_times)},
        attrs={"uncertainty_scope": "complete_native"},
    )


def test_extra_dimensions_are_pooled_unless_kept():
    rng = np.random.default_rng(20)
    draws = _time_draws(rng)
    truth = xr.zeros_like(draws.isel(chain=0, draw=0, drop=True))
    truth[:, 1] = 100.0  # every functional at time 1 misses badly

    pooled = functional_coverage(draws, truth)
    assert pooled["z"].dims == ("country", "time")
    assert pooled["n"].sel(subset="all") == 12  # 4 countries x 3 times, each one trial
    assert pooled["coverage"].sel(subset="all", interval=0.95) == pytest.approx(8 / 12)

    by_time = functional_coverage(draws, truth, aggregate_by=("time",))
    assert by_time["n"].dims == ("subset", "time")
    assert by_time["n"].sel(subset="all").values.tolist() == [4, 4, 4]
    assert by_time["coverage"].sel(subset="all", interval=0.95).values.tolist() == [1.0, 0.0, 1.0]
    assert by_time["rms_z"].sel(subset="all", time=1) > 50
    # Per-functional variables are unchanged by aggregate_by.
    xr.testing.assert_identical(by_time["z"], pooled["z"])

    by_country = functional_coverage(draws, truth, aggregate_by=("country",))
    assert by_country["n"].sel(subset="all").values.tolist() == [3, 3, 3, 3]

    with pytest.raises(ValueError, match="aggregate_by"):
        functional_coverage(draws, truth, aggregate_by=("sector",))


def test_dask_inputs_match_numpy():
    pytest.importorskip("dask")
    rng = np.random.default_rng(21)
    draws = _time_draws(rng)
    prior = _time_draws(rng) * 3.0
    truth = xr.zeros_like(draws.isel(chain=0, draw=0, drop=True))
    kwargs = dict(groups={"AB": ["A", "B"], "CD": ["C", "D"]}, min_sd_fraction_of_prior=0.01, min_sd=1e-6)

    expected = functional_coverage(draws, truth, prior_draws=prior, **kwargs)
    result = functional_coverage(
        draws.chunk({"draw": 50, "time": 1}),
        truth.chunk({"time": 1}),
        prior_draws=prior.chunk({"draw": 50}),
        **kwargs,
    )
    for name in result.data_vars:
        assert not hasattr(result[name].data, "dask"), name
    xr.testing.assert_allclose(result, expected)
