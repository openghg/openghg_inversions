from typing import Any, cast

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from pymc.pytensorf import floatX
import pytest
import xarray as xr
from pytensor.graph.replace import graph_replace
from pytensor.tensor.slinalg import Cholesky
from pytensor.tensor.variable import TensorVariable
from scipy.stats import multivariate_normal

from openghg_inversions.models._gaussian_observation import (
    add_aggregation_error_data,
    add_gaussian_observation_likelihood,
)
from openghg_inversions.models.additive_sigma import (
    add_additive_sigma_likelihood,
)
from openghg_inversions.models.coords import registered_model
from openghg_inversions.models.fixed_error import add_fixed_error_likelihood
from openghg_inversions.models.fixed_ou import add_fixed_ou_gaussian_likelihood
from openghg_inversions.models.site_sigma import add_site_sigma_gaussian_likelihood
from openghg_inversions.models.pollution_event import add_pollution_event_likelihood
from openghg_inversions.observation_error import ObservationCovariance, resolve_aggregation_error
from openghg_inversions.sigma import SigmaAlignment


def _add_pollution_event_likelihood(
    data: xr.Dataset,
    /,
    *,
    mu: Any,
    mu_bc: Any | None,
    sigprior: dict[str, Any],
    sigma_alignment: SigmaAlignment,
    offset: Any | None = None,
    power: dict[str, Any] | float = 1.99,
    pollution_events_from_obs: bool = False,
    no_model_error: bool = False,
    aggregation_error_mode: Any = "none",
) -> None:
    """Compose the ordinary mean and add the built-in error and distribution."""
    baseline = mu_bc
    if offset is not None:
        baseline = offset if baseline is None else baseline + offset
    mean = mu if baseline is None else mu + baseline
    add_pollution_event_likelihood(
        observations=data["mf"],
        observation_error=data["mf_error"],
        minimum_error=data["min_error"],
        aggregation_error=(
            None if aggregation_error_mode == "none"
            else resolve_aggregation_error(data, aggregation_error_mode)
        ),
        mean=mean,
        pollution_mean=mu,
        pollution_event_baseline=baseline,
        sigma_alignment=sigma_alignment,
        sigma_prior=sigprior,
        power=power,
        pollution_events_from_obs=pollution_events_from_obs,
        no_model_error=no_model_error,
    )


def _base_data() -> xr.Dataset:
    return xr.Dataset(
        {
            "mf": ("nmeasure", [1.0, 2.0, 3.0]),
            "mf_error": ("nmeasure", [0.2, 0.3, 0.4]),
            "min_error": ("nmeasure", [0.0, 0.0, 0.0]),
            "site_indicator": ("nmeasure", [0, 0, 0]),
        },
        coords={"nmeasure": np.arange(3)},
    )


def _low_rank_data() -> tuple[xr.Dataset, np.ndarray]:
    data = _base_data()
    factor = np.array([[0.5, 0.0], [0.2, 0.3], [0.0, 0.2]])
    residual = np.array([0.25, 0.27, 0.26])
    data["low_rank_factor"] = (("nmeasure", "agg_rank"), factor)
    data["diagonal_residual_variance"] = ("nmeasure", residual)
    return data, factor @ factor.T + np.diag(residual)


def _fixed_likelihood_model(data: xr.Dataset) -> pm.Model:
    aggregation_error = resolve_aggregation_error(data)
    with registered_model(coords={"nmeasure": data.coords["nmeasure"]}) as model:
        mean = pm.Data("mean", floatX(np.array([0.8, 1.7, 2.9])), dims="nmeasure")
        add_fixed_error_likelihood(
            observations=data["mf"],
            observation_error=data["mf_error"],
            aggregation_error=aggregation_error,
            mean=mean,
        )
    return model


@pytest.mark.compiled_backend
def test_low_rank_logp_matches_dense_gaussian(double_precision) -> None:
    low_rank_data, covariance = _low_rank_data()
    dense_data = _base_data()
    dense_data["aggregation_error_covariance"] = (
        ("nmeasure", "nmeasure_cov"),
        covariance,
    )
    low_rank_model = _fixed_likelihood_model(low_rank_data)
    dense_model = _fixed_likelihood_model(dense_data)
    expected = multivariate_normal.logpdf(
        low_rank_data["mf"].values,
        mean=np.array([0.8, 1.7, 2.9]),
        cov=covariance + np.diag(low_rank_data["mf_error"].values**2),
    )

    low_rank_logp = float(low_rank_model.compile_logp()(low_rank_model.initial_point()))
    dense_logp = float(dense_model.compile_logp()(dense_model.initial_point()))

    assert low_rank_logp == pytest.approx(expected, rel=1e-6)
    assert low_rank_logp == pytest.approx(dense_logp, rel=1e-6)

    expected_gradient = np.linalg.solve(
        covariance + np.diag(low_rank_data["mf_error"].values**2),
        low_rank_data["mf"].values - np.array([0.8, 1.7, 2.9]),
    )
    for model in (low_rank_model, dense_model):
        logp = pm.logp(model["y"], low_rank_data["mf"].values).sum()
        np.testing.assert_allclose(pt.grad(logp, model["mean"]).eval(), expected_gradient, rtol=1e-8)


def _fixed_covariance_data(form: str) -> tuple[xr.Dataset, str]:
    """Return prepared data and the aggregation-error mode for one covariance form."""
    data, covariance = _low_rank_data()
    if form == "dense":
        data["aggregation_error_covariance"] = (("nmeasure", "nmeasure_cov"), covariance)
        return data.assign_coords(nmeasure_cov=data.nmeasure.values), "dense"
    if form == "rank_zero":
        data = data.isel(agg_rank=slice(0, 0))
    return data, "low_rank"


def _fixed_covariance_model(
    data: xr.Dataset, mode: str, *, factor_once: bool,
) -> tuple[pm.Model, TensorVariable]:
    """Build ``y`` with a nonlinear mean, factoring the fixed covariance once or per evaluation.

    The per-evaluation reference is the graph used by likelihoods that infer
    the independent variance, given the same fixed variance as a tensor.
    """
    aggregation_error = resolve_aggregation_error(data, mode)
    with registered_model(coords={"nmeasure": data.nmeasure.values}) as model:
        x = pt.dvector("x")
        mean = pt.exp(0.5 * x) + x**2
        if factor_once:
            add_fixed_error_likelihood(
                observations=data["mf"],
                observation_error=data["mf_error"],
                aggregation_error=aggregation_error,
                mean=mean,
            )
        else:
            add_gaussian_observation_likelihood(
                observed=data["mf"].values,
                mean=mean,
                independent_variance=pt.as_tensor(data["mf_error"].values ** 2),
                aggregation_error=add_aggregation_error_data(
                    aggregation_error, data["mf"], output_dim="nmeasure",
                ),
                output_dim="nmeasure",
            )
    return model, x


def _compile_logp_and_gradient(model: pm.Model, x: TensorVariable) -> pytensor.compile.Function:
    """Compile the model log density and its gradient with respect to ``x``."""
    logp = model.logp()
    return pytensor.function([x], [logp, pt.grad(logp, x)])


@pytest.mark.compiled_backend
@pytest.mark.parametrize("form", ["dense", "low_rank", "rank_zero"])
def test_fixed_error_factored_once_matches_per_evaluation_factorization(
    double_precision, form: str,
) -> None:
    """Precomputed covariance factors give the same log density and gradient."""
    data, mode = _fixed_covariance_data(form)
    point = np.array([0.3, -0.2, 0.9])
    expected = _compile_logp_and_gradient(*_fixed_covariance_model(data, mode, factor_once=False))(point)
    actual = _compile_logp_and_gradient(*_fixed_covariance_model(data, mode, factor_once=True))(point)

    assert actual[0] == pytest.approx(expected[0], rel=1e-12)
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-10)


@pytest.mark.parametrize("form", ["dense", "low_rank"])
def test_fixed_error_logp_and_gradient_do_not_factor_the_covariance(form: str) -> None:
    """The fixed covariance is factored at construction, not at each evaluation."""
    data, mode = _fixed_covariance_data(form)

    def cholesky_count(factor_once: bool) -> int:
        function = _compile_logp_and_gradient(*_fixed_covariance_model(data, mode, factor_once=factor_once))
        return sum(
            isinstance(getattr(node.op, "core_op", node.op), Cholesky)
            for node in function.maker.fgraph.apply_nodes
        )

    assert cholesky_count(factor_once=False) > 0
    assert cholesky_count(factor_once=True) == 0


@pytest.mark.parametrize("form", ["dense", "low_rank"])
def test_fixed_error_draws_match_per_evaluation_factorization(double_precision, form: str) -> None:
    """Seeded draws of ``y`` are unchanged by factoring the covariance once."""
    data, mode = _fixed_covariance_data(form)
    point = {"x": np.array([0.3, -0.2, 0.9])}

    def draws(factor_once: bool) -> np.ndarray:
        model, x = _fixed_covariance_model(data, mode, factor_once=factor_once)
        y = graph_replace(model["y"], {x: pt.as_tensor(point["x"])})
        return pm.draw(y, draws=4, random_seed=7)

    np.testing.assert_allclose(draws(factor_once=True), draws(factor_once=False), rtol=1e-6)


def test_fixed_error_rejects_covariance_that_is_not_positive_definite() -> None:
    """A dense fixed covariance that cannot be factored fails when the model is built."""
    data = _base_data()
    covariance = xr.DataArray(
        np.full((3, 3), 10.0) - 20.0 * np.eye(3),
        dims=("nmeasure", "nmeasure_cov"),
        coords={"nmeasure": data.nmeasure.values, "nmeasure_cov": data.nmeasure.values},
    )
    aggregation_error = ObservationCovariance(
        mode="dense", marginal_variance=np.diag(covariance.values), covariance=covariance,
    )
    with registered_model(coords={"nmeasure": data.nmeasure.values}):
        with pytest.raises(ValueError, match="not positive definite"):
            add_fixed_error_likelihood(
                observations=data["mf"],
                observation_error=data["mf_error"],
                aggregation_error=aggregation_error,
                mean=pm.math.constant(np.ones(3)),
            )


def test_low_rank_likelihood_retains_observed_y_and_predictive_sampling() -> None:
    data, _ = _low_rank_data()
    model = _fixed_likelihood_model(data)

    with model:
        predictive = pm.sample_prior_predictive(draws=2, var_names=["y"])

    assert [rv.name for rv in model.observed_RVs] == ["y"]
    assert predictive.prior_predictive["y"].shape == (1, 2, 3)


def test_fixed_error_likelihood_uses_reported_and_aggregation_error_only() -> None:
    """The direct fixed-error component has no sigma or minimum-error floor."""
    data = _base_data()
    data["mf_error"] = ("nmeasure", np.array([0.0, 0.3, 0.4]))
    data["min_error"] = ("nmeasure", np.full(3, 20.0))
    aggregation_sd = np.array([0.1, 0.2, 0.3])
    data["aggregation_error_covariance"] = (
        ("nmeasure", "nmeasure_cov"),
        np.diag(aggregation_sd**2),
    )

    with registered_model(coords={"nmeasure": data.coords["nmeasure"]}) as model:
        likelihood = add_fixed_error_likelihood(
            observations=data["mf"],
            observation_error=data["mf_error"],
            aggregation_error=resolve_aggregation_error(data, "dense"),
            mean=pm.math.constant(np.ones(3)),
        )

    small_amount = 1e-12 * np.nanmean(data["mf"].values)
    independent_scale = np.maximum(np.abs(data["mf_error"].values), small_amount)
    expected = np.sqrt(independent_scale**2 + aggregation_sd**2)
    assert likelihood is model.named_vars["y"]
    assert "sigma" not in model.named_vars
    assert "min_error" not in model.named_vars
    np.testing.assert_allclose(model["epsilon"].eval(), expected)


@pytest.mark.compiled_backend
@pytest.mark.parametrize(
    ("mode", "payload_names"),
    [
        ("dense", {"aggregation_error_covariance", "observation_covariance_cholesky"}),
        (
            "low_rank",
            {
                "low_rank_factor",
                "diagonal_residual_variance",
                "observation_whitened_factor",
                "observation_whitening_scale",
                "observation_woodbury_cholesky",
            },
        ),
    ],
)
def test_aggregation_error_is_preserved_as_labelled_constant_data(
    mode: str,
    payload_names: set[str],
) -> None:
    """Every fixed aggregation term used by the graph remains inspectable."""
    data = _base_data()
    if mode == "dense":
        data["aggregation_error_covariance"] = (
            ("nmeasure", "nmeasure_cov"),
            np.diag([0.1, 0.2, 0.3]),
        )
    else:
        data, _ = _low_rank_data()

    model = _fixed_likelihood_model(data)
    with model:
        predictive = pm.sample_prior_predictive(draws=1, var_names=["y"])

    expected_names = payload_names | {"aggregation_error_marginal_variance"}
    assert expected_names.issubset(predictive.constant_data.data_vars)
    assert predictive.constant_data["aggregation_error_marginal_variance"].dims == (
        "nmeasure",
    )
    if mode == "dense":
        assert predictive.constant_data["aggregation_error_covariance"].dims == (
            "nmeasure",
            "nmeasure_cov",
        )


def test_float32_numba_multivariate_normal_draw_with_float64_warnings() -> None:
    """Dense multivariate-normal draws compile under the package's float32 startup policy.

    PyTensor before 3.3.5 dotted a float32 Cholesky factor with float64 normal
    draws in Numba when ``warn_float64`` disabled its float64 parameter upcast.
    """
    with pytensor.config.change_flags(floatX="float32", warn_float64="warn"):
        draw = pt.random.multivariate_normal(
            pt.zeros(3, dtype="float32"), pt.constant(np.eye(3, dtype="float32")),
        )
        assert pytensor.function([], draw, mode="NUMBA")().dtype == np.float32


@pytest.mark.parametrize("mode", ["dense", "low_rank"])
def test_min_error_is_a_floor_on_total_marginal_sd(mode: str) -> None:
    data = _base_data()
    data["min_error"] = ("nmeasure", np.full(3, 2.0))
    aggregation_variance = np.array([0.5, 0.6, 0.7])
    if mode == "dense":
        data["aggregation_error_covariance"] = (
            ("nmeasure", "nmeasure_cov"),
            np.diag(aggregation_variance),
        )
    else:
        data["low_rank_factor"] = (("nmeasure", "agg_rank"), np.zeros((3, 1)))
        data["diagonal_residual_variance"] = ("nmeasure", aggregation_variance)

    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )
    with registered_model(coords={"nmeasure": np.arange(3)}) as model:
        mu = pm.Data("mu_input", np.ones(3), dims="nmeasure")
        _add_pollution_event_likelihood(
            data,
            mu=mu,
            mu_bc=None,
            sigprior={"pdf": "uniform", "lower": 0.5, "upper": 0.5001},
            sigma_alignment=sigma_alignment,
            aggregation_error_mode=cast(Any, mode),
        )

    np.testing.assert_allclose(model.named_vars["epsilon"].eval(), 2.0)
    assert "model_error" not in model.named_vars


def test_no_model_error_uses_reported_error_without_sigma_or_minimum_floor() -> None:
    """Disabling model error uses reported errors and excludes unused sigma variables."""
    data = _base_data()
    data["mf_error"] = ("nmeasure", np.array([0.0, 0.3, 0.4]))
    data["min_error"] = ("nmeasure", np.full(3, 20.0))
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )
    with registered_model(coords={"nmeasure": np.arange(3)}) as model:
        mu = pm.Data("mu_input", np.ones(3), dims="nmeasure")
        _add_pollution_event_likelihood(
            data,
            mu=mu,
            mu_bc=None,
            sigprior={"pdf": "uniform", "lower": 0.1, "upper": 1.0},
            sigma_alignment=sigma_alignment,
            no_model_error=True,
        )

    small_amount = 1e-12 * np.nanmean(data["mf"].values)
    expected = np.maximum(np.abs(data["mf_error"].values), small_amount)
    np.testing.assert_allclose(model.named_vars["epsilon"].eval(), expected)
    assert "model_error" not in model.named_vars
    assert not {"sigma", "sigma_site_index", "sigma_period_index"}.intersection(model.named_vars)


def test_no_model_error_omits_unused_sigma_by_default() -> None:
    """The ordinary component omits sigma when model error is disabled."""
    data = _base_data()
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )
    with registered_model(coords={"nmeasure": np.arange(3)}) as model:
        mu = pm.Data("mu_input", np.ones(3), dims="nmeasure")
        _add_pollution_event_likelihood(
            data,
            mu=mu,
            mu_bc=None,
            sigprior={"pdf": "uniform", "lower": 0.1, "upper": 1.0},
            sigma_alignment=sigma_alignment,
            no_model_error=True,
        )

    assert "sigma" not in model.named_vars


def test_pollution_event_validation_names_malformed_input_and_owner() -> None:
    """Malformed observation errors fail at their owning likelihood boundary."""
    data = _base_data()
    data["mf_error"] = ("nmeasure", [0.2, np.nan, 0.4])
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )

    with registered_model(coords={"nmeasure": np.arange(3)}):
        pollution_mean = pm.Data("pollution_mean", np.ones(3), dims="nmeasure")
        with pytest.raises(
            ValueError,
            match="Pollution-event likelihood input 'observation_error'.*finite",
        ):
            add_pollution_event_likelihood(
                observations=data["mf"],
                observation_error=data["mf_error"],
                minimum_error=data["min_error"],
                mean=pollution_mean,
                pollution_mean=pollution_mean,
                pollution_event_baseline=None,
                sigma_alignment=sigma_alignment,
                sigma_prior={"pdf": "uniform", "lower": 0.1, "upper": 1.0},
                power=1.99,
                pollution_events_from_obs=False,
                no_model_error=False,
            )


def test_additive_sigma_validation_names_malformed_input_and_owner() -> None:
    """Malformed reported error fails before the additive component builds."""
    data = _base_data()
    malformed_error = data["mf_error"].rename(nmeasure="sample")
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )

    with registered_model(coords={"nmeasure": np.arange(3)}):
        with pytest.raises(
            ValueError,
            match="Additive-sigma likelihood input 'observation_error'.*dims",
        ):
            add_additive_sigma_likelihood(
                observations=data["mf"],
                observation_error=malformed_error,
                mean=pm.math.constant(np.ones(3)),
                additive_sigma_alignment=sigma_alignment,
                additive_sigma_prior={"pdf": "uniform", "lower": 0.1, "upper": 1.0},
            )


@pytest.mark.parametrize("component", ["pollution-event", "additive-sigma"])
def test_likelihoods_reject_reordered_observation_error_coordinates(
    component: str,
) -> None:
    """The registry rejects a conflicting observation order during registration."""
    data = _base_data()
    reordered_error = data["mf_error"].isel(nmeasure=[2, 1, 0])
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )

    with registered_model(coords={"nmeasure": np.arange(3)}):
        with pytest.raises(
            ValueError,
            match="Conflicting coord registration for 'nmeasure': values differ",
        ):
            if component == "pollution-event":
                pollution_mean = pm.Data("pollution_mean", np.ones(3), dims="nmeasure")
                add_pollution_event_likelihood(
                    observations=data["mf"],
                    observation_error=reordered_error,
                    minimum_error=data["min_error"],
                    mean=pollution_mean,
                    pollution_mean=pollution_mean,
                    pollution_event_baseline=None,
                    sigma_alignment=sigma_alignment,
                    sigma_prior={"pdf": "uniform", "lower": 0.1, "upper": 1.0},
                    power=1.99,
                    pollution_events_from_obs=False,
                    no_model_error=False,
                )
            else:
                add_additive_sigma_likelihood(
                    observations=data["mf"],
                    observation_error=reordered_error,
                    mean=pm.math.constant(np.ones(3)),
                    additive_sigma_alignment=sigma_alignment,
                    additive_sigma_prior={"pdf": "uniform", "lower": 0.1, "upper": 1.0},
                )


def test_additive_sigma_likelihood_applies_minimum_error_floor(double_precision) -> None:
    """The complete additive likelihood floors total marginal error."""
    data = _base_data()
    data["min_error"] = ("nmeasure", np.array([0.0, 1.0, 0.0]))
    aggregation_sd = np.array([0.1, 0.2, 0.3])
    data["aggregation_error_covariance"] = (
        ("nmeasure", "nmeasure_cov"),
        np.diag(aggregation_sd**2),
    )
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )
    with registered_model(coords={"nmeasure": np.arange(3)}) as model:
        add_additive_sigma_likelihood(
            observations=data["mf"],
            observation_error=data["mf_error"],
            minimum_error_floor=data["min_error"],
            aggregation_error=resolve_aggregation_error(data, "dense"),
            mean=pm.math.constant(np.ones(3)),
            additive_sigma_alignment=sigma_alignment,
            additive_sigma_prior={"pdf": "uniform", "lower": 0.5, "upper": 0.500001},
        )

    sigma = np.asarray(model.named_vars["sigma"].eval()).item()
    unconstrained_scale = np.sqrt(
        data["mf_error"].values ** 2
        + sigma**2
        + aggregation_sd**2
    )
    expected_scale = np.maximum(unconstrained_scale, data["min_error"].values)
    # epsilon is evaluated at the session floatX (float32 by default), so the
    # comparison with the float64 expectation must allow float32 roundoff.
    np.testing.assert_allclose(model["epsilon"].eval(), expected_scale, rtol=10 * np.finfo(np.float32).eps)


def test_additive_sigma_likelihood_omits_optional_sigma_and_minimum_error() -> None:
    """The fixed-error form has no disconnected optional variables."""
    data = _base_data()
    with registered_model(coords={"nmeasure": np.arange(3)}) as model:
        add_additive_sigma_likelihood(
            observations=data["mf"],
            observation_error=data["mf_error"],
            mean=pm.math.constant(np.ones(3)),
        )

    assert "sigma" not in model.named_vars
    assert "min_error" not in model.named_vars
    assert "Y" not in model.named_vars
    np.testing.assert_allclose(model["epsilon"].eval(), data["mf_error"].values)


def test_additive_sigma_likelihood_uses_completed_mean() -> None:
    """The installed likelihood consumes the complete recipe-owned mean."""
    data = _base_data()
    data["mf_error"] = ("nmeasure", np.full(3, 0.5))
    completed_mean = np.array([0.75, 1.5, 2.75])
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )
    with registered_model(coords={"nmeasure": np.arange(3)}) as model:
        mean = pm.Data("completed_mean", completed_mean, dims="nmeasure")
        likelihood = add_additive_sigma_likelihood(
            observations=data["mf"],
            observation_error=data["mf_error"],
            minimum_error_floor=data["min_error"],
            mean=mean,
            additive_sigma_alignment=sigma_alignment,
            additive_sigma_prior={"pdf": "uniform", "lower": 0.2, "upper": 0.200001},
        )

    assert likelihood is model.named_vars["y"]
    np.testing.assert_allclose(model.named_vars["y"].owner.inputs[-2].eval(), completed_mean)
    expected_scale = np.sqrt(
        data["mf_error"].values ** 2
        + np.squeeze(np.asarray(model.named_vars["sigma"].eval())) ** 2
    )
    np.testing.assert_allclose(model.named_vars["epsilon"].eval(), expected_scale)


def test_observation_derived_pollution_event_subtracts_complete_baseline() -> None:
    """Boundary and offset terms are both excluded from the pollution event."""
    data = _base_data()
    data["mf_error"] = ("nmeasure", np.zeros(3))
    sigma_alignment = SigmaAlignment.from_frequency(
        data["site_indicator"], frequency=None, per_site=False
    )
    with registered_model(coords={"nmeasure": np.arange(3)}) as model:
        pollution_mean = pm.Data("mu_input", np.zeros(3), dims="nmeasure")
        boundary_mean = pm.Data("mu_bc_input", np.full(3, 0.25), dims="nmeasure")
        offset = pm.Data("offset_input", np.full(3, 0.5), dims="nmeasure")
        _add_pollution_event_likelihood(
            data,
            mu=pollution_mean,
            mu_bc=boundary_mean,
            offset=offset,
            sigprior={"pdf": "uniform", "lower": 0.5, "upper": 0.500001},
            sigma_alignment=sigma_alignment,
            pollution_events_from_obs=True,
            power=2.0,
        )

    sigma = np.asarray(model.named_vars["sigma"].eval()).item()
    expected = np.abs(data["mf"].values - 0.25 - 0.5) * sigma
    np.testing.assert_allclose(model.named_vars["epsilon"].eval(), expected)


@pytest.mark.compiled_backend
@pytest.mark.parametrize("explicit_none", [False, True], ids=["omitted", "none"])
@pytest.mark.parametrize("component", ["fixed", "additive", "pollution", "site", "ou"])
def test_absent_aggregation_covariance_matches_independent_reference(
    double_precision,
    component: str,
    explicit_none: bool,
) -> None:
    """Absence adds no covariance while each component retains its mismatch policy."""
    data = _base_data().assign_coords(
        site=("nmeasure", ["A", "B", "A"]),
        time=(
            "nmeasure",
            np.array(["2020-01-01T00", "2020-01-01T00", "2020-01-01T02"], dtype="datetime64[h]"),
        ),
    )
    mean_value = np.array([0.8, 1.7, 2.9])
    covariance = np.diag(data["mf_error"].values**2)
    options = {"aggregation_error": None} if explicit_none else {}
    with registered_model(coords={"nmeasure": data.nmeasure.values}) as model:
        mean = pt.dvector("mean")
        common = dict(observations=data["mf"], observation_error=data["mf_error"], mean=mean)
        if component == "fixed":
            add_fixed_error_likelihood(**common, **options)
        elif component == "additive":
            add_additive_sigma_likelihood(
                **common, **options, fixed_model_mismatch=xr.full_like(data["mf"], 0.5),
            )
            covariance += np.eye(3) * 0.5**2
        elif component == "pollution":
            add_pollution_event_likelihood(
                **common, **options, minimum_error=data["min_error"], pollution_mean=mean,
                pollution_event_baseline=None, sigma_alignment=None, sigma_prior={},
                power=2.0, pollution_events_from_obs=False, no_model_error=True,
            )
        elif component == "site":
            add_site_sigma_gaussian_likelihood(
                **common, **options, fixed_site_amplitudes={"A": 0.5, "B": 0.5},
            )
            covariance += np.eye(3) * 0.5**2
        else:
            add_fixed_ou_gaussian_likelihood(
                **common, **options, tau_hours=4.0, fixed_site_amplitudes=0.5,
            )
            hours = np.array([0.0, 0.0, 2.0])
            same_site = np.equal.outer(data.site.values, data.site.values)
            covariance += 0.5**2 * np.exp(-np.abs(hours[:, None] - hours) / 4.0) * same_site
        logp = pm.logp(model["y"], data["mf"].values).sum()
        evaluate = pytensor.function([mean], [logp, pt.grad(logp, mean)])

    actual_logp, actual_gradient = evaluate(mean_value)
    expected = multivariate_normal.logpdf(data["mf"].values, mean=mean_value, cov=covariance)
    assert actual_logp == pytest.approx(expected, rel=1e-8)
    np.testing.assert_allclose(
        actual_gradient, np.linalg.solve(covariance, data["mf"].values - mean_value),
    )
    np.testing.assert_allclose(model["epsilon"].eval(), np.sqrt(np.diag(covariance)))
    assert not any(name.startswith("aggregation_error") for name in model.named_vars)
