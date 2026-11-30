"""Shared CO2 scientific equations and independent full/saved adapters."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import multivariate_normal
import xarray as xr

from examples.co2_handoffs import END_DATE, START_DATE, configuration, synthetic_inputs
from openghg_inversions.basis.affine_flux_map_io import save as save_affine
from openghg_inversions.rhime.co2 import inference as co2_inference
from openghg_inversions.rhime.co2.co2_affine_output import prepared_inputs_content_id
from openghg_inversions.rhime.co2.co2_affine_output import _bind_affine_flux_map
from openghg_inversions.rhime.co2.co2_outputs import (
    Co2OutputOptions, calculate_co2_products, make_co2_output, validate_co2_product_request,
)
from openghg_inversions.rhime.co2.configuration import Co2ModelConfig, _resolve_co2_sampling


def test_scientific_view_and_products_preserve_complete_trace(monkeypatch):
    """Sample groups keep separate axes and remain the caller's original tree."""
    from test_co2_staged_outputs import _components_fixture

    prepared, trace = _components_fixture()
    for name in tuple(trace.children):
        dataset = trace[name].to_dataset()
        if name.startswith("prior"):
            dataset = dataset.assign_coords(chain=[10], draw=[100, 101, 102, 103])
        else:
            reversed_draws = dataset.isel(draw=slice(None, None, -1)).assign_coords(draw=dataset.draw)
            dataset = xr.concat([dataset, reversed_draws], dim="chain").assign_coords(
                chain=[20, 30], draw=[7, 8, 9],
            )
        for variable in dataset.data_vars:
            dataset[variable].attrs["units"] = "1" if variable == "state_custom" else "ppm"
        trace[name] = dataset
    before = trace.copy(deep=True)
    view = make_co2_output(
        prepared=prepared, trace=trace, start_date=START_DATE, end_date=END_DATE, domain="EUROPE",
    )
    assert view.prepared is prepared
    assert view.idata is trace
    assert view.idata.prior.sizes["draw"] == 4
    assert view.idata.posterior.sizes["draw"] == 3
    assert set(view.idata.children) == set(trace.children)
    assert not hasattr(view, "output_spec")
    assert not hasattr(view, "source_to_sector")
    to_dataset = xr.DataTree.to_dataset

    def child_dataset_only(tree, *args, **kwargs):
        if tree is trace:
            raise AssertionError("Product calculation must not flatten the complete trace tree")
        return to_dataset(tree, *args, **kwargs)

    with monkeypatch.context() as product_checks:
        product_checks.setattr(xr.DataTree, "to_dataset", child_dataset_only)
        output = Co2OutputOptions()
        countries = validate_co2_product_request(output, prepared=prepared)
        calculate_co2_products(result=view, prepared=prepared, output=output, countries=countries)
    assert view.idata is trace
    assert view.outputs["concentration_components"].sizes["prior_draw"] == 4
    assert view.outputs["concentration_components"].sizes["draw"] == 3
    assert view.outputs["concentration_components"].sizes["prior_chain"] == 1
    assert view.outputs["concentration_components"].sizes["chain"] == 2
    np.testing.assert_allclose(
        view.outputs["basic"].modelled_prior_mean, trace.prior.mean_custom.mean(("chain", "draw")),
    )
    np.testing.assert_allclose(
        view.outputs["basic"].modelled_posterior_mean, trace.posterior.mean_custom.mean(("chain", "draw")),
    )
    xr.testing.assert_identical(trace, before)


@pytest.mark.parametrize("option", ["save_inversion_output", "output_filename_convention", "save_basis"])
def test_ordinary_output_options_reject_unrelated_standard_flags(option):
    with pytest.raises(ValueError, match="Unsupported CO2 output"):
        Co2OutputOptions.from_params({option: False})


def test_ordinary_output_options_normalize_only_their_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    options = Co2OutputOptions.from_params({"output_path": "products", "save_trace": "samples.nc"})
    assert options.output_path == tmp_path / "products"
    assert options.save_trace == tmp_path / "samples.nc"
    assert options.output_name == "rhime"


def _marginalised_outer_trace(inputs):
    """Make float32 draws and fitted constants for a two-state marginalised replay."""
    scale = xr.DataArray(
        np.array([[[.27, .9], [.28, .9], [.31, .9]]], dtype="float32"),
        dims=("chain", "draw", "region"),
        coords={"chain": [0], "draw": [0, 1, 2], "region": inputs.region},
        attrs={"units": "1"},
    )
    inner, outer = (inputs.H.isel(region=i, drop=True) for i in (0, 1))
    intercept = inputs.fixed_prior_contribution - outer * (.03 / .2) * 1.1
    mean = (
        intercept + (inner + outer * (.03 / .2)) * scale.isel(region=0, drop=True)
    ).assign_attrs(units=inputs.mf.attrs["units"])
    draws = xr.Dataset({"flux_scaling": scale, "modelled": mean})
    return xr.DataTree.from_dict({
        "/": xr.Dataset(attrs={
            "rhime_model_metadata": json.dumps({"recipe": "co2", "outer_flux_mode": "marginalise"}),
            "rhime_variable_roles": json.dumps({
                "flux_scale": "flux_scaling",
                "model_mean": "modelled",
                "pollution_concentration": "modelled",
                "concentration": "y",
                "coherent_prior_contribution": "intercept",
            }),
        }),
        "constant_data": xr.Dataset({
            "intercept": intercept,
            "marginalised_outer_flux": ("region", [False, True]),
        }, coords={"region": inputs.region}),
        "prior": draws,
        "posterior": draws,
        "posterior_predictive": xr.Dataset({"y": mean}),
    })


@pytest.mark.parametrize(
    "likelihood_kind,backend",
    [
        pytest.param(None, None, id="saved-trace"),
        pytest.param("additive_sigma", "numpyro", marks=pytest.mark.slow),
        pytest.param("fixed_ou", "pymc", marks=pytest.mark.slow),
    ],
)
def test_saved_marginalised_outer_flux_reports_only_verified_inner_totals(tmp_path, monkeypatch, likelihood_kind, backend):
    """Replay accepts a country functional with zero loading on the fitted outer state."""
    from openghg.util import molar_mass

    from openghg_inversions.array_ops import to_dense
    from openghg_inversions.postprocessing.co2_flux_outputs import co2_country_flux_outputs, co2_native_flux_outputs
    from openghg_inversions.postprocessing.countries import Countries
    from openghg_inversions.rhime.co2 import handoffs

    _, _, prepared, affine, country_path = synthetic_inputs(tmp_path)
    inputs = prepared.inv_inputs.assign_coords(basis_group=("region", ["inner", "outer"]))
    prepared = replace(prepared, rhime_inputs=replace(prepared.rhime_inputs, inv_inputs=inputs))
    with xr.open_dataset(country_path) as source:
        countries = source.load()
    countries["country"] = countries.country.copy(data=[[0, 1], [0, 1]])
    countries.to_netcdf(country_path)

    preparation = handoffs.save_preparation(
        prepared, output_dir=tmp_path / "prepared", start_date=START_DATE, end_date=END_DATE,
        domain="EUROPE", affine_artifact=affine,
    )
    if likelihood_kind is None:
        samples = handoffs.save_samples(
            preparation, _marginalised_outer_trace(inputs),
            actual_inference={"algorithm": "fixture"},
            preparation_generation=handoffs.load_preparation(preparation).generation,
            output_dir=tmp_path / "samples",
        )
    else:
        save_samples = handoffs.save_samples

        def capture_samples(manifest, trace, **kwargs):
            nonlocal fitted_trace
            fitted_trace = trace
            return save_samples(manifest, trace, **kwargs)

        fitted_trace = None
        monkeypatch.setattr(handoffs, "save_samples", capture_samples)
        params = configuration(tmp_path / "reports", country_path)
        params["model"]["outer_flux"] = {"mode": "marginalise", "outer_groups": ["outer"]}
        if likelihood_kind == "additive_sigma":
            params["likelihood"]["no_model_error"] = False
        if likelihood_kind == "fixed_ou":
            params["likelihood"] = {
                "kind": "fixed_ou", "tau_hours": 24.0,
                "site_amplitude_prior": {"pdf": "gamma", "alpha": 2.0, "beta": 3.0},
            }
        samples = handoffs.sample(
            preparation, model=Co2ModelConfig.from_params(params),
            sampling=params["sampling"], output_dir=tmp_path / "samples",
        )

    output = Co2OutputOptions(
        output_format="basic", country_file=country_path,
        paris_postprocessing_kwargs={"country_selections": ["FRANCE"]},
    )
    result = handoffs.postprocess(samples, output=output)
    if backend is not None:
        assert json.loads(result.idata.attrs["rhime_actual_inference"])["nuts_sampler"] == backend
    assert set(result.outputs) == {"basic", "country_flux", "concentration_components"}
    components = result.outputs["concentration_components"]
    shift = inputs.H.isel(region=1, drop=True) * (.03 / .2) * 1.1
    np.testing.assert_allclose(components.affine, inputs.fixed_prior_contribution - shift, rtol=0, atol=3e-5)
    np.testing.assert_allclose(components.predictive_posterior, result.idata.posterior_predictive.y)
    assert "flux_scale_posterior" not in components
    scale = result.idata.posterior.flux_scaling.isel(region=0).astype("float64").mean()
    inner_countries = Countries.from_file(country_path, country_selections=["FRANCE"])
    area = inner_countries.area_grid.sel(lon=-2.0)
    flux = affine.affine_map.flux.sel(lon=-2.0)
    expected = (flux * area).sum() * (.8 + scale - 1.1) * (365 * 24 * 3600) * molar_mass("co2")
    np.testing.assert_allclose(result.outputs["country_flux"].country_total_posterior_mean, expected)

    with pytest.raises(ValueError, match="zero loading on every marginalised outer state"):
        handoffs.postprocess(samples, output=replace(output, paris_postprocessing_kwargs=None))
    paris = replace(output, output_format="paris", output_path=tmp_path / "paris", paris_postprocessing_kwargs=None)
    if backend is None:
        with pytest.raises(ValueError, match="conditioning data are missing.*refit"):
            handoffs.postprocess(samples, output=paris)
    else:
        from openghg_inversions.observation_error import resolve_aggregation_error
        from openghg_inversions.rhime.co2.co2_outputs import calculate_co2_products, validate_co2_product_request
        from openghg_inversions.rhime.co2.co2_unresolved import _co2_outer_conditioning

        conditioned = handoffs.postprocess(samples, output=paris)
        saved = _co2_outer_conditioning(conditioned.idata, conditioned.prepared)
        state = conditioned.idata.posterior.flux_scaling
        epsilon = conditioned.idata.posterior.epsilon
        n = inputs.sizes["nmeasure"]
        prepared_cov = resolve_aggregation_error(inputs, prepared.aggregation_error_mode)
        base = prepared_cov.factor.values @ prepared_cov.factor.values.T
        base += np.diag(prepared_cov.diagonal_variance.values)
        fit_factor = to_dense(inputs.H).values @ saved.factor.values
        np.testing.assert_allclose(saved.observation_factor, fit_factor, rtol=1e-6)
        base += fit_factor @ fit_factor.T
        for draw in state.draw.values:
            covariance = np.linalg.inv(saved.solve.solve(np.eye(n), 0, draw))
            epsilon2 = epsilon.sel(chain=0, draw=draw).values ** 2
            if likelihood_kind == "fixed_ou":
                hours = inputs.time.values
                separation = np.abs((hours[:, None] - hours[None, :]) / np.timedelta64(1, "h"))
                amplitude = conditioned.idata.posterior.ou_site_amplitude.sel(chain=0, draw=draw).item()
                expected_cov = base + np.diag(inputs.mf_error.values ** 2) + amplitude**2 * np.exp(-separation / 24)
            else:
                expected_cov = base + np.diag(epsilon2 - np.diag(base))
            np.testing.assert_allclose(covariance, expected_cov, rtol=1e-5, atol=1e-7)
            np.testing.assert_allclose(np.diag(covariance), epsilon2, rtol=1e-5)
        assert fitted_trace is not None
        xr.testing.assert_identical(state, fitted_trace.posterior.flux_scaling)
        xr.testing.assert_identical(state, result.idata.posterior.flux_scaling)
        malformed = conditioned.idata.copy()
        constants = malformed.constant_data.to_dataset(inherit=False)
        malformed["constant_data"] = constants.assign_coords(outer_conditioning_state=[1, 0])
        with pytest.raises(ValueError, match="regression state order differs.*refit"):
            _co2_outer_conditioning(malformed, conditioned.prepared)
        with xr.open_dataset(conditioned.output_metadata["paris_flux_path"]) as flux:
            assert "Gaussian conditional approximation" in flux.attrs["outer_flux_approximation"]
            outer = flux.sel(longitude=-1.0)
            assert bool((outer.stdev_flux_total_prior > 0).all())
            assert bool((outer.stdev_flux_total_posterior > 0).all())
            assert not np.allclose(outer.flux_total_prior, outer.flux_total_posterior, atol=0.0)
        # The normal live route calculates products on the in-memory fitted trace.
        preparation_result = handoffs.load_preparation(preparation)
        in_memory = handoffs.make_co2_output(
            prepared=prepared, trace=fitted_trace, bound=conditioned.bound,
            start_date=START_DATE, end_date=END_DATE, domain=preparation_result.domain,
        )
        country_masks = validate_co2_product_request(paris, prepared=prepared, bound=in_memory.bound)
        calculate_co2_products(
            result=in_memory, prepared=prepared, output=paris, bound=in_memory.bound, countries=country_masks,
        )
        for name in ("paris_flux", "paris_concentration"):
            xr.testing.assert_allclose(
                in_memory.outputs[name].map(to_dense), conditioned.outputs[name].map(to_dense)
            )

    assert result.bound is not None
    with pytest.raises(ValueError, match="Native CO2 flux maps require posterior outer flux draws"):
        co2_native_flux_outputs(result.idata, result.bound)

    # An explicit prolongation can mix the outer state into a geographically inner cell.
    affine_map = result.bound.affine_map
    bucket = to_dense(affine_map._prolongation_array())
    outer_inner_overlap = (bucket.region == bucket.region[-1]) & (bucket.lon == -2.0)
    coupled = (bucket + outer_inner_overlap * 0.1).assign_attrs(units="1")
    bound = replace(result.bound, artifact=replace(result.bound.artifact, affine_map=replace(
        affine_map, prolongation=coupled,
    )))
    with pytest.raises(ValueError, match="zero loading on every marginalised outer state"):
        co2_country_flux_outputs(result.idata, bound, inner_countries)


@pytest.mark.parametrize("likelihood_kind", ["additive_sigma", "fixed_ou"])
@pytest.mark.parametrize("suffix", [".nc", ".zarr"])
def test_saved_copula_prior_records_the_marginals_actually_used(tmp_path, likelihood_kind, suffix):
    """Both ordinary and cached fits preserve the fitted prior in replay metadata."""
    from openghg_inversions.rhime.co2 import handoffs, prepare_co2_inputs

    if likelihood_kind == "additive_sigma":
        # Additive sigma samples with NumPyro, where gamma needs the 'jax' extra.
        pytest.importorskip("tensorflow_probability", reason="gamma under JAX needs the 'jax' extra")

    canonical, reduction, _, _, countries = synthetic_inputs(tmp_path)
    marginal = reduction.retained_mean.copy(data=np.array(["weibull", "gamma"], dtype=np.dtypes.StringDType()))
    prepared = prepare_co2_inputs(canonical, reduction, aggregation_error_rank=1, prior_marginal=marginal)
    path = tmp_path / f"prepared{suffix}"
    prepared.save(path)
    manifest = handoffs.prepare(
        prepared_path=path, output_dir=tmp_path / "prepare", start_date=START_DATE, end_date=END_DATE, domain="EUROPE",
    )
    params = configuration(tmp_path / "reports", countries)
    params["sampling"].update(draws=4, tune=4, sample_prior_predictive=0, sample_posterior_predictive=False)
    if likelihood_kind == "fixed_ou":
        params["likelihood"] = {"kind": "fixed_ou", "tau_hours": 24.0, "fixed_site_amplitudes": 0.5}
    samples = handoffs.sample(
        manifest, model=Co2ModelConfig.from_params(params), sampling=params["sampling"], output_dir=tmp_path / "sample",
    )
    replay = handoffs.postprocess(samples, output=Co2OutputOptions())

    np.testing.assert_array_equal(replay.prepared.inv_inputs.alpha_prior_marginal, marginal)
    for attrs in (replay.idata.attrs, replay.outputs["basic"].attrs):
        metadata = json.loads(attrs["rhime_model_metadata"])
        assert metadata["prior"] == "correlated arithmetic-moment Gaussian copula"
        assert metadata["prior_marginals"] == {"gamma": 1, "weibull": 1}


def test_co2_preparation_takes_the_latent_correlation_floor_explicitly(tmp_path):
    """The floor is an argument with the copula prior's range check, stored beside the marginals."""
    from openghg_inversions.rhime.co2 import prepare_co2_inputs
    from openghg_inversions.rhime.co2.co2_preparation import retained_prior_options

    canonical, reduction, _, _, _ = synthetic_inputs(tmp_path)
    marginal = reduction.retained_mean.copy(data=np.array(["weibull", "gamma"], dtype=object))
    prepared = prepare_co2_inputs(
        canonical, reduction, aggregation_error_rank=1, prior_marginal=marginal, latent_correlation_floor=1e-6
    )
    assert retained_prior_options(prepared.inv_inputs)["latent_correlation_floor"] == 1e-6
    with pytest.raises(ValueError, match="latent_correlation_floor requires prior_marginal"):
        prepare_co2_inputs(canonical, reduction, aggregation_error_rank=1, latent_correlation_floor=1e-6)
    with pytest.raises(ValueError, match=r"latent_correlation_floor must be in \(0, 0.1\]"):
        prepare_co2_inputs(
            canonical, reduction, aggregation_error_rank=1, prior_marginal=marginal, latent_correlation_floor=0.2
        )


@pytest.mark.parametrize("likelihood_kind", ["additive_sigma", "fixed_ou"])
def test_shared_inference_preserves_coherent_equations_and_products(
    tmp_path, monkeypatch, likelihood_kind,
):
    """Each inference algorithm preserves the independent coherent equations."""
    _, _, prepared, affine, countries = synthetic_inputs(tmp_path)
    prepared_before = prepared.inv_inputs.copy(deep=True)
    params = configuration(tmp_path / "full-products", countries)
    if likelihood_kind == "fixed_ou":
        params["likelihood"] = {
            "kind": "fixed_ou", "tau_hours": 24.0,
            "site_amplitude_prior": {"pdf": "gamma", "alpha": 2.0, "beta": 3.0},
        }
        # This is the CO2 family's one real multi-chain sampling check.
        params["sampling"]["chains"] = 2
    chains = params["sampling"]["chains"]
    choices = {name: params[name] for name in ("model", "likelihood")}
    model = Co2ModelConfig.from_params(choices).model_arguments()
    sampling = _resolve_co2_sampling(params, model=model)
    built_models = []
    build = co2_inference.build_co2_inference

    def capture_build(*args, **kwargs):
        built = build(*args, **kwargs)
        built_models.append(built)
        return built

    monkeypatch.setattr(co2_inference, "build_co2_inference", capture_build)
    trace, actual = co2_inference.sample_co2_inference(
        prepared, model, sampling.sampler,
        sigma_target_accept=sampling.sigma_target_accept,
        state_target_accept=sampling.state_target_accept,
    )
    assert len(built_models) == 1
    bound = _bind_affine_flux_map(affine, prepared, prepared_inputs_id=affine.prepared_inputs_id)
    result = make_co2_output(
        prepared=prepared, trace=trace, bound=bound, output_metadata={"sampler": actual},
        start_date=START_DATE, end_date=END_DATE, domain="EUROPE",
    )
    output = Co2OutputOptions(
        output_format="paris", country_file=str(countries), output_path=tmp_path / "calculated-only",
    )
    selected_countries = validate_co2_product_request(output, prepared=prepared, bound=bound)
    calculate_co2_products(
        result=result, prepared=prepared, bound=bound, countries=selected_countries, output=output,
    )
    assert {"basic", "concentration_components", "native_flux", "country_flux",
            "paris_concentration", "paris_flux"} == set(result.outputs)
    assert actual["draws"] == 12
    assert actual["chains"] == chains
    assert trace.posterior.sizes["chain"] == chains
    if likelihood_kind == "fixed_ou":
        assert actual["algorithm"] == "cached_ou_sigma_then_state_nuts"
        assert actual["nuts_sampler"] == "pymc"
        assert actual["sigma_target_accept"] == 0.8
        assert actual["state_target_accept"] == 0.9
    else:
        assert actual["algorithm"] == "nuts"
        assert actual["nuts_sampler"] == "numpyro"
        assert actual["target_accept_source"] == "pm.sample_default"
        assert "target_accept" not in actual
    assert json.loads(trace.attrs["rhime_actual_inference"]) == actual
    assert not hasattr(result, "output_spec")
    assert not hasattr(result, "source_to_sector")
    assert not hasattr(result, "model")
    assert not hasattr(result, "run_spec")
    assert not hasattr(result, "model_spec")
    assert result.start_date == START_DATE
    assert result.end_date == END_DATE
    assert str(prepared.inv_inputs.time.min().values)[:10] == "2020-01-02"
    assert str(prepared.inv_inputs.time.max().values)[:10] == "2020-01-04"
    assert not (tmp_path / "calculated-only").exists()
    xr.testing.assert_identical(prepared.inv_inputs, prepared_before)

    roles = json.loads(trace.attrs["rhime_variable_roles"])
    for group, count in (("prior", 8), ("posterior", 12)):
        draws = trace[group]
        assert draws[roles["model_mean"]].attrs["units"] == "ppm"
        assert draws[roles["flux_scale"]].attrs["units"] == "1"
        assert draws.indexes["nmeasure"].equals(prepared.inv_inputs.indexes["nmeasure"])
        assert draws.indexes["region"].equals(prepared.inv_inputs.indexes["region"])
        predictive = trace[f"{group}_predictive"][roles["concentration"]]
        assert predictive.sizes["draw"] == count
        assert predictive.indexes["nmeasure"].equals(prepared.inv_inputs.indexes["nmeasure"])
        assert np.isfinite(predictive).all()
    posterior = trace.posterior.to_dataset()
    state = posterior[roles["flux_scale"]]
    pollution = xr.dot(prepared.inv_inputs.H, state, dim="region") + prepared.inv_inputs.fixed_prior_contribution
    np.testing.assert_allclose(
        posterior[roles["pollution_concentration"]],
        pollution.transpose(*posterior[roles["pollution_concentration"]].dims), rtol=2e-6,
    )
    mean = pollution + posterior[roles["boundary_concentration"]] + posterior[roles["offset_concentration"]]
    np.testing.assert_allclose(
        posterior[roles["model_mean"]], mean.transpose(*posterior[roles["model_mean"]].dims), rtol=2e-6,
    )
    # Independent bucket lift: the first column belongs to state 0, the second to state 1.
    shift = (state - prepared.inv_inputs.alpha_prior_mean).transpose("chain", "draw", "region").values
    native_draws = affine.affine_map.flux.values * (
        affine.affine_map.native_mean.values + shift[:, :, None, :]
    )
    native = result.outputs["native_flux"]
    np.testing.assert_allclose(native.flux_total_posterior_mean.squeeze(), native_draws.mean((0, 1)), rtol=2e-6)
    np.testing.assert_allclose(native.flux_total_posterior_stdev.squeeze(), native_draws.std((0, 1)), rtol=2e-6)
    assert native.attrs["uncertainty_scope"] == "retained_state_conditional"
    assert result.outputs["concentration_components"].sizes["prior_draw"] == 8
    assert result.outputs["concentration_components"].sizes["draw"] == 12
    assert result.outputs["concentration_components"].modelled_posterior.attrs["units"] == "ppm"

    built, cached = built_models[0]
    point = built.model.initial_point()
    mean_function = built.model.compile_fn(
        built.model.replace_rvs_by_values([built.model[roles["model_mean"]]])[0],
        inputs=built.model.value_vars, on_unused_input="ignore",
    )
    factor = prepared.inv_inputs.low_rank_factor.values
    covariance = factor @ factor.T + np.diag(
        prepared.inv_inputs.diagonal_residual_variance.values + prepared.inv_inputs.mf_error.values**2
    )
    if likelihood_kind == "fixed_ou":
        assert cached is not None
        amplitude_function = built.model.compile_fn(
            built.model.replace_rvs_by_values([built.model["ou_site_amplitude"]])[0],
            inputs=built.model.value_vars, on_unused_input="ignore",
        )
        cached.shared_cache.update(cached.target.refresh(amplitude_function(point)))
        times = prepared.inv_inputs.time.values
        hours = (times[:, None] - times[None, :]) / np.timedelta64(1, "h")
        correlation = np.exp(-np.abs(hours) / 24.0)
        draw_amplitude = posterior.ou_site_amplitude.isel(chain=0, draw=0).item()
        draw_mean = posterior[roles["model_mean"]].isel(chain=0, draw=0).values
        draw_reference = multivariate_normal.logpdf(
            prepared.inv_inputs.mf.values, mean=draw_mean,
            cov=covariance + draw_amplitude**2 * correlation,
        )
        assert trace.log_likelihood.y.isel(chain=0, draw=0).item() == pytest.approx(draw_reference, abs=1e-4)
        covariance += amplitude_function(point).item()**2 * correlation
    likelihood = float(built.model.compile_logp(vars=built.model.observed_RVs)(point))
    reference = multivariate_normal.logpdf(prepared.inv_inputs.mf.values, mean=mean_function(point), cov=covariance)
    assert likelihood == pytest.approx(reference, rel=1e-5, abs=1e-4)

    assert result.outputs["paris_flux"].attrs["uncertainty_scope"] == "retained_state_conditional"
    requested_bounds = (
        np.asarray([[START_DATE, END_DATE]], dtype="datetime64[D]") - np.datetime64("1970-01-01")
    ) / np.timedelta64(1, "D")
    np.testing.assert_allclose(result.outputs["paris_flux"].time_bnds, requested_bounds)


@pytest.mark.parametrize("route", ["full", "saved"])
@pytest.mark.parametrize("likelihood_kind", ["additive_sigma", "fixed_ou"])
def test_co2_execution_adapters_forward_inference_and_preserve_trace(tmp_path, monkeypatch, route, likelihood_kind):
    """Adapters forward resolved inputs; saved output retains the supplied trace exactly."""
    from openghg_inversions.rhime.co2 import execution, handoffs
    from test_co2_handoffs import _components_fixture

    prepared, trace = _components_fixture()
    for name in tuple(trace.children):
        dataset = trace[name].to_dataset()
        if name.startswith("prior"):
            dataset = dataset.assign_coords(chain=[10], draw=[100, 101, 102, 103])
        else:
            reversed_draws = dataset.isel(draw=slice(None, None, -1)).assign_coords(draw=dataset.draw)
            dataset = xr.concat([dataset, reversed_draws], dim="chain").assign_coords(
                chain=[20, 30], draw=[7, 8, 9],
            )
        trace[name] = dataset
    params = {
        "data": {"start_date": START_DATE, "end_date": END_DATE, "domain": "EUROPE"},
        "likelihood": {"kind": likelihood_kind},
        "sampling": {"draws": 3, "tune": 2, "chains": 2, "random_seed": 17},
        "outputs": {"output_format": "none", "output_path": str(tmp_path / "unopened")},
    }
    if likelihood_kind == "fixed_ou":
        params["likelihood"].update(
            tau_hours=24.0, site_amplitude_prior={"pdf": "gamma", "alpha": 2.0, "beta": 3.0},
        )
        params["sampling"].update(sigma_target_accept=0.85, state_target_accept=0.92)
        targets = {"sigma_target_accept": 0.85, "state_target_accept": 0.92}
        sample_kwargs = {"random_seed": 17}
    else:
        params["likelihood"]["no_model_error"] = True
        params["sampling"]["target_accept"] = 0.93
        targets = {"sigma_target_accept": 0.8, "state_target_accept": 0.9}
        sample_kwargs = {"random_seed": 17, "target_accept": 0.93}
    model = Co2ModelConfig.from_params(params).model_arguments()
    actual = {"draws": 3, "chains": 2, "algorithm": "adapter-test"}
    trace.attrs["rhime_actual_inference"] = json.dumps(actual)
    calls = []

    def sample(incoming, choices, sampler, **kwargs):
        calls.append(incoming)
        xr.testing.assert_identical(incoming.inv_inputs, prepared.inv_inputs)
        assert choices == model
        assert sampler.draws == 3 and sampler.tune == 2 and sampler.chains == 2
        assert sampler.sample_kwargs == sample_kwargs
        assert sampler.nuts_sampler == ("pymc" if likelihood_kind == "fixed_ou" else "numpyro")
        assert kwargs == targets
        return trace, actual

    def forbidden(*args, **kwargs):
        pytest.fail("Execution adapters must use their declared shared inference or saved trace")

    monkeypatch.setattr(co2_inference, "build_co2_inference", forbidden)
    if route == "full":
        monkeypatch.setattr(execution, "sample_co2_inference", sample)
        for name in ("load_preparation", "save_preparation", "sample", "save_samples"):
            monkeypatch.setattr(handoffs, name, forbidden)
        result = execution.run_co2(params=params, prepared=prepared)
        assert len(calls) == 1 and calls[0] is prepared
        assert result.idata is trace
        assert result.output_metadata["sampler"] == actual
        assert not list(tmp_path.glob("**/*manifest*"))
    else:
        preparation = handoffs.save_preparation(
            prepared, output_dir=tmp_path / "prepared", **params["data"],
        )
        before = preparation.read_bytes()
        monkeypatch.setattr(handoffs, "sample_co2_inference", sample)
        saved = handoffs.sample(
            preparation, model=params, sampling=params["sampling"], output_dir=tmp_path / "samples",
        )
        record = json.loads(saved.read_text())
        assert record["actual_inference"] == actual
        assert record["preparation_generation"] == json.loads(before)["generation"]
        assert not {"artifact_identities", "input_identities"} & record.keys()
        result = handoffs.load_samples(saved)
        assert len(calls) == 1
        xr.testing.assert_identical(result.idata, trace)
        assert result.output_metadata["sampler"] == actual
        assert preparation.read_bytes() == before
    assert result.start_date == START_DATE
    assert result.end_date == END_DATE
    assert not (tmp_path / "unopened").exists()


def test_configured_full_uses_output_policy_before_sampling(tmp_path, monkeypatch):
    """Unsupported output choices fail before expensive scientific execution."""
    from openghg_inversions.rhime.co2 import run_co2

    _, _, prepared, affine, countries = synthetic_inputs(tmp_path)
    params = configuration(tmp_path / "unsupported", countries)
    params["outputs"]["output_format"] = "inv_out"

    def forbidden(*args, **kwargs):
        raise AssertionError("Unsupported output must fail before model construction")

    monkeypatch.setattr(co2_inference, "materialize_co2_inputs", forbidden)
    monkeypatch.setattr(co2_inference, "build_co2_from_materialized", forbidden)
    with pytest.raises(ValueError, match="support"):
        run_co2(params=params, prepared=prepared, affine_artifact=affine)
    assert not (tmp_path / "unsupported").exists()


def test_marginalised_country_loading_is_checked_before_sampling(tmp_path, monkeypatch):
    """An affected country mask cannot trigger a full fit or write its outputs."""
    from openghg_inversions.rhime.co2 import execution

    _, _, prepared, affine, countries = synthetic_inputs(tmp_path)
    inputs = prepared.inv_inputs.assign_coords(basis_group=("region", ["inner", "outer"]))
    prepared = replace(prepared, rhime_inputs=replace(prepared.rhime_inputs, inv_inputs=inputs))
    params = configuration(tmp_path / "rejected", countries)
    params["model"]["outer_flux"] = {"mode": "marginalise", "outer_groups": ["outer"]}

    def forbidden(*args, **kwargs):
        raise AssertionError("Country validation must precede sampling.")

    monkeypatch.setattr(execution, "sample_co2_inference", forbidden)
    with pytest.raises(ValueError, match="zero loading on every marginalised outer state"):
        execution.run_co2(params=params, prepared=prepared, affine_artifact=affine)
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("country_output", [False, True], ids=["native", "native-country"])
def test_affine_basic_requires_prior_draws_before_materialization(tmp_path, monkeypatch, country_output):
    """Conditional native summaries require both prior and posterior states."""
    from openghg_inversions.rhime.co2 import execution

    _, _, prepared, affine, countries = synthetic_inputs(tmp_path)
    params = configuration(tmp_path / "rejected", countries)
    params["sampling"]["sample_prior_predictive"] = False
    if not country_output:
        params["outputs"].pop("country_file")

    def forbidden(*args, **kwargs):
        raise AssertionError("Missing affine prior draws must fail before materialization or sampling")

    monkeypatch.setattr(co2_inference, "materialize_co2_inputs", forbidden)
    monkeypatch.setattr(co2_inference, "sample_rhime_model", forbidden)
    with pytest.raises(ValueError, match="prior draws|prior.*flux_scale|sample_prior_predictive"):
        execution.run_co2(params=params, prepared=prepared, affine_artifact=affine)
    assert not (tmp_path / "rejected").exists()


def test_configured_concentration_only_basic_accepts_no_prior_draws(tmp_path, monkeypatch):
    """The affine preflight does not require prior draws for concentration summaries."""
    from openghg_inversions.rhime.co2 import execution

    _, _, prepared, _, countries = synthetic_inputs(tmp_path)
    params = configuration(tmp_path / "concentrations", countries)
    params["model"] = {}
    params["outputs"].pop("country_file")
    params["sampling"].update(sample_prior_predictive=False, sample_posterior_predictive=False)
    state = xr.DataArray(
        prepared.inv_inputs.alpha_prior_mean.values[None, None, :] * np.asarray([.9, 1.1])[None, :, None],
        dims=("chain", "draw", "region"),
        coords={"chain": [0], "draw": [0, 1], "region": prepared.inv_inputs.region},
    )
    mean = (xr.dot(prepared.inv_inputs.H, state, dim="region") + prepared.inv_inputs.fixed_prior_contribution).transpose(
        "chain", "draw", "nmeasure",
    )
    marginal_error = np.sqrt(
        prepared.inv_inputs.mf_error**2 + prepared.inv_inputs.diagonal_residual_variance
        + (prepared.inv_inputs.low_rank_factor**2).sum("agg_rank")
    )
    trace = xr.DataTree.from_dict({"posterior": xr.Dataset({
        "flux_scaling": state, "co2_flux_contribution": mean,
        "modelled_concentration": mean, "epsilon": xr.ones_like(mean) * marginal_error,
    })})
    sampled = []

    def reference_draws(built, sampler):
        assert not sampler.sample_prior_predictive
        sampled.append(built)
        return trace

    monkeypatch.setattr(co2_inference, "sample_rhime_model", reference_draws)
    result = execution.run_co2(params=params, prepared=prepared)
    assert len(sampled) == 1
    assert result.idata is trace
    assert "prior" not in result.idata.children
    assert "native_flux" not in result.outputs
    xr.testing.assert_allclose(result.outputs["basic"].modelled_posterior_mean, mean.mean(("chain", "draw")))
    assert Path(result.output_metadata["basic_path"]).is_file()


def test_full_rejects_supplied_preparation_with_an_unrelated_saved_affine_pair(tmp_path, monkeypatch):
    """The sampled preparation must own the reconstruction, even with output off."""
    from openghg_inversions.rhime.co2 import execution
    from openghg_inversions.rhime.co2.co2_preparation import Co2PreparedInputs
    from openghg_inversions.inversion_data import PreparedInputs

    _, _, prepared, affine, countries = synthetic_inputs(tmp_path)
    source = tmp_path / "source.nc"
    companion = tmp_path / "source-affine.nc"
    prepared.save(source)
    save_affine(replace(affine, prepared_inputs_id=prepared_inputs_content_id(source)), companion)
    changed = prepared.inv_inputs.assign(alpha_prior_mean=prepared.inv_inputs.alpha_prior_mean * 1.1)
    changed.alpha_prior_mean.attrs = dict(prepared.inv_inputs.alpha_prior_mean.attrs)
    supplied = Co2PreparedInputs(
        PreparedInputs(changed, prepared.basis_functions, prepared.site_metadata),
        prepared.aggregation_error_mode, prepared.provenance,
    )
    params = configuration(tmp_path / "rejected", countries)
    params["data"]["path"] = str(source)
    params["outputs"]["output_format"] = "none"
    params["data"]["reconstruction_path"] = str(companion)

    def forbidden(*args, **kwargs):
        raise AssertionError("A conflicting prepared/affine pair must fail before inference")

    monkeypatch.setattr(co2_inference, "sample_rhime_model", forbidden)
    monkeypatch.setattr(co2_inference, "materialize_co2_inputs", forbidden)
    with pytest.raises(ValueError, match="prepar|affine|source"):
        execution.run_co2(params=params, prepared=supplied)
    assert not (tmp_path / "rejected").exists()


def test_full_rejects_bucket_affine_flux_mismatch_before_inference(tmp_path, monkeypatch):
    """In-memory full execution applies the same bucket flux check as saved pairs."""
    from openghg_inversions.rhime.co2 import execution

    _, _, prepared, affine, countries = synthetic_inputs(tmp_path)
    changed_flux = (affine.affine_map.flux * 2).assign_attrs(affine.affine_map.flux.attrs)
    altered = replace(affine, affine_map=replace(affine.affine_map, flux=changed_flux))
    params = configuration(tmp_path / "rejected", countries)
    params["outputs"]["output_format"] = "none"

    def forbidden(*args, **kwargs):
        raise AssertionError("An incompatible bucket flux must fail before inference")

    monkeypatch.setattr(co2_inference, "sample_rhime_model", forbidden)
    monkeypatch.setattr(co2_inference, "materialize_co2_inputs", forbidden)
    with pytest.raises(ValueError, match="flux"):
        execution.run_co2(params=params, prepared=prepared, affine_artifact=altered)
    assert not (tmp_path / "rejected").exists()


@pytest.mark.parametrize("invalid", ["observation-dimension", "state-dimension", "state-units"])
def test_no_output_replay_rejects_inconsistent_scientific_role_meaning(tmp_path, invalid):
    """Disabled products cannot bypass saved scientific dimensions or units."""
    from openghg_inversions.rhime.co2 import handoffs
    from test_co2_staged_outputs import _components_fixture

    prepared, trace = _components_fixture()
    for group in ("prior", "posterior"):
        for name in ("mean_custom", "emission_custom", "bc_custom", "offset_custom", "sd_custom"):
            trace[group][name].attrs["units"] = "ppm"
    if invalid == "observation-dimension":
        trace.posterior["mean_custom"] = trace.posterior.mean_custom.isel(nmeasure=0, drop=True)
    elif invalid == "state-dimension":
        trace.posterior["state_custom"] = trace.posterior.state_custom.isel(region=0, drop=True)
    else:
        trace.posterior.state_custom.attrs["units"] = "ppm"
    prep = handoffs.save_preparation(
        prepared, output_dir=tmp_path / "prep", start_date=START_DATE, end_date=END_DATE, domain="EUROPE",
    )
    # A reader owns external trace validation; live PyMC traces need no repeated check.
    with pytest.raises(ValueError, match="role|dimension|units|flux_scale"):
        sample = handoffs.save_samples(
            prep, trace, actual_inference={"draws": 3},
            preparation_generation=handoffs.load_preparation(prep).generation, output_dir=tmp_path / "sample",
        )
        handoffs.load_samples(sample)
