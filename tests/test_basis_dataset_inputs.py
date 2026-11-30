"""Dataset basis orchestration preserves scientific weights and retained flux."""


import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from openghg_inversions.basis import (
    basis_functions_from_flat_basis,
    basis_weights_from_data,
    bucket_basis_from_weights,
    prepare_basis,
    quadtree_basis_from_weights,
    region_constrained_basis_from_weights,
)
from openghg_inversions.native_flux import resolve_runtime_flux


def _inputs():
    coords = {"lat": [50., 51., 52., 53.], "lon": [0., 1., 2., 3.],
              "time": pd.date_range("2020-01-01", periods=2)}
    flux = xr.DataArray(da.ones((4, 4, 2), chunks=(2, 2, 1)),
                        dims=("lat", "lon", "time"), coords=coords, name="flux")
    sources = {"a": flux.to_dataset(), "b": (flux * 7).to_dataset()}
    scale = xr.DataArray([1., 7.], dims="source", coords={"source": ["a", "b"]})
    # Response-only site data: generated weights never read ``fp`` or native flux.
    sites = {
        name: xr.Dataset({"fp_x_flux": footprint * 8, "fp_x_flux_sectoral": footprint * scale})
        for name, footprint in (("A", flux * 2), ("B", flux * 4))
    }
    return sites, sources


@pytest.mark.parametrize("split_by_sectors", [False, True])
def test_dataset_weights_use_all_selected_sources_and_retain_all_flux(split_by_sectors):
    sites, sources = _inputs()
    weights = basis_weights_from_data(sites, multisector=split_by_sectors)
    # Mean over four pooled observations of |8 * fp|, with fp = 2 at A and 4 at B.
    np.testing.assert_array_equal(weights, np.full((4, 4), 24.))
    assert not isinstance(weights.data, da.Array)
    assert isinstance(sources["a"].flux.data, da.Array)
    labels = xr.ones_like(weights, dtype=int)
    retained = basis_functions_from_flat_basis(
        flux=resolve_runtime_flux(sources, split_by_sectors=split_by_sectors), basis_flat=labels)
    assert isinstance(retained.flux.data, da.Array)
    if split_by_sectors:
        assert list(retained.flux.source.values) == ["a", "b"]
        np.testing.assert_array_equal(retained.flux.sel(source="b"), np.full((4, 4, 2), 7.))
    else:
        np.testing.assert_array_equal(retained.flux, np.full((4, 4, 2), 8.))


@pytest.mark.parametrize("algorithm", ["quadtree", "weighted", "region_constrained"])
def test_dataset_generated_basis_matches_array_kernel(algorithm):
    sites, sources = _inputs()
    weights = basis_weights_from_data(sites, multisector=True)
    classes = xr.ones_like(weights, dtype=int)
    kwargs = {"nbasis": 4}
    if algorithm == "quadtree":
        expected = quadtree_basis_from_weights(weights, "2020-01-01", "TEST", seed=1, **kwargs)
    elif algorithm == "weighted":
        expected = bucket_basis_from_weights(weights, "2020-01-01", "TEST",
                                             landsea_classes=classes, **kwargs)
    else:
        expected = region_constrained_basis_from_weights(weights, "2020-01-01", "TEST",
                                                         region_classes=classes, **kwargs)
    actual = prepare_basis(
        site_data=sites, runtime_flux=resolve_runtime_flux(sources, split_by_sectors=True),
        multisector=True, domain="TEST", start_date="2020-01-01",
        nbasis=4, basis_algorithm=algorithm, landsea_classes=classes, region_classes=classes)
    xr.testing.assert_equal(actual.flat_basis(), expected.squeeze("time", drop=True))
    assert list(actual.flux.source.values) == ["a", "b"]
    assert isinstance(actual.flux.data, da.Array)


def test_dataset_saved_basis_uses_runtime_flux_and_source_order(tmp_path):
    sites, sources = _inputs()
    classes = xr.ones_like(sources["a"].flux.isel(time=0, drop=True), dtype=int).compute()
    generated = prepare_basis(
        site_data=sites, runtime_flux=resolve_runtime_flux(sources, split_by_sectors=True),
        multisector=True, domain="TEST", start_date="2020-01-01",
        nbasis=2, basis_algorithm="region_constrained", region_classes=classes)
    path = tmp_path / "basis.nc"
    generated.save(path)
    runtime = {"b": sources["b"] * 3, "a": sources["a"] * 5}
    loaded = prepare_basis(
        site_data=sites, runtime_flux=resolve_runtime_flux(runtime, split_by_sectors=True),
        multisector=True, domain="TEST", start_date="2020-01-01", nbasis=2, basis_path=path)
    xr.testing.assert_equal(loaded.flat_basis(), generated.flat_basis())
    xr.testing.assert_equal(loaded.flux, resolve_runtime_flux(runtime, split_by_sectors=True))
    assert list(loaded.flux.source.values) == ["b", "a"]
    assert isinstance(loaded.flux.data, da.Array)


def test_prepare_basis_binds_labelled_partition_layers_in_flux_source_order():
    """Select supplied layers by label and keep the runtime source order."""
    _, sources = _inputs()
    flux = resolve_runtime_flux(sources, split_by_sectors=True)
    first = xr.ones_like(flux.isel(source=0, time=0, drop=True), dtype=int).compute()
    second = first.where(first.lon < 2, 2)
    partition = xr.concat([second, first, first], dim=xr.IndexVariable("source", ["b", "a", "extra"]))
    prepared = prepare_basis(
        site_data={}, runtime_flux=flux, domain="TEST", start_date="2020-01-01",
        nbasis=2, basis_partition=partition,
    )
    assert list(prepared.operator.basis_matrix.indexes["region"]) == [("a", 0), ("b", 0), ("b", 1)]
    assert isinstance(prepared.flux.data, da.Array)

    with pytest.raises(ValueError, match=r"missing runtime flux sources: \['b'\]"):
        basis_functions_from_flat_basis(flux=flux, basis_flat=partition.sel(source=["a", "extra"]))


def test_source_indexed_partition_requires_source_resolved_flux():
    """A shared prior's total flux cannot bind separate source layers."""
    _, sources = _inputs()
    total = resolve_runtime_flux(sources, split_by_sectors=False)
    layer = xr.ones_like(total.isel(time=0, drop=True), dtype=int).compute()
    partition = xr.concat([layer, layer], dim=xr.IndexVariable("source", ["a", "b"]))
    with pytest.raises(ValueError, match="needs source-resolved flux"):
        basis_functions_from_flat_basis(flux=total, basis_flat=partition)


@pytest.mark.parametrize("empty_inner", [False, True])
def test_dataset_fixed_outer_matches_label_composition(empty_inner):
    sites, sources = _inputs()
    outer = xr.DataArray([[0, 0, 2, 2], [0, 1, 1, 2], [0, 1, 1, 2], [0, 0, 2, 2]],
                         dims=("lat", "lon"), coords={"lat": sources["a"].lat, "lon": sources["a"].lon},
                         name="region", attrs={"inner_region_label": 1})
    if empty_inner:
        sites = {key: dataset.where(outer != 1, 0.) for key, dataset in sites.items()}
    actual = prepare_basis(
        site_data=sites, runtime_flux=resolve_runtime_flux(sources, split_by_sectors=True),
        multisector=True, domain="TEST", start_date="2020-01-01",
        nbasis=1, basis_algorithm="region_constrained", region_classes=xr.ones_like(outer),
        fix_outer_regions=True, outer_regions=outer, allow_empty_inner_region=empty_inner)
    expected = outer + 1
    if not empty_inner:
        expected = expected.where(outer != 1, 4)
    xr.testing.assert_equal(actual.flat_basis(), expected.rename("basis"))
    assert isinstance(actual.flux.data, da.Array)



def test_dataset_region_constrained_requires_classes():
    sites, sources = _inputs()
    with pytest.raises(ValueError, match="region_classes must be supplied"):
        prepare_basis(
            site_data=sites, runtime_flux=resolve_runtime_flux(sources), domain="TEST",
            start_date="2020-01-01", nbasis=2,
            basis_algorithm="region_constrained")


@pytest.mark.parametrize("entry_point", ["prepare", "prepare_fixed", "fixed"])
def test_unknown_algorithm_does_not_execute_borrowed_dask_graph(entry_point):
    from dask import delayed
    from openghg_inversions.basis import fixed_outer_regions_basis_from_data

    @delayed
    def must_remain_lazy():
        raise AssertionError("Invalid algorithms must not compute weights")

    sites, sources = _inputs()
    sources["a"] = sources["a"].assign(
        flux=sources["a"].flux.copy(data=da.from_delayed(
            must_remain_lazy(), shape=(4, 4, 2), dtype=float)))
    sites["A"] = sites["A"].assign(
        fp_x_flux=sites["A"].fp_x_flux.copy(data=da.from_delayed(
            must_remain_lazy(), shape=(4, 4, 2), dtype=float)))
    with pytest.raises(ValueError, match="Basis algorithm not recognised"):
        if entry_point == "fixed":
            fixed_outer_regions_basis_from_data(
                sites, sources["a"].flux, "2020-01-01", "invalid", "TEST", outer_regions=xr.DataArray())
        else:
            fixed = entry_point == "prepare_fixed"
            prepare_basis(
                site_data=sites, runtime_flux=resolve_runtime_flux(sources), domain="TEST",
                start_date="2020-01-01", nbasis=1, basis_algorithm="invalid",
                fix_outer_regions=fixed, outer_regions=xr.DataArray() if fixed else None)


@pytest.mark.parametrize("fixed_outer", [False, True])
def test_generated_kernel_key_error_is_not_relabelled(monkeypatch, fixed_outer):
    import openghg_inversions.basis._functions as functions

    sites, sources = _inputs()
    outer = xr.DataArray([[0, 0, 2, 2], [0, 1, 1, 2], [0, 1, 1, 2], [0, 0, 2, 2]],
                         dims=("lat", "lon"), coords={"lat": sources["a"].lat, "lon": sources["a"].lon},
                         name="region", attrs={"inner_region_label": 1})
    expected_error = KeyError("missing kernel input")

    def fail_kernel(*args, **kwargs):
        raise expected_error

    monkeypatch.setattr(functions, "quadtree_basis_from_weights", fail_kernel)
    with pytest.raises(KeyError) as error:
        prepare_basis(
            site_data=sites, runtime_flux=resolve_runtime_flux(sources), domain="TEST",
            start_date="2020-01-01", nbasis=1, basis_algorithm="quadtree",
            fix_outer_regions=fixed_outer, outer_regions=outer if fixed_outer else None)
    assert error.value is expected_error


@pytest.mark.parametrize("empty_inner", [False, True])
def test_fixed_outer_executes_shared_weight_graph_once(empty_inner, tmp_path):
    from dask import delayed
    from openghg_inversions.basis import fixed_outer_regions_basis_from_data

    sites, sources = _inputs()
    outer = xr.DataArray([[0, 0, 2, 2], [0, 1, 1, 2], [0, 1, 1, 2], [0, 0, 2, 2]],
                         dims=("lat", "lon"), coords={"lat": sources["a"].lat, "lon": sources["a"].lon},
                         name="region", attrs={"inner_region_label": 1})
    executions = []

    @delayed
    def shared_payload():
        executions.append(True)
        return np.ones((4, 4, 2))

    flux = sources["a"].flux.copy(data=da.from_delayed(
        shared_payload(), shape=(4, 4, 2), dtype=float))
    sources = {"a": flux.to_dataset()}
    response = flux * 2
    if empty_inner:
        response = response.where(outer != 1, 0.)
    sites = {"A": response.rename("fp_x_flux").to_dataset()}
    outer_path = tmp_path / "outer.nc"
    outer.to_dataset().to_netcdf(outer_path)
    actual = fixed_outer_regions_basis_from_data(
        sites, sources["a"].flux, "2020-01-01", "region_constrained", "TEST", nbasis=1,
        region_classes=xr.ones_like(outer), outer_regions=outer, allow_empty_inner_region=True)
    expected = outer + 1
    if not empty_inner:
        expected = expected.where(outer != 1, 4)
    xr.testing.assert_equal(actual.squeeze("time", drop=True), expected.rename("basis"))
    assert len(executions) == 1
    assert isinstance(sources["a"].flux.data, da.Array)


@pytest.mark.parametrize("fix_outer_regions", [False, True])
def test_basis_seed_reaches_the_quadtree_search(monkeypatch, fix_outer_regions):
    """The seed reaches dual annealing whether or not outer regions are fixed."""
    import openghg_inversions.basis._functions as functions

    sites, sources = _inputs()
    outer = xr.DataArray([[0, 0, 2, 2], [0, 1, 1, 2], [0, 1, 1, 2], [0, 0, 2, 2]],
                         dims=("lat", "lon"), coords={"lat": sources["a"].lat, "lon": sources["a"].lon},
                         name="region", attrs={"inner_region_label": 1})
    seeds = []

    def record_seed(grid, nbasis, seed=None):
        seeds.append(seed)
        return np.ones(grid.shape, dtype=int)

    monkeypatch.setattr(functions, "quadtree_algorithm", record_seed)
    prepare_basis(
        site_data=sites, runtime_flux=resolve_runtime_flux(sources, split_by_sectors=True),
        multisector=True, domain="TEST", start_date="2020-01-01", nbasis=2,
        basis_algorithm="quadtree", fix_outer_regions=fix_outer_regions, outer_regions=outer, seed=7,
    )
    assert seeds == [7]


def test_basis_seed_is_rejected_for_deterministic_algorithms():
    sites, sources = _inputs()
    weights = basis_weights_from_data(sites, multisector=True)
    with pytest.raises(ValueError, match="only to the quadtree"):
        prepare_basis(
            site_data=sites, runtime_flux=resolve_runtime_flux(sources, split_by_sectors=True),
            multisector=True, domain="TEST", start_date="2020-01-01", nbasis=2,
            basis_algorithm="weighted", landsea_classes=xr.ones_like(weights, dtype=int), seed=1,
        )
