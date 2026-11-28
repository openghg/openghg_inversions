"""Toy oracles for the border-preserving basis-design check and its country coordinate."""

import json

import numpy as np
import pytest
import sparse
import xarray as xr

from openghg_inversions.basis.affine_flux_map import AffineFluxMap
from openghg_inversions.basis.affine_flux_map_io import AffineFluxMapArtifact
from openghg_inversions.basis.algorithms import (
    country_border_classes,
    intersect_region_class_layers,
    region_constrained_basis,
)
from openghg_inversions.basis.operators import BucketBasisOperator, MultiSourceBucketBasisOperator
from openghg_inversions.postprocessing.border_countries import (
    check_border_preserving_countries,
    co2_border_check,
    region_class_membership,
)
from openghg_inversions.postprocessing.co2_flux_outputs import co2_country_flux_outputs
from openghg_inversions.postprocessing.countries import Countries
from openghg_inversions.rhime.co2.co2_affine_output import BoundCo2AffineFluxMap

# Rows 0-2 are land: FRANCE (lon 0-1), GERMANY (lon 2-3), SPAIN (lon 4-5). Row 3 is sea.
COUNTRY_CODES = np.array([[0, 0, 1, 1, 2, 2]] * 3 + [[3] * 6])
COORDS = {"lat": [50.0, 51.0, 52.0, 53.0], "lon": np.arange(6.0)}
SECONDS_PER_YEAR = 365 * 24 * 3600


def _grid(values, name="labels"):
    return xr.DataArray(np.asarray(values), dims=("lat", "lon"), coords=COORDS, name=name)


def _membership():
    """Categorical land membership; sea cells belong to no country."""
    rows = [(COUNTRY_CODES == code).astype(float) for code in range(3)]
    return xr.DataArray(
        np.stack(rows),
        dims=("country", "lat", "lon"),
        coords={"country": ["FRANCE", "GERMANY", "SPAIN"], **COORDS},
    )


def _countries():
    dataset = xr.Dataset(
        {
            "country": (("lat", "lon"), COUNTRY_CODES),
            "name": ("ncountries", ["FRANCE", "GERMANY", "SPAIN", "OCEAN"]),
        },
        coords=COORDS,
    )
    return Countries(dataset)


# Fossil regions follow every border. Bio region 1 spans FRANCE and one GERMANY column.
FOSSIL = _grid([[1, 1, 2, 2, 3, 3]] * 3 + [[4] * 6])
BIO_CROSSING = _grid([[1, 1, 1, 2, 3, 3]] * 3 + [[4] * 6])
# A different bio basis that still follows every border: FRANCE is two regions.
BIO_PRESERVING = _grid([[1, 2, 3, 3, 4, 4]] * 3 + [[5] * 6])
# Ocean regions: land is one region (label 0) that crosses every border, sea is split in two.
OCEAN = _grid([[0] * 6] * 3 + [[1, 1, 1, 2, 2, 2]])
OCEAN_SUPPORT = _grid([[0.0] * 6] * 3 + [[1.0] * 6], name="support")


def test_multisector_crossing_rejects_country_and_names_the_sector():
    labels = {"fossil": FOSSIL, "bio": BIO_CROSSING}
    check = check_border_preserving_countries(labels, _membership())

    assert check.qualifying == ("SPAIN",)
    assert check.non_qualifying == ("FRANCE", "GERMANY")
    assert check.failing_sources("FRANCE") == ("bio",)
    assert check.failing_sources("GERMANY") == ("bio",)
    (france,) = check.failures["FRANCE"]
    # Region 1 has 9 cells, 6 in FRANCE: it leaks a third and carries all of FRANCE.
    assert (france.source, france.region) == ("bio", 1)
    assert france.leak_fraction == pytest.approx(1 / 3)
    assert france.country_fraction == pytest.approx(1.0)
    (germany,) = check.failures["GERMANY"]
    assert germany.leak_fraction == pytest.approx(2 / 3)
    assert germany.country_fraction == pytest.approx(0.5)
    # The fossil sector alone preserves every border.
    assert check.regions["FRANCE"]["fossil"] == (1,)
    assert check.regions["SPAIN"] == {"fossil": (3,), "bio": (3,)}
    attrs = check.to_attrs()
    assert json.loads(attrs["non_border_preserving_countries"]) == ["FRANCE", "GERMANY"]
    details = json.loads(attrs["border_check_details"])["FRANCE"]
    assert details["bio"]["status"] == "fails"
    assert details["bio"]["crossing_regions"][0]["region"] == 1
    assert details["fossil"]["status"] == "preserved"


def test_ocean_only_sector_does_not_disqualify_coastal_country():
    labels = {"fossil": FOSSIL, "ocean": OCEAN}
    support = {"fossil": _grid(np.ones((4, 6)), name="support"), "ocean": OCEAN_SUPPORT}
    check = check_border_preserving_countries(labels, _membership(), support)

    assert check.qualifying == ("FRANCE", "GERMANY", "SPAIN")
    assert check.exempt_sources["FRANCE"] == ("ocean",)
    assert check.regions["FRANCE"] == {"fossil": (1,), "ocean": ()}

    # The exemption follows labels and support, not the source name. Ocean flux on one
    # coastal FRANCE cell makes FRANCE depend on the land-wide ocean region 0, whose
    # support then lies wholly in FRANCE: still a whole-region sum.
    one_coast = OCEAN_SUPPORT.copy()
    one_coast[2, 0] = 1.0
    one_check = check_border_preserving_countries(labels, _membership(), {**support, "ocean": one_coast})
    assert one_check.qualifying == ("FRANCE", "GERMANY", "SPAIN")
    assert one_check.regions["FRANCE"]["ocean"] == (0,)
    # Ocean flux on coastal FRANCE and GERMANY cells makes region 0 cross their border.
    two_coasts = one_coast.copy()
    two_coasts[2, 2] = 1.0
    two_check = check_border_preserving_countries(labels, _membership(), {**support, "ocean": two_coasts})
    assert two_check.failing_sources("FRANCE") == ("ocean",)
    assert two_check.failing_sources("GERMANY") == ("ocean",)
    assert two_check.qualifying == ("SPAIN",)


def test_fractional_border_cells_pass_only_within_tolerance():
    membership = _membership()
    # One FRANCE cell is 4% GERMANY.
    membership.loc[{"country": "FRANCE", "lat": 50.0, "lon": 1.0}] = 0.96
    membership.loc[{"country": "GERMANY", "lat": 50.0, "lon": 1.0}] = 0.04
    labels = {"fossil": FOSSIL}

    strict = check_border_preserving_countries(labels, membership)
    assert strict.qualifying == ("SPAIN",)
    loose = check_border_preserving_countries(labels, membership, tolerance=0.05)
    assert loose.qualifying == ("FRANCE", "GERMANY", "SPAIN")
    # GERMANY's sliver in FRANCE's region is left out of its region sum.
    assert loose.regions["GERMANY"]["fossil"] == (2,)


def _affine_fixture(kind):
    """CO2 map with draws: explicit random U* (two sources), a one-source bucket, or a multisource bucket."""
    rng = np.random.default_rng(256)
    sources = ["fossil", "bio"]
    dims = ("lat", "lon") if kind == "bucket" else ("native_source", "lat", "lon")
    coords = {**COORDS} if kind == "bucket" else {"native_source": sources, **COORDS}
    shape = tuple(len(coords[dim]) for dim in dims)
    mean = xr.DataArray(rng.uniform(0.5, 1.5, shape), dims=dims, coords=coords, attrs={"units": "1"})
    flux = mean.copy(data=rng.uniform(-3, 3, shape))
    flux.attrs = {"units": "mol m-2 s-1"}
    if kind == "explicit":
        state = xr.Coordinates({"region": np.arange(5)})
        prolongation = xr.DataArray(
            rng.normal(size=(*shape, 5)),
            dims=(*dims, "region"),
            coords={**coords, **state},
            attrs={"units": "1"},
        )
    else:
        if kind == "bucket":
            prolongation = BucketBasisOperator(FOSSIL, state_dim="region")
        else:
            prolongation = MultiSourceBucketBasisOperator(
                {"fossil": FOSSIL, "bio": BIO_PRESERVING}, state_dim="region"
            )
        mean = mean.copy(data=np.ones(shape))  # Native scaling equals the bucket state.
        state = prolongation.basis_matrix.coords["region"].to_index()
        state = (
            xr.Coordinates.from_pandas_multiindex(state, "region")
            if kind != "bucket"
            else xr.Coordinates({"region": state})
        )
    nstate = len(state["region"])
    reference = xr.DataArray(np.ones(nstate), dims="region", coords=state, attrs={"units": "1"})
    mapping = AffineFluxMap(mean, flux, prolongation, state_dim="region")
    bound = BoundCo2AffineFluxMap(
        AffineFluxMapArtifact(mapping, "fixture", {"projection_strategy": "fixture"}, {}), reference
    )
    groups = {}
    for group, chains in {"prior": 1, "posterior": 2}.items():
        groups[group] = xr.Dataset(
            {
                "x": xr.DataArray(
                    rng.uniform(0.2, 2.0, (chains, 5, nstate)),
                    dims=("chain", "draw", "region"),
                    coords={"chain": np.arange(chains), "draw": np.arange(5), **state},
                    attrs={"units": "1"},
                )
            }
        )
    groups["/"] = xr.Dataset(
        attrs={
            "rhime_model_metadata": json.dumps({"recipe": "co2"}),
            "rhime_variable_roles": json.dumps({"flux_scale": "x"}),
        }
    )
    return bound, xr.DataTree.from_dict(groups)


def test_region_classes_used_to_build_the_basis_all_qualify():
    rng = np.random.default_rng(1)
    landsea = _grid(np.where(COUNTRY_CODES == 3, "sea", "land"), name="landsea")
    border = country_border_classes(_membership(), ["FRANCE", "GERMANY"])
    assert border.values[0].tolist() == ["FRANCE"] * 2 + ["GERMANY"] * 2 + ["OTHER"] * 2
    assert set(border.values[3]) == {"OTHER"}
    classes = intersect_region_class_layers({"landsea": landsea, "border": border})

    labels = {
        source: region_constrained_basis(_grid(rng.uniform(size=(4, 6)), name="weights"), classes, 8)
        for source in ("fossil", "bio")
    }
    assert not labels["fossil"].equals(labels["bio"])

    by_class = check_border_preserving_countries(labels, region_class_membership(classes))
    assert len(by_class.qualifying) == 4 and not by_class.failures
    by_country = check_border_preserving_countries(labels, _membership())
    assert by_country.qualifying[:2] == ("FRANCE", "GERMANY")


def test_country_border_classes_accept_chunked_sparse_membership():
    membership = _membership()
    membership = membership.copy(data=sparse.COO.from_numpy(membership.values))
    eager = country_border_classes(membership, ["FRANCE", "GERMANY"])

    chunked = country_border_classes(membership.chunk({"country": 1, "lon": 1}), ["FRANCE", "GERMANY"])

    xr.testing.assert_identical(chunked, eager)
    assert eager.values[0].tolist() == ["FRANCE"] * 2 + ["GERMANY"] * 2 + ["OTHER"] * 2


def test_inactive_cells_are_not_regions_but_count_against_a_country():
    # One FRANCE cell is inactive (-1), as in a restriction without a row there; the
    # sea row is inactive too but carries no support.
    fossil = FOSSIL.copy(data=np.where(COUNTRY_CODES == 3, -1, FOSSIL.values))
    fossil[0, 0] = -1
    support = _grid(np.where(COUNTRY_CODES == 3, 0.0, 1.0), name="support")
    check = check_border_preserving_countries({"fossil": fossil}, _membership(), {"fossil": support})

    assert check.qualifying == ("GERMANY", "SPAIN")
    assert check.failing_sources("FRANCE") == ("fossil",)
    france = check.sources["FRANCE"]["fossil"]
    assert france.inactive_fraction == pytest.approx(1 / 6)
    assert france.missed_fraction == 0.0
    # Inactive cells are never reported as a region, and FRANCE keeps its whole region.
    assert "FRANCE" not in check.failures
    assert check.regions["FRANCE"]["fossil"] == (1,)
    assert all(-1 not in regions for borders in check.regions.values() for regions in borders.values())
    details = json.loads(check.to_attrs()["border_check_details"])["FRANCE"]["fossil"]
    assert details["inactive_fraction"] == pytest.approx(1 / 6)
    assert details["crossing_regions"] == []


def test_negligible_sector_is_opt_in_reported_and_never_exact():
    labels = {"fossil": FOSSIL, "ocean": OCEAN}
    tiny = OCEAN_SUPPORT.copy()
    tiny[2, 0] = tiny[2, 2] = 1e-9  # Ocean flux in one coastal FRANCE and one GERMANY cell.
    support = {"fossil": _grid(np.ones((4, 6)), name="support"), "ocean": tiny}

    strict = check_border_preserving_countries(labels, _membership(), support)
    assert strict.qualifying == ("SPAIN",)
    assert strict.failing_sources("FRANCE") == ("ocean",)
    # The failure report shows how small the failing source is.
    assert strict.sources["FRANCE"]["ocean"].share == pytest.approx(1e-9 / 6)

    relaxed = check_border_preserving_countries(labels, _membership(), support, negligible_source_share=1e-6)
    assert relaxed.qualifying == ("FRANCE", "GERMANY", "SPAIN")
    assert relaxed.negligible_sources("FRANCE") == ("ocean",)
    assert not relaxed.exact_borders("FRANCE")
    assert relaxed.exact_borders("SPAIN")
    # The ocean region is left out of FRANCE's region sum, so FRANCE leaks a little.
    assert relaxed.leak_fraction("FRANCE") == pytest.approx(1e-9 / 6, rel=1e-6)
    attrs = relaxed.to_attrs()
    assert attrs["border_check_negligible_source_share"] == "1e-06"
    assert json.loads(attrs["border_check_details"])["FRANCE"]["ocean"]["status"] == "negligible"
    assert json.loads(attrs["border_leak_fractions"])["SPAIN"] == 0.0


@pytest.mark.parametrize("kind", ["bucket", "multisource"])
def test_co2_border_check_reads_bucket_labels_from_the_prolongation(kind):
    bound, _ = _affine_fixture(kind)

    labels, check = co2_border_check(bound, _countries())

    expected = ["total"] if kind == "bucket" else ["fossil", "bio"]
    assert list(labels) == expected
    # Both bucket bases follow every border; OCEAN is the sea region.
    assert check.qualifying == ("FRANCE", "GERMANY", "SPAIN", "OCEAN")
    if kind == "multisource":
        # In the bio basis FRANCE is two whole regions.
        assert check.regions["FRANCE"] == {"fossil": (1,), "bio": (1, 2)}


def test_co2_border_check_needs_labels_for_an_explicit_map():
    bound, _ = _affine_fixture("explicit")
    with pytest.raises(ValueError, match="basis region labels"):
        co2_border_check(bound, _countries())
    with pytest.raises(ValueError, match="keyed by the native sources"):
        co2_border_check(bound, _countries(), {"bio": BIO_CROSSING, "fossil": FOSSIL})


def test_default_support_follows_the_single_source_label_key():
    bound, _ = _affine_fixture("bucket")
    countries = _countries()

    labels, check = co2_border_check(bound, countries, {"fossil": FOSSIL})

    _, reference = co2_border_check(bound, countries, {"total": FOSSIL})
    assert list(labels) == ["fossil"]
    assert check.qualifying == reference.qualifying == ("FRANCE", "GERMANY", "SPAIN", "OCEAN")


def test_country_outputs_carry_the_border_leak_without_changing_totals(tmp_path):
    bound, trace = _affine_fixture("explicit")
    countries = _countries()
    _, check = co2_border_check(bound, countries, {"fossil": FOSSIL, "bio": BIO_CROSSING})

    plain = co2_country_flux_outputs(trace, bound, countries)
    labelled = co2_country_flux_outputs(trace, bound, countries, border_check=check)

    xr.testing.assert_identical(labelled.drop_vars("border_leak_fraction"), plain)
    leak = labelled["border_leak_fraction"]
    assert leak.dims == ("country",)
    expected = [check.leak_fraction(str(country)) for country in labelled["country"].values]
    np.testing.assert_allclose(leak.values, expected)
    # SPAIN and OCEAN are whole regions in both sources; bio region 1 crosses FRANCE/GERMANY.
    assert leak.sel(country="SPAIN").item() == leak.sel(country="OCEAN").item() == 0.0
    assert leak.sel(country="FRANCE").item() > 0 and leak.sel(country="GERMANY").item() > 0
    assert leak.attrs["border_check_tolerance"] == 0.0

    path = tmp_path / "country.nc"
    labelled.to_netcdf(path)
    with xr.open_dataset(path) as reloaded:
        xr.testing.assert_identical(reloaded.load(), labelled)


def test_country_outputs_reject_a_border_check_missing_a_country():
    bound, trace = _affine_fixture("explicit")
    countries = _countries()
    membership = countries.matrix.sel(country=["FRANCE", "SPAIN"])
    _, check = co2_border_check(
        bound, countries, {"fossil": FOSSIL, "bio": BIO_CROSSING}, membership=membership
    )

    with pytest.raises(ValueError, match="not in the border check"):
        co2_country_flux_outputs(trace, bound, countries, border_check=check)
