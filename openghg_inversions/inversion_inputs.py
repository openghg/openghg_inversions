"""Create backend-neutral, observation-aligned inversion inputs.

``make_inv_inputs`` gathers selected per-site datasets into one ragged
``nmeasure`` dataset, validates shared state layouts, preserves site/time
labels, retains raw spatial boundary sensitivities, drops unusable rows, and
materializes core arrays. ``sites=None`` infers non-metadata entries; an
explicit empty selection is an error.
"""

import datetime as dt
import json
from collections.abc import Iterable
from typing import Any, Literal, TypeAlias

import dask
import numpy as np
import pandas as pd
import xarray as xr

from openghg_inversions.array_ops import concat_gather_datasets, to_dense

DatetimeLike: TypeAlias = str | dt.datetime | np.datetime64 | pd.Timestamp


def _validate_per_site_dimension_names(
    site_data: dict[str, xr.Dataset],
    *,
    ragged_dim: str,
) -> None:
    """Reject shared variables whose structural dimension names differ by site."""
    if len(site_data) < 2:
        return

    shared_vars = set.intersection(*(set(dataset.data_vars) for dataset in site_data.values()))
    for name in sorted(shared_vars):
        layouts = {
            site: frozenset(str(dim) for dim in dataset[name].dims if dim != ragged_dim)
            for site, dataset in site_data.items()
        }
        if len(set(layouts.values())) > 1:
            raise ValueError(
                f"Per-site variable {name!r} must use the same non-{ragged_dim} dimensions "
                f"before gathering; found {layouts!r}."
            )


def _compact_integer_index(values: np.ndarray) -> np.ndarray:
    """Remap integer indicator values to contiguous 0..N-1 positions."""
    values = np.asarray(values, dtype=int)
    if values.size == 0:
        return values

    unique_values = np.unique(values)
    return np.searchsorted(unique_values, values).astype(int)


def xr_unique_inv(da: xr.DataArray, sort: bool = True) -> xr.DataArray:
    if sort:

        def unique_inv(arr: np.ndarray) -> np.ndarray:
            _, inv = np.unique(arr, return_inverse=True)
            return inv

    else:

        def unique_inv(arr: np.ndarray) -> np.ndarray:
            inv, _ = pd.factorize(arr, sort=False)
            return inv

    return xr.apply_ufunc(unique_inv, da)


# MAKE FUNCTIONS
def make_site_indicator(site_coord: xr.DataArray) -> xr.DataArray:
    """Make site_indicator from DataArray of site names.

    For instance, the values ["TAC", "TAC", "MHD"] would be converted to
    [0, 0, 1].
    """
    return xr_unique_inv(site_coord, sort=False).rename("site_indicator")


def make_site_names(site_coord: xr.DataArray) -> xr.DataArray:
    """Make site names DataArray corresponding to site indicator."""
    _, site_names = pd.factorize(site_coord.values, sort=False)
    return xr.DataArray(site_names, dims=("nsite",), name="site_names")


def normalise_frequency(value: str | None) -> Literal["monthly"] | pd.Timedelta | None:
    """Resolve calendar periods or a positive fixed duration without observations.

    Args:
        value: ``None`` for one period, ``"monthly"`` for calendar months, or a
            pandas duration string. Bare units and uppercase ``H`` are accepted.

    Returns:
        The unchanged single/calendar-period policy or a positive fixed duration.

    Raises:
        ValueError: If a fixed duration is malformed, nonfinite, zero or negative.
    """
    if value is None:
        return None
    if value == "monthly":
        return "monthly"
    try:
        if not isinstance(value, str):
            raise ValueError("expected a frequency string")
        frequency = f"1{value}" if value.isalpha() else value
        duration = pd.to_timedelta(frequency.replace("H", "h"))
        if pd.isna(duration) or duration <= pd.Timedelta(0):
            raise ValueError("frequency must be positive")
        return duration
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid frequency {value!r}; expected 'monthly' or a positive fixed duration.") from exc


def make_period_calendar(
    time: xr.DataArray,
    freq: str | None,
    *,
    anchor_time: DatetimeLike | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Return ordinal membership and interval starts from one eager time calendar.

    Time metadata must be materialized by the caller's binding boundary. Gaps
    retain their calendar spacing; the earliest occupied interval has ordinal
    zero, while start labels retain the actual fixed-duration anchor.

    Args:
        time: Eager datetime values, one per observation. The result keeps its
            dimensions and coordinates.
        freq: ``None`` for a single period starting at the earliest time,
            ``"monthly"`` for calendar months, or a positive fixed duration
            accepted by :func:`normalise_frequency`.
        anchor_time: Optional start of the fixed-duration grid. By default the
            grid starts at the earliest time. Ignored for ``None`` and
            ``"monthly"``.

    Returns:
        ``(ordinal, starts)``, both shaped like ``time``. ``ordinal`` holds
        integer period indices with the earliest occupied period at zero.
        ``starts`` holds each row's period start as ``datetime64[ns]``: the
        earliest time for ``None``, the first of the month for ``"monthly"``,
        and the anchored interval start for fixed durations.

    Raises:
        ValueError: If ``freq`` is invalid or ``anchor_time`` is ``NaT``.
    """
    frequency = normalise_frequency(freq)
    resolved_anchor = pd.Timestamp(anchor_time) if anchor_time is not None else None
    if resolved_anchor is not None and pd.isna(resolved_anchor):
        raise ValueError("Period anchor_time must be a valid datetime, not NaT.")
    values = time.values.astype("datetime64[ns]")
    first = values.min()
    if frequency is None:
        idx = np.zeros(values.shape, dtype=int)
        starts = np.full(values.shape, first, dtype="datetime64[ns]")
    elif frequency == "monthly":
        months = values.astype("datetime64[M]")
        idx = (months - months.min()).astype(int)
        starts = months.astype("datetime64[ns]")
    else:
        anchor = resolved_anchor.to_datetime64().astype("datetime64[ns]") if resolved_anchor is not None else first
        duration = np.timedelta64(frequency.value, "ns")
        intervals = ((values - anchor) // duration).astype(int)
        starts = anchor + intervals * duration
        idx = intervals - intervals.min()
    return (
        xr.DataArray(idx, coords=time.coords, dims=time.dims),
        xr.DataArray(starts, coords=time.coords, dims=time.dims),
    )


def make_freq_indicator(
    time: xr.DataArray,
    freq: Literal["monthly"] | str,
    *,
    anchor_time: DatetimeLike | None = None,
) -> xr.DataArray:
    """Return ordinal period indices for each time (see :func:`make_period_calendar`).

    Args:
        time: Eager datetime values, one per observation.
        freq: ``"monthly"`` or a positive fixed duration.
        anchor_time: Optional start of the fixed-duration grid.

    Returns:
        Integer period indices shaped like ``time``, with the earliest occupied
        period at zero.

    Raises:
        ValueError: If ``freq`` or ``anchor_time`` is invalid.
    """
    return make_period_calendar(time, freq, anchor_time=anchor_time)[0]


def make_sigma_freq(
    time: xr.DataArray,
    freq: Literal["monthly"] | str | None = None,
    anchor_time: DatetimeLike | None = None,
) -> xr.DataArray:
    result = (
        xr.zeros_like(time).astype(int)
        if freq is None
        else make_freq_indicator(time, freq, anchor_time=anchor_time)
    )
    result = xr.apply_ufunc(_compact_integer_index, result.astype(int))
    return result.rename("sigma_freq_index")


# INVERSION INPUTS PIPELINE
# Dimensions of the native transport grid. Footprints, flux products, boundary curtains and
# particle diagnostics on these dimensions are reduced to ``H`` and ``H_bc`` before assembly.
_NATIVE_GRID_DIMS = frozenset({"lat", "lon", "height"})


def _drop_native_grid_variables(dataset: xr.Dataset, *, keep: str = "") -> xr.Dataset:
    """Drop native-grid variables except the named response, if requested.

    Inversion inputs are observation-aligned. Raw footprints (including ``fp_HiTRes``),
    boundary curtains and particle diagnostics are already represented by
    sensitivities. Coherent preparation keeps the native flux response until
    reduction. The returned shallow copy retains coordinates.
    """
    names = [
        name for name, variable in dataset.data_vars.items()
        if name != keep and _NATIVE_GRID_DIMS.intersection(variable.dims)
    ]
    return dataset.drop_vars(names)


def _drop_nan_and_compute(
    ds: xr.Dataset, drop_nan_from: Iterable[str] = ("H", "H_bc", "mf", "mf_error"),
    *, require_finite: bool = False,
) -> xr.Dataset:
    """Materialize related core payloads together, then drop unusable rows.

    The selected variables become eager before row selection so shared Dask
    dependencies execute once. Their full pre-selection payloads must fit in
    memory. Sparse payloads remain sparse; unrelated variables and auxiliary
    coordinates retain their existing eager or lazy backing. The input dataset
    is borrowed and is not modified.

    Args:
        ds: Assembled observation-aligned inversion inputs.
        drop_nan_from: Variables whose NaNs remove an ``nmeasure`` row.
            Missing names are ignored. Present names are also materialized.
            ``H_bc_anomaly`` and ``H_bc_mass`` are included when present.
            Centered inputs remove rows with NaNs or infinities in this subset.
        require_finite: Remove rows containing infinities as well as NaNs.

    Returns:
        A new dataset with core payloads materialized and invalid rows removed,
        preserving retained labels/order. Centered references are checked
        separately for finite values and equality across sites.
    """
    drop_subset = [v for v in (*drop_nan_from, "H_bc_anomaly", "H_bc_mass") if v in ds]
    # Materialize before dropna: its row mask otherwise executes shared sources
    # separately from the payloads needed by the inversion.
    to_compute: list[str] = [
        "H",
        "H_bc",
        "H_bc_anomaly",
        "H_bc_mass",
        "bc_reference",
        "_bc_references",
        "mf",
        "mf_error",
        "mf_repeatability",
        "mf_variability",
        "mf_prior_factor",
        "mf_prior_upper_level_factor",
        "bc_mod",
        "mf_mod",
    ]
    to_compute = list(dict.fromkeys(v for v in [*to_compute, *drop_subset] if v in ds))
    # Variables exclude auxiliary coordinates, which need not become eager.
    computed = dask.compute(*(ds[v].variable for v in to_compute))
    ds = ds.assign(dict(zip(to_compute, computed)))
    if "_bc_references" in ds:
        references = ds["_bc_references"].to_numpy()
        if not np.isfinite(references).all():
            raise ValueError("Centered bc_reference must be finite.")
        if not np.all(references == references[0]):
            raise ValueError("Centered bc_reference must be identical across all sites in a tracer.")
        ds = ds.drop_dims("_bc_reference_site")
    if "bc_reference" in ds and not bool(np.isfinite(ds.bc_reference).all()):
        raise ValueError("Centered bc_reference must be finite.")
    # Centered science rows share one finite-value selection at this boundary.
    if require_finite or "H_bc_anomaly" in ds:
        valid = xr.ones_like(ds.mf, dtype=bool)
        for name in drop_subset:
            finite = np.isfinite(ds[name])
            other_dims = [dim for dim in finite.dims if dim != "nmeasure"]
            valid = valid & (finite.all(other_dims) if other_dims else finite)
        ds = ds.isel(nmeasure=to_dense(valid))
    elif drop_subset:
        ds = ds.dropna(dim="nmeasure", how="any", subset=drop_subset)

    return ds


def _check_required_inv_input_vars(
    ds: xr.Dataset, fp_data: dict[str, Any], sites: list[str], required_vars: Iterable[str] = ()
) -> None:
    """Raise if concat-drop mode removed variables required by the inversion pipeline.

    Args:
        ds: Gathered inversion-input dataset after concatenation.
        fp_data: Original per-site input datasets.
        sites: Site names included in the inversion input assembly.
        required_vars: Variables that must always be present after concatenation.

    Raises:
        ValueError: If a required variable is missing from the gathered dataset.
    """
    missing_required = [var for var in required_vars if var not in ds]

    if any("H_bc" in fp_data[site] for site in sites) and "H_bc" not in ds:
        missing_required.append("H_bc")

    if missing_required:
        raise ValueError(
            "Required inversion data variables were dropped during dataset gathering: "
            f"{sorted(set(missing_required))}"
        )


def _fill_missing_optional_observation_factors(
    site_data: dict[str, xr.Dataset],
) -> dict[str, xr.Dataset]:
    """Validate column-factor pairs and zero-fill them on surface-only sites.

    Raises:
        ValueError: If a site defines only one of the two column prior-factor
            variables.
    """
    factor_names = ("mf_prior_factor", "mf_prior_upper_level_factor")
    partial_sites = {
        site: [name for name in factor_names if name in dataset]
        for site, dataset in site_data.items()
        if sum(name in dataset for name in factor_names) == 1
    }
    if partial_sites:
        raise ValueError(
            "Column observation datasets must define both `mf_prior_factor` and "
            f"`mf_prior_upper_level_factor`; partial definitions: {partial_sites!r}."
        )

    result = dict(site_data)
    for name in factor_names:
        template = next((dataset[name] for dataset in site_data.values() if name in dataset), None)
        if template is None:
            continue

        for site, dataset in result.items():
            if name in dataset:
                continue
            if "mf" not in dataset:
                continue
            updated = dataset.copy()
            factor = xr.zeros_like(updated["mf"]).astype(template.dtype).rename(name)
            factor.attrs = template.attrs.copy()
            updated[name] = factor
            result[site] = updated
    return result


def make_inv_inputs(
    fp_data: dict[str, Any],
    sites: list[str] | None = None,
    missing_data_vars: Literal["error", "drop"] = "drop",
    *, flux_response: Literal["H", "fp_x_flux", "fp_x_flux_sectoral"] = "H",
) -> xr.Dataset:
    """Create backend-neutral observation-aligned inversion inputs.

    The returned dataset contains shared observations, sensitivities, error
    terms, and site/time labels. Model-component-specific arrays are
    constructed by their owning components. Core payloads are materialized
    together before invalid observations are discarded; the full pre-selection
    core arrays must fit in memory. Other extension arrays may remain lazy.

    Args:
        fp_data: Per-site merged observations and sensitivity data.
        sites: Sites to retain. ``None`` infers all non-metadata ``fp_data``
            keys in insertion order. An explicit empty list is invalid, and
            every named site must exist in ``fp_data``.
        missing_data_vars: Policy for observation-aligned variables that are
            not present at every site. ``"drop"`` preserves the established
            OpenGHG/legacy behavior; ``"error"`` prevents extension fields
            from being discarded.
        flux_response: Use projected sensitivity for standard assembly or keep
            the native response, total or source-resolved, for coherent
            reduction. Native assembly drops rows with any non-finite value in
            the selected scientific inputs.

    Returns:
        Canonical inversion inputs aligned along ``nmeasure``.

    Raises:
        ValueError: If no sites can be inferred, the explicit selection is
            empty, a requested site is missing, required input variables are
            missing, or the selected missing-variable policy is violated.
    """
    if sites is None:
        sites = [key for key in fp_data if not key.startswith(".")]
        if not sites:
            raise ValueError("`fp_data` does not contain any non-metadata site entries.")
    elif not sites:
        raise ValueError(
            "`sites` must contain at least one site. Pass `sites=None` to infer all "
            "non-metadata sites from `fp_data`."
        )

    missing_sites = [site for site in sites if site not in fp_data]
    if missing_sites:
        raise ValueError(f"`fp_data` is missing requested site(s): {missing_sites!r}.")

    if any("bc_centering_weights" in fp_data[site] for site in sites):
        raise ValueError(
            "Supply bc_centering_weights on resolved boundary states in prepare_co2_inputs, "
            "after gathering and period expansion."
        )
    site_data = {site: fp_data[site] for site in sites}
    from openghg_inversions.boundary_sensitivity import validate_boundary_operands

    centered_sites = [validate_boundary_operands(dataset) for dataset in site_data.values()]
    if any(centered_sites) and not all(centered_sites):
        raise ValueError("Cannot mix centered and absolute per-site boundary representations.")
    reference = None
    if all(centered_sites):
        references = [dataset.bc_reference for dataset in site_data.values()]
        reference = references[0]
        if any(value.attrs["units"] != reference.attrs["units"] for value in references[1:]):
            raise ValueError("Centered bc_reference units must match across sites.")
        site_data = {site: dataset.drop_vars("bc_reference") for site, dataset in site_data.items()}
    site_data = {site: _drop_native_grid_variables(dataset, keep=flux_response) for site, dataset in site_data.items()}
    site_data = _fill_missing_optional_observation_factors(site_data)
    _validate_per_site_dimension_names(site_data, ragged_dim="time")

    try:
        ds = concat_gather_datasets(
            site_data,
            key_dim="site",
            ragged_dim="time",
            stack_dim="nmeasure",
            missing_data_vars=missing_data_vars,
            join="exact",
        )
    except xr.AlignmentError as exc:
        raise ValueError(
            "Per-site inversion inputs must have identical indexes on every non-time dimension "
            "before gathering into nmeasure."
        ) from exc

    if reference is not None:
        ds["bc_reference"] = reference
        ds["_bc_references"] = xr.concat(references, dim="_bc_reference_site")
        ds.attrs = dict(fp_data[sites[0]].attrs)
        ds.attrs["boundary_representation"] = "centered-v1"

    # Source selection and normalization can differ between sites. Retain their
    # individual facts instead of presenting the first site's attrs as universal.
    surface_provenance = {
        site: {
            key: value for key, value in fp_data[site].attrs.items()
            if key.startswith(("surface_", "boundary_")) and key != "boundary_representation"
        }
        for site in sites if "surface_transport" in fp_data[site].attrs
    }
    if surface_provenance:
        ds.attrs = {
            key: value for key, value in ds.attrs.items()
            if not key.startswith(("surface_", "boundary_")) or key == "boundary_representation"
        }
        ds.attrs["surface_preparation_provenance"] = json.dumps(surface_provenance, sort_keys=True)

    # Check the response and observation variables that the recipe will use.
    # Note that mf_prior_factor and mf_prior_upper_level_factor are only needed
    # for post-processing (and only if column data is used).
    _check_required_inv_input_vars(
        ds,
        fp_data=fp_data,
        sites=sites,
        required_vars=(flux_response, "mf", "mf_error", "mf_repeatability", "mf_variability"),
    )

    if "H_bc" in ds:
        if (
            ds["H_bc"].attrs.get("boundary_sensitivity_preparation") == "sampled-period-expansion"
            or "bc_period" in ds["H_bc"].coords
        ):
            raise ValueError("Preparation requires raw spatial H_bc, without fitted boundary periods.")
        ds["H_bc"].attrs = dict(ds["H_bc"].attrs)
        ds["H_bc"].attrs["boundary_sensitivity_preparation"] = (
            "unexpanded" if reference is not None else "raw-spatial"
        )

    return _drop_nan_and_compute(
        ds, (flux_response, "H_bc", "mf", "mf_error"), require_finite=flux_response != "H",
    )
