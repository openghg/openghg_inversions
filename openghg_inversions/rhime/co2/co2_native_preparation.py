"""Build coherent CO2 inputs from per-source native Gaussian scaling fields.

The source fields may use different kernels and amplitudes, are independent of
each other, and are reduced jointly to retained (source, region) states.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import xarray as xr

from openghg_inversions.array_ops import force_align
from openghg_inversions.basis import prepare_basis
from openghg_inversions.basis.affine_flux_map_io import AffineFluxMapArtifact
from openghg_inversions.basis.basis_functions import FluxWeightedBasis, basis_functions_from_flat_basis
from openghg_inversions.basis.covariance_products import (
    PreserveBucketProlongation,
    RetainedProjectionStrategy,
    SuppliedRestriction,
    absolute_weighted_regional_mean_restriction,
)
from openghg_inversions.basis.operators import MultiSourceBucketBasisOperator
from openghg_inversions.coherent_reduction import reduce_native_gaussian
from openghg_inversions.inversion_data import PreparedInputs
from openghg_inversions.inversion_data._surface_support import _flux_interval_offset, _time_index
from openghg_inversions.native_b_calibration import calibrate_native_b_amplitudes
from openghg_inversions.source_covariance import IndependentSourceCovariance, SourceSpatialCovariance
from openghg_inversions.native_covariance import (
    ClassMixedExponentialCovariance,
    GeodesicExponentialKernel,
    InvertibleNativeCovarianceAction,
    SeparableExponentialCovariance,
)
from openghg_inversions.utils import areagrid

from .co2_affine_output import import_explicit_affine_flux_map, produce_bucket_affine_flux_map
from .co2_preparation import Co2PreparedInputs, prepare_co2_inputs
from .temporal_aggregation import temporal_aggregation_covariance

if TYPE_CHECKING:
    from openghg_inversions.basis.options import FluxBasisOptions

    from .configuration import (
        Co2MultiSourceNativePrior, Co2NativeSourcePrior,
    )

NATIVE_SOURCE_DIM = "native_source"
"""Native source dimension of per-source fields, distinct from the retained ``source`` level."""


@dataclass(frozen=True)
class MultiSourceNativeResources:
    """File-backed inputs of a per-source native prior, read before acquisition.

    Attributes:
        class_labels: Integer class labels on ``(lat, lon)`` or
            ``(source, lat, lon)``, or ``None`` for one class per source.
        retained_regions: Retained region labels per source, as written in
            the basis partition, or ``None`` to retain every region. Each
            selection is stored sorted and without duplicates, the order in
            which the restriction numbers retained states.
        calibration_targets: Functional weights and SD targets, or ``None``.
    """

    class_labels: xr.DataArray | None = None
    retained_regions: Mapping[str, tuple[int, ...]] | None = None
    calibration_targets: xr.Dataset | None = None

    def __post_init__(self) -> None:
        """Normalize each retained-region selection to sorted unique labels."""
        if self.retained_regions is not None:
            object.__setattr__(self, "retained_regions", {
                str(source): tuple(sorted(set(labels))) for source, labels in self.retained_regions.items()
            })

    @classmethod
    def load(cls, prior: Co2MultiSourceNativePrior) -> MultiSourceNativeResources:
        """Read and check the configured class labels, retained regions and targets."""
        class_labels = None
        if prior.class_labels_path is not None:
            with xr.open_dataset(prior.class_labels_path) as dataset:
                if "class_labels" not in dataset:
                    raise ValueError(f"{prior.class_labels_path} must contain a class_labels variable.")
                class_labels = dataset["class_labels"].load()
            if not np.issubdtype(class_labels.dtype, np.integer):
                raise ValueError("Native class_labels must be integers.")
            if set(class_labels.dims) not in ({"lat", "lon"}, {"source", "lat", "lon"}):
                raise ValueError("Native class_labels must use dimensions (lat, lon) or (source, lat, lon).")
        retained = None
        if prior.retained_regions_path is not None:
            record = json.loads(Path(prior.retained_regions_path).read_text())
            if not isinstance(record, Mapping) or not all(
                isinstance(labels, list) and labels and all(type(label) is int for label in labels)
                for labels in record.values()
            ):
                raise ValueError("retained_regions_path must map each source to a non-empty list of integer labels.")
            retained = {str(source): tuple(labels) for source, labels in record.items()}
        targets = None
        if prior.calibration is not None:
            targets = xr.load_dataset(prior.calibration.targets_path)
            given = [name for name in ("target_sd", "target_relative_sd") if name in targets]
            if "functional_weights" not in targets or len(given) != 1:
                raise ValueError(
                    f"{prior.calibration.targets_path} must contain functional_weights and exactly one of "
                    "target_sd or target_relative_sd."
                )
        return cls(class_labels=class_labels, retained_regions=retained, calibration_targets=targets)


def prepare_multisource_native_co2_inputs(
    canonical: PreparedInputs,
    prior: Co2MultiSourceNativePrior,
    *,
    native_sensitivity: xr.DataArray,
    start_date: str,
    end_date: str,
    flux_time_periods: Mapping[str, str | None] | None = None,
    resources: MultiSourceNativeResources | None = None,
    aggregation_error_rank: int | None = 512,
    bc_centering_weights: xr.DataArray | None = None,
    provenance: Mapping[str, Any] | None = None,
    observation_batch_size: int = 64,
    temporal_aggregation_stdev: float | None = None,
    temporal_site_data: Mapping[str, xr.Dataset] | None = None,
    temporal_flux_data: Mapping[str, xr.Dataset] | None = None,
) -> tuple[Co2PreparedInputs, AffineFluxMapArtifact]:
    """Reduce per-source native priors jointly into the CO2 artifact.

    Each source ``s`` has a dimensionless native scaling field with constant
    mean ``m_s`` and covariance ``sigma_s**2 K_s``, independent of the other
    sources. One coherent reduction over the stacked ``(native_source, lat,
    lon)`` state gives the retained (source, region) prior ``C_alpha``,
    ``H_alpha`` and the unresolved covariance ``A``.

    With ``temporal_aggregation_stdev``, the fixed mass-conserving hourly term
    of :func:`~openghg_inversions.rhime.co2.temporal_aggregation.temporal_aggregation_covariance`
    is added to ``A``. Each source's hourly innovations use that source's own
    unit kernel, separable or class-mixed geodesic, scaled to the configured
    fractional SD; the geodesic blocks are shared with the prior, not rebuilt.

    Args:
        canonical: Canonical inputs whose basis is a
            :class:`~openghg_inversions.basis.operators.MultiSourceBucketBasisOperator`
            with one partition per configured source; its flux supplies the
            restriction weights, calibration flux and affine flux.
        prior: Per-source native priors.
        native_sensitivity: Native ``H`` on ``(observation, native_source,
            lat, lon)`` in canonical observation order and units, with the
            basis source order.
        start_date: Inversion window start; naive values mean UTC.
        end_date: Inversion window end (exclusive). For restriction and
            calibration, timed flux slices are weighted by their duration
            inside the window.
        flux_time_periods: Optional inventory time periods keyed by source.
            A source without an entry uses the basis flux's period metadata.
            A source with value ``None`` infers its cadence from time labels.
        resources: Class labels, retained regions and calibration targets
            read from the configured files.
        aggregation_error_rank: LRPD rank, or ``None`` for exact storage.
        bc_centering_weights: Optional additive-boundary centering weights.
        provenance: Extra JSON-safe provenance recorded with the artifact.
        observation_batch_size: Covariance right-hand sides per block.
        temporal_aggregation_stdev: Fractional hourly error SD relative to
            monthly RMS flux, or ``None`` to omit the temporal term.
        temporal_site_data: Site datasets with retained hourly footprints,
            required with ``temporal_aggregation_stdev``.
        temporal_flux_data: Hourly reference flux datasets keyed by source,
            required with ``temporal_aggregation_stdev``.

    Returns:
        The CO2 prepared inputs and their unsaved affine companion: the
        bucket map for ``restriction = "bucket"``, otherwise the exact
        covariance-natural lift ``U_* = B Pi.T C_alpha^-1``.

    Raises:
        ValueError: If sources, grids, class labels, regions or targets do
            not match, a reduction contract fails, or the temporal term lacks
            its hourly inputs.
    """
    if temporal_aggregation_stdev is not None and (temporal_site_data is None or temporal_flux_data is None):
        raise ValueError("Temporal aggregation error needs hourly site and flux data.")
    resources = resources or MultiSourceNativeResources()
    basis = canonical.basis_functions
    operator = basis.operator
    if not isinstance(operator, MultiSourceBucketBasisOperator):
        raise ValueError("Per-source native priors require a source-specific (multisource) bucket basis.")
    sources = operator.source_labels
    if set(sources) != set(prior.sources):
        raise ValueError(f"Native prior sources {sorted(prior.sources)!r} differ from basis sources {sorted(sources)!r}.")
    sensitivity = native_sensitivity.transpose("observation", NATIVE_SOURCE_DIM, "lat", "lon")
    if list(map(str, sensitivity.indexes[NATIVE_SOURCE_DIM])) != list(sources):
        raise ValueError(f"Native sensitivity sources must follow the basis order {list(sources)!r}.")
    latitude, longitude = sensitivity["lat"], sensitivity["lon"]
    grid = xr.Dataset(coords={"lat": latitude, "lon": longitude})

    flux = _source_flux(
        basis, operator, grid, start_date=start_date, end_date=end_date, flux_time_periods=flux_time_periods,
    )
    native_mean = xr.DataArray(
        np.stack([np.full((latitude.size, longitude.size), prior.sources[source].mean) for source in sources]),
        dims=(NATIVE_SOURCE_DIM, "lat", "lon"),
        coords={NATIVE_SOURCE_DIM: list(sources), "lat": latitude, "lon": longitude},
        attrs={"units": "1"},
    )
    classes = {source: _source_class_labels(resources.class_labels, source, grid) for source in sources}
    unit_actions = _unit_source_actions(prior, sources, classes, latitude, longitude)
    sigmas, calibration = _source_sigmas(prior, sources, flux, unit_actions, resources.calibration_targets, grid)
    covariance = _source_covariance(prior, sources, sigmas, unit_actions)

    state_dim = operator.meta.state_dim
    strategy: RetainedProjectionStrategy
    if prior.restriction == "bucket":
        strategy = PreserveBucketProlongation(
            operator._native_prolongation(native_mean, native_dims=(NATIVE_SOURCE_DIM, "lat", "lon"))
        )
        restriction = None
    else:
        restriction = _flux_weighted_restriction(operator, flux, resources.retained_regions, grid)
        strategy = SuppliedRestriction(
            restriction, require_positivity_preserving=True, name="absolute_flux_weighted_regional_mean",
        )
    reduction = reduce_native_gaussian(
        covariance=covariance, strategy=strategy, state_dim=state_dim, native_mean=native_mean,
        native_sensitivity=sensitivity, observation_dim="observation",
        observation_batch_size=observation_batch_size,
        retain_prolongation=restriction is not None,
    )
    if restriction is not None:
        canonical = _retained_canonical(canonical, reduction.retained_mean.indexes[state_dim], state_dim)

    temporal = None
    if temporal_aggregation_stdev is not None:
        assert temporal_site_data is not None and temporal_flux_data is not None
        temporal = temporal_aggregation_covariance(
            template=reduction.unresolved_observation_covariance,
            site_data=temporal_site_data,
            flux_data=temporal_flux_data,
            spatial={
                source: cast(SourceSpatialCovariance, _with_sigma(unit_actions[source], temporal_aggregation_stdev))
                for source in sources
            },
            observation_units=canonical.inv_inputs.mf.attrs["units"],
        )

    record = _multisource_record(prior, sources, sigmas, calibration, classes, covariance, reduction, state_dim)
    metadata = {**dict(provenance or {})}
    native_record = {**dict(metadata.get("native_preparation", {})), **record}
    metadata["native_preparation"] = native_record
    prepared = prepare_co2_inputs(
        canonical, reduction, aggregation_error_rank=aggregation_error_rank,
        bc_centering_weights=bc_centering_weights, provenance=metadata,
        temporal_aggregation_covariance=temporal,
        prior_marginal=_retained_marginal(prior, reduction.retained_mean),
        latent_correlation_floor=prior.latent_correlation_floor,
    )
    source_provenance = {"native_prior": record}
    if restriction is None:
        affine = produce_bucket_affine_flux_map(
            prepared, native_mean, prepared_inputs_id="unsaved", source_provenance=source_provenance,
        )
    else:
        lift = reduction.prolongation
        assert lift is not None
        affine = import_explicit_affine_flux_map(
            prepared, native_mean, basis.flux, lift, prepared_inputs_id="unsaved",
            source_provenance=source_provenance,
        )
    return prepared, affine


def _multisource_basis(
    basis: FluxBasisOptions,
    basis_inputs: Mapping[str, Any],
    site_data: dict[str, xr.Dataset],
    sectoral_flux: xr.DataArray,
    *,
    domain: str,
    start_date: str,
) -> FluxWeightedBasis:
    """Give every flux source its own copy, or its own layer, of the basis partition.

    A partition with a ``source`` dimension supplies one layer per source.
    A shared partition, supplied or generated from the sum of response
    magnitudes across sources, gives each source its own retained states.
    """
    sources = [str(source) for source in sectoral_flux.indexes["source"]]
    partition = basis_inputs.get("basis_partition")
    if isinstance(partition, xr.DataArray):
        if "source" in partition.dims:
            missing = sorted(set(sources) - {str(source) for source in partition.indexes["source"]})
            if missing:
                raise ValueError(f"The basis partition has no layer for flux source(s) {missing!r}.")
            layers = {source: partition.sel(source=source, drop=True) for source in sources}
        else:
            layers = {source: partition for source in sources}
        return prepare_basis(
            site_data=site_data, runtime_flux=sectoral_flux,
            domain=domain, start_date=start_date, basis_algorithm=basis.basis_algorithm,
            nbasis=basis.nbasis, fix_outer_regions=basis.fix_basis_outer_regions, seed=basis.basis_seed,
            **{**basis_inputs, "basis_partition": layers},
        )
    generated = prepare_basis(
        site_data=site_data, runtime_flux=sectoral_flux, multisector=True,
        domain=domain, start_date=start_date, basis_algorithm=basis.basis_algorithm,
        nbasis=basis.nbasis, fix_outer_regions=basis.fix_basis_outer_regions, seed=basis.basis_seed,
        **basis_inputs,
    )
    shared = getattr(generated.operator, "basis_flat", None)
    if not isinstance(shared, xr.DataArray):
        raise ValueError("Per-source native priors need a bucket partition to repeat for each source.")
    return basis_functions_from_flat_basis(
        flux=sectoral_flux, basis_flat={source: shared for source in sources},
        metadata=getattr(generated, "metadata", None),
    )


def _sectoral_response_only(site_data: dict[str, xr.Dataset]) -> dict[str, xr.Dataset]:
    """Drop source-resolved diagnostics so only the projected response owns ``source``.

    The gathered state MultiIndex has a ``source`` level, which cannot coexist
    with a ``source`` dimension that a surface diagnostic such as
    ``mf_mod_sectoral`` would otherwise keep in each site dataset.
    """
    return {
        site: dataset.drop_vars([
            name for name, value in dataset.data_vars.items()
            if "source" in value.dims and name != "fp_x_flux_sectoral"
        ])
        for site, dataset in site_data.items()
    }


def _native_source_sensitivity(
    site_data: dict[str, xr.Dataset], canonical: PreparedInputs, sources: Sequence[str],
) -> xr.DataArray:
    """Gather each retained row's per-source ``fp_x_flux_sectoral`` in canonical order.

    Merged-data validation has already checked that explicit response units
    share the observation scale, so the gathered response takes the canonical
    observation units; absent site units inherit them.
    """
    index = cast(pd.MultiIndex, canonical.inv_inputs.indexes["nmeasure"])
    sites, times = index.get_level_values("site"), index.get_level_values("time")
    parts = []
    for site in pd.unique(sites):
        if "fp_x_flux_sectoral" not in site_data[site]:
            raise ValueError(f"Site {site!r} lacks fp_x_flux_sectoral, which per-source native priors need.")
        response = site_data[site]["fp_x_flux_sectoral"].sel(time=times[sites == site], source=list(sources))
        parts.append(response.reset_coords(drop=True))
    gathered = xr.concat(parts, dim="time", join="exact")
    gathered = gathered.transpose("time", "source", "lat", "lon")
    if not pd.MultiIndex.from_arrays([np.repeat(pd.unique(sites), [len(p.time) for p in parts]),
                                      gathered.indexes["time"]]).equals(index):
        raise ValueError("Canonical CO2 rows are not grouped by retained site.")
    return gathered.drop_vars("time").rename(time="observation", source=NATIVE_SOURCE_DIM).assign_coords(
        xr.Coordinates.from_pandas_multiindex(index, "observation")
    ).assign_attrs(units=canonical.inv_inputs.mf.attrs["units"])


def _utc_naive(value: str) -> pd.Timestamp:
    """Parse a window date as a naive UTC timestamp, the convention of inventory time labels."""
    timestamp = pd.Timestamp(value)
    return timestamp.tz_convert("UTC").tz_localize(None) if timestamp.tzinfo is not None else timestamp


def _inventory_overlap_seconds(
    times: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp, period: str | None, *, source: str,
) -> np.ndarray:
    """Clip each source's inventory interval to the request and the next inventory label."""
    interval_end = times[1:].append(pd.DatetimeIndex([end]))
    offset = _flux_interval_offset(times, period, name=f"Prior flux for source {source!r}")
    if offset is not None:
        nominal_end = pd.DatetimeIndex([time + offset for time in times])
        interval_end = interval_end.where(interval_end <= nominal_end, nominal_end)
    clipped_start = times.where(times >= start, start).to_numpy()
    clipped_end = interval_end.where(interval_end <= end, end).to_numpy()
    return np.maximum((clipped_end - clipped_start) / np.timedelta64(1, "s"), 0.0)


def _source_flux(
    basis: FluxWeightedBasis, operator: MultiSourceBucketBasisOperator, grid: xr.Dataset,
    *, start_date: str, end_date: str, flux_time_periods: Mapping[str, str | None] | None,
) -> xr.DataArray:
    """Return the window-mean signed prior flux on ``(native_source, lat, lon)``.

    Each inventory value is weighted by its interval's overlap with the window.
    If the cadence is unknown, timestamps mark changes in flux and the final
    value applies through the window end.
    """
    flux = basis.flux
    if operator.source_dim not in flux.dims:
        raise ValueError("Per-source native priors require source-resolved basis flux.")
    sources = list(operator.source_labels)
    flux = flux.rename({operator.source_dim: NATIVE_SOURCE_DIM}).sel({NATIVE_SOURCE_DIM: sources})
    if "time" in flux.dims:
        if not flux.get_index("time").is_monotonic_increasing:
            flux = flux.sortby("time")
        times = _time_index(flux, "Prior flux")
        if times.tz is not None:
            times = times.tz_convert(None)
        start, end = _utc_naive(start_date), _utc_naive(end_date)
        periods = flux_time_periods or {}
        default_period = flux.attrs.get("time_period")
        seconds = np.stack([
            _inventory_overlap_seconds(times, start, end, periods.get(source, default_period), source=source)
            for source in sources
        ])
        missing = [source for source, durations in zip(sources, seconds, strict=True) if not durations.any()]
        if missing:
            raise ValueError(
                f"No prior flux interval overlaps the inversion window {start_date} to {end_date} "
                f"for source(s) {missing!r}."
            )
        selected = np.flatnonzero(seconds.any(axis=0))
        flux = flux.isel(time=selected)
        weights = xr.DataArray(
            seconds[:, selected], dims=(NATIVE_SOURCE_DIM, "time"),
            coords={NATIVE_SOURCE_DIM: sources, "time": flux.time},
        )
        flux = flux.weighted(weights).mean("time", keep_attrs=True)
    return force_align(flux, grid, dims=("lat", "lon")).transpose(NATIVE_SOURCE_DIM, "lat", "lon").fillna(0.0)


def _source_class_labels(labels: xr.DataArray | None, source: str, grid: xr.Dataset) -> xr.DataArray | None:
    """Select one source's class labels on the native grid."""
    if labels is None:
        return None
    if "source" in labels.dims:
        if source not in {str(item) for item in labels.indexes["source"]}:
            raise ValueError(f"Native class_labels have no layer for source {source!r}.")
        labels = labels.sel(source=source, drop=True)
    return force_align(labels, grid, dims=("lat", "lon")).transpose("lat", "lon")


def _source_sigmas(
    prior: Co2MultiSourceNativePrior,
    sources: Sequence[str],
    flux: xr.DataArray,
    unit_actions: Mapping[str, InvertibleNativeCovarianceAction],
    targets: xr.Dataset | None,
    grid: xr.Dataset,
) -> tuple[dict[str, float], dict[str, Any] | None]:
    """Use configured amplitudes and calibrate the others against SD targets.

    A calibrated source is calibrated against its own unit-amplitude kernel,
    separable or geodesic and class-blocked as configured, so the calibrated
    amplitude is the ``sigma`` of exactly the covariance the preparation uses.
    Functional weights with a ``source`` dimension are selected per source,
    like the targets. Each functional's status, target SD, achieved SD and
    their ratio are recorded, with JSON ``null`` for undefined values.
    """
    sigmas: dict[str, float] = {}
    record: dict[str, Any] | None = None
    for source in sources:
        configured = prior.sources[source]
        if configured.sigma is not None:
            sigmas[source] = configured.sigma
            continue
        assert prior.calibration is not None and targets is not None
        weights = force_align(targets["functional_weights"], grid, dims=("lat", "lon"))
        if "source" in weights.dims:
            # Keep a one-label source axis so it aligns with the one-source flux below.
            if source not in {str(item) for item in weights.indexes["source"]}:
                raise ValueError(f"Calibration targets have no functional_weights for source {source!r}.")
            weights = weights.sel(source=[source])
        name = "target_sd" if "target_sd" in targets else "target_relative_sd"
        target = targets[name]
        if "source" in target.dims:
            if source not in {str(item) for item in target.indexes["source"]}:
                raise ValueError(f"Calibration targets have no {name} for source {source!r}.")
            target = target.sel(source=source, drop=True)
        result = calibrate_native_b_amplitudes(
            flux.sel({NATIVE_SOURCE_DIM: [source]}).rename({NATIVE_SOURCE_DIM: "source"}),
            weights,
            covariance=unit_actions[source],
            statistic=cast(Any, prior.calibration.statistic),
            cancellation_floor=prior.calibration.cancellation_floor,
            target_sd=target if name == "target_sd" else None,
            target_relative_sd=target if name == "target_relative_sd" else None,
        )
        sigmas[source] = float(result.amplitudes.sel(source=source))
        diagnostics = result.diagnostics.sel(source=source)
        if record is None:
            record = {"statistic": prior.calibration.statistic,
                      "cancellation_floor": prior.calibration.cancellation_floor, "targets": name,
                      "targets_path": str(prior.calibration.targets_path), "sources": {}}
        record["sources"][source] = {
            "sigma": sigmas[source],
            "fit_status": str(diagnostics["fit_status"].values),
            "fit_max_abs_log_residual": _finite_or_none(diagnostics["fit_max_abs_log_residual"].values),
            "fit_rms_log_residual": _finite_or_none(diagnostics["fit_rms_log_residual"].values),
            "functionals": [str(item) for item in diagnostics.indexes["functional"]],
            "status": [str(item) for item in np.ravel(diagnostics["status"].values)],
            "target_sd": [_finite_or_none(item) for item in np.ravel(diagnostics["target_sd"].values)],
            "achieved_sd": [_finite_or_none(item) for item in np.ravel(diagnostics["achieved_sd"].values)],
            "achieved_to_target_ratio": [
                _finite_or_none(item) for item in np.ravel(diagnostics["achieved_to_target_ratio"].values)
            ],
        }
    return sigmas, record


def _finite_or_none(value: object) -> float | None:
    """Store a diagnostic as JSON: missing and impossible targets give NaN or infinity, recorded as null.

    The per-functional ``status`` and the source ``fit_status`` saved beside
    these values say which case each null is.
    """
    number = float(cast(Any, value))
    return number if np.isfinite(number) else None


def _unit_source_actions(
    prior: Co2MultiSourceNativePrior,
    sources: Sequence[str],
    classes: Mapping[str, xr.DataArray | None],
    latitude: xr.DataArray,
    longitude: xr.DataArray,
) -> dict[str, InvertibleNativeCovarianceAction]:
    """Build each source's unit-amplitude (``sigma = 1``) native kernel.

    Sources with the same geodesic kernel and class labels (often GPP and TER)
    share one action, and so one dense factor.
    """
    blocks: dict[str, InvertibleNativeCovarianceAction] = {}
    for source in sources:
        configured = prior.sources[source]
        length = configured.correlation_length
        latitude_length = configured.latitude_correlation_length
        longitude_length = configured.longitude_correlation_length
        geodesic = configured.geodesic_correlation_length_km
        if geodesic is None:
            blocks[source] = SeparableExponentialCovariance(
                latitude, longitude, sigma=1.0, class_labels=classes[source], correlation_length=length,
                latitude_correlation_length=latitude_length, longitude_correlation_length=longitude_length,
            )
            continue
        twin = next(
            (
                other for other, block in blocks.items()
                if isinstance(block, ClassMixedExponentialCovariance)
                and _kernel_key(prior.sources[other]) == _kernel_key(configured)
                and _same_labels(classes[other], classes[source])
            ),
            None,
        )
        if twin is not None:
            blocks[source] = blocks[twin]
            continue
        labels = classes[source]
        if labels is None:
            labels = xr.zeros_like(latitude * longitude, dtype=np.int64).transpose("lat", "lon")
        blocks[source] = ClassMixedExponentialCovariance(
            latitude, longitude, class_labels=labels, sigma=1.0,
            class_kernels=_geodesic_kernels(geodesic, labels, source), correlation_length=length,
            latitude_correlation_length=latitude_length, longitude_correlation_length=longitude_length,
        )
    return blocks


def _with_sigma(action: InvertibleNativeCovarianceAction, sigma: float) -> InvertibleNativeCovarianceAction:
    """Return a unit-amplitude kernel scaled to marginal standard deviation ``sigma``."""
    if isinstance(action, ClassMixedExponentialCovariance):
        return action.with_sigma(sigma)
    separable = cast(SeparableExponentialCovariance, action)
    return SeparableExponentialCovariance(
        separable.latitude, separable.longitude, sigma=sigma, class_labels=separable.class_labels,
        correlation_length=separable.correlation_length,
        latitude_correlation_length=(
            separable.latitude_correlation_length if separable.latitude_correlation_length_explicit else None
        ),
        longitude_correlation_length=(
            separable.longitude_correlation_length if separable.longitude_correlation_length_explicit else None
        ),
    )


def _source_covariance(
    prior: Co2MultiSourceNativePrior,
    sources: Sequence[str],
    sigmas: Mapping[str, float],
    unit_actions: Mapping[str, InvertibleNativeCovarianceAction],
) -> IndependentSourceCovariance:
    """Scale each source's unit kernel to its amplitude; sources are independent."""
    blocks = {source: _with_sigma(unit_actions[source], sigmas[source]) for source in sources}
    return IndependentSourceCovariance(
        cast(Mapping[str, SourceSpatialCovariance], blocks), source_dim=NATIVE_SOURCE_DIM,
    )


def _retained_marginal(prior: Co2MultiSourceNativePrior, retained_mean: xr.DataArray) -> xr.DataArray | None:
    """Each retained state's configured marginal, or ``None`` when no source sets one.

    Leaving the variable out when no source sets ``marginal`` keeps existing
    preparations unchanged. A configured ``latent_correlation_floor`` is
    passed beside it to :func:`prepare_co2_inputs`, which stores it as the
    variable's attribute of the same name.
    """
    if all(source.marginal is None for source in prior.sources.values()):
        return None
    sources = np.asarray(retained_mean["source"].values).astype(str)
    names = [prior.sources[source].marginal or "lognormal" for source in sources]
    return xr.DataArray(
        np.asarray(names, dtype=str), dims=retained_mean.dims, coords=retained_mean.coords, name="alpha_prior_marginal",
    )


def _same_labels(first: xr.DataArray | None, second: xr.DataArray | None) -> bool:
    """Return whether two sources' class labels are the same array (or both absent)."""
    if first is None or second is None:
        return first is None and second is None
    return bool(np.array_equal(first.transpose("lat", "lon").values, second.transpose("lat", "lon").values))


def _kernel_key(configured: Co2NativeSourcePrior) -> tuple[object, ...]:
    """Resolved unit-kernel choice of a source; sources with equal keys have the same kernel."""
    geodesic = configured.geodesic_correlation_length_km
    return (
        configured.latitude_correlation_length or configured.correlation_length,
        configured.longitude_correlation_length or configured.correlation_length,
        tuple(sorted(geodesic.items())) if isinstance(geodesic, Mapping) else geodesic,
    )


def _geodesic_kernels(
    lengths: float | Mapping[str, float], labels: xr.DataArray, source: str,
) -> dict[object, GeodesicExponentialKernel]:
    """Resolve configured class keys against the labels' own values."""
    present = {str(label): label.item() for label in np.unique(labels.values)}
    if not isinstance(lengths, Mapping):
        return {label: GeodesicExponentialKernel(float(lengths)) for label in present.values()}
    missing = sorted(set(lengths) - set(present))
    if missing:
        raise ValueError(f"Geodesic classes {missing!r} of source {source!r} are absent from its class labels.")
    return {present[key]: GeodesicExponentialKernel(float(length)) for key, length in lengths.items()}


def _flux_weighted_restriction(
    operator: MultiSourceBucketBasisOperator,
    flux: xr.DataArray,
    retained: Mapping[str, tuple[int, ...]] | None,
    grid: xr.Dataset,
) -> xr.DataArray:
    """Build ``Pi`` from ``|flux| * cell area`` regional means on the basis's own state labels.

    Regions outside ``retained`` are inactive: they get no retained state and
    are marginalized into the unresolved covariance.
    """
    state_dim = operator.meta.state_dim
    states = operator.basis_matrix.indexes[state_dim]
    regions: dict[str, xr.DataArray] = {}
    labels: list[tuple[str, object]] = []
    for source in operator.source_labels:
        partition = force_align(operator.basis_flat[source], grid, dims=("lat", "lon")).transpose("lat", "lon")
        values = np.asarray(partition.values).astype(np.int64)
        present = [int(label) for label in np.unique(values)]
        # The bucket operator numbers each source's regions in sorted label order.
        source_states = [label for state_source, label in states if state_source == source]
        if len(source_states) != len(present) or min(present) < 0:
            raise ValueError(f"The {source!r} basis partition does not match its bucket states.")
        keep = present if retained is None or source not in retained else list(retained[source])
        unknown = sorted(set(keep) - set(present))
        if unknown:
            raise ValueError(f"Retained regions {unknown!r} are absent from the {source!r} basis partition.")
        regions[source] = partition.copy(data=np.where(np.isin(values, keep), values, -1))
        state_of = dict(zip(present, source_states, strict=True))
        labels.extend((source, state_of[label]) for label in keep)
    if retained is not None:
        extra = sorted(set(retained) - set(operator.source_labels))
        if extra:
            raise ValueError(f"retained_regions_path names unknown source(s) {extra!r}.")
    area = xr.DataArray(
        areagrid(grid["lat"].values, grid["lon"].values), dims=("lat", "lon"),
        coords={"lat": grid["lat"], "lon": grid["lon"]},
    )
    weights = flux * area
    empty: dict[str, list[int]] = {}
    for source, source_regions in regions.items():
        labels_flat = np.asarray(source_regions.values).ravel()
        magnitude = np.abs(np.asarray(weights.sel({NATIVE_SOURCE_DIM: source}).transpose("lat", "lon").values)).ravel()
        active = labels_flat >= 0
        present, inverse = np.unique(labels_flat[active], return_inverse=True)
        totals = np.bincount(inverse, weights=magnitude[active], minlength=present.size)
        zero = [int(label) for label, total in zip(present, totals, strict=True) if not total > 0.0]
        if zero:
            empty[source] = zero
    if empty:
        raise ValueError(
            "The absolute-flux-weighted restriction needs prior flux in every retained region, but these "
            f"(source: partition labels) have zero window-mean |flux|: {empty!r}. A shared or generated "
            "partition repeated per source often has such regions (for example biosphere over sea, ocean "
            "over land); leave them out with retained_regions_path to marginalize them, or use a "
            "source-specific partition or restriction = 'bucket'."
        )
    restriction = absolute_weighted_regional_mean_restriction(
        regions, weights, state_dim=state_dim, native_source_dim=NATIVE_SOURCE_DIM,
        source_dim=operator.source_dim, region_dim=operator.region_in_source_dim,
    )
    # Active regions are numbered in ascending label order within each source,
    # so the retained bucket-state labels replace those positions one for one.
    index = pd.MultiIndex.from_tuples(labels, names=(operator.source_dim, operator.region_in_source_dim))
    restriction = restriction.drop_vars([state_dim, operator.source_dim, operator.region_in_source_dim])
    return restriction.assign_coords(xr.Coordinates.from_pandas_multiindex(index, state_dim)).assign_attrs(
        definition="|flux_si| * area_i / sum_(j in r) |flux_sj| * area_j within one source and region",
        policy="absolute-flux-weighted regional mean",
    )


def _retained_canonical(canonical: PreparedInputs, retained: pd.Index, state_dim: str) -> PreparedInputs:
    """Keep only the retained states of canonical inputs, in the reduction's order."""
    inputs = canonical.inv_inputs
    available = inputs.indexes[state_dim]
    missing = [label for label in retained if label not in available]
    if missing:
        raise ValueError(f"Retained states {missing[:3]!r} are absent from the canonical inputs.")
    selection = {state_dim: available.get_indexer(retained)}
    covariance_dim = f"{state_dim}_cov"
    if covariance_dim in inputs.dims:
        selection[covariance_dim] = inputs.indexes[covariance_dim].get_indexer(retained)
    return PreparedInputs(
        inv_inputs=inputs.isel(selection),
        basis_functions=canonical.basis_functions,
        site_metadata=canonical.site_metadata,
    )


def _multisource_record(
    prior: Co2MultiSourceNativePrior,
    sources: Sequence[str],
    sigmas: Mapping[str, float],
    calibration: Mapping[str, Any] | None,
    classes: Mapping[str, xr.DataArray | None],
    covariance: IndependentSourceCovariance,
    reduction: Any,
    state_dim: str,
) -> dict[str, Any]:
    """Return the JSON-safe record of the native prior that defined the reduction."""
    retained = reduction.retained_mean.indexes[state_dim].get_level_values(0)
    sources_record: dict[str, Any] = {}
    for source in sources:
        configured: Co2NativeSourcePrior = prior.sources[source]
        block = covariance.source_covariances[source]
        geodesic = configured.geodesic_correlation_length_km
        labels = classes[source]
        sources_record[source] = {
            "mean": configured.mean,
            "sigma": sigmas[source],
            "sigma_origin": "configured" if configured.sigma is not None else "calibrated",
            "kernel": "separable_exponential" if geodesic is None else "class_mixed_geodesic_exponential",
            "latitude_correlation_length_deg": float(getattr(block, "latitude_correlation_length")),
            "longitude_correlation_length_deg": float(getattr(block, "longitude_correlation_length")),
            "geodesic_correlation_length_km": (
                dict(geodesic) if isinstance(geodesic, Mapping) else geodesic
            ),
            "class_labels": labels is not None,
            "classes": int(np.unique(labels.values).size) if labels is not None else 1,
            "retained_states": int((retained == source).sum()),
        }
    return {
        "native_prior": prior.to_params(),
        "native_source_priors": {
            "type": type(covariance).__name__,
            "source_dim": NATIVE_SOURCE_DIM,
            "source_order": list(sources),
            "sources": sources_record,
        },
        "restriction": prior.restriction,
        "calibration": dict(calibration) if calibration is not None else None,
    }


__all__ = [
    "NATIVE_SOURCE_DIM",
    "MultiSourceNativeResources",
    "prepare_multisource_native_co2_inputs",
]
