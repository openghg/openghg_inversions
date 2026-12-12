"""Replay the saved BP1 production, flux-day and flux-month VG references."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import resource
import time

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import sparse
import xarray as xr

from openghg_inversions.experimental import flux_periods
from openghg_inversions.experimental.flux_periods import prepare_flux_period_rows

_BASE = ("co2_BASE_GPP", "co2_BASE_TER", "co2_BASE_FF", "co2_BASE_ocean")
_ROOT = Path("/group/chem/acrg/verification_games_round_2")
_MONTHS = np.array(["2021-04", "2021-05"], dtype="datetime64[ns]")
_DAYS = pd.date_range("2021-04-21", "2021-05-31")
_ATOL_PPM = 1e-6


def _read_json(path: Path) -> dict:
    """Read a frozen input receipt."""
    return json.loads(path.read_text())


@contextmanager
def _open_footprint(path: Path):
    """Open a VG shared-store or NetCDF archive without changing its footprint layout."""
    opener = (
        xr.open_zarr(path, chunks=None, decode_timedelta=False)
        if path.is_dir()
        else xr.open_dataset(path, engine="h5netcdf", decode_timedelta=False)
    )
    with opener as dataset:
        yield dataset


def _maxima(values: np.ndarray, reference: np.ndarray, axes: tuple[int, ...]) -> np.ndarray:
    """Return aligned cellwise maximum absolute errors, including zero-valued cells."""
    assert values.shape == reference.shape
    assert np.isfinite(values).all() and np.isfinite(reference).all()
    return np.abs(values - reference).max(axis=axes)


def _v3_flux(work: Path) -> tuple[xr.DataArray, Path]:
    """Open the experiment's exact hourly staged v3 flux on its original grid."""
    path = work / "ope268-may-network-refit-20261207/native-base-flux"
    receipt = _read_json(path / "receipt.json")
    with np.load(path / "grid.npz") as grid:
        np.testing.assert_array_equal(grid["sector"], [s.removeprefix("co2_BASE_") for s in _BASE])
        lat, lon = grid["latitude"], grid["longitude"]
        values = np.load(path / "flux.npy", mmap_mode="r").reshape(-1, len(lat), len(lon), len(_BASE))
        flux = xr.DataArray(
            values,
            dims=("time", "lat", "lon", "source"),
            coords={"time": grid["time"], "lat": lat, "lon": lon, "source": list(_BASE)},
            attrs={"units": receipt["unit"]},
        )
    return flux, Path(receipt["stage"])


def _archive(work: Path, shard: int, shards: int, limit: int | None) -> dict:
    """Compare cellwise period sums to the saved production cache on both archive layouts."""
    cache_root = work.parent / "forward_model_intermediates/rhime_fp_x_flux_base_ppm"
    inputs = work / "ope188-residual-window-pilot-20261202/2021-05-inputs.json"
    provenance = _read_json(inputs)
    first_lag, last_lag = provenance["residual_source_bins"]
    results = {}
    for site in ("BIR", "MHD")[shard::shards]:
        site_id = site.lower()
        stem = cache_root / site_id / f"{site_id}_20210101-20220101_co2_BASE_fp_x_flux_sectoral"
        manifest = _read_json(stem.with_suffix(".manifest.json"))
        assert manifest["fillna_zero"]
        assert manifest["sectors"] == ["GPP", "TER", "FF", "ocean"]
        fp_path = Path(provenance["footprints"][site])
        flux_path = manifest["flux_zarr_path"]
        with (
            _open_footprint(fp_path) as footprint,
            xr.open_zarr(stem.with_suffix(".zarr"), chunks=None) as cache,
            xr.open_zarr(flux_path, chunks=None) as stage,
        ):
            reference = cache.fp_x_flux_sectoral.sel(
                time=slice("2021-05-01", "2021-05-31"), source=list(_BASE)
            )
            assert reference.attrs["units"] == "ppm"
            assert (
                len(reference.time) > 0
                and pd.Index(reference.time.values).difference(footprint.time.values).empty
            )
            if limit is not None:
                reference = reference.isel(time=slice(limit))
            reference = reference.transpose("time", "source", "lat", "lon").load()
            selection = footprint.sel(time=reference.time)
            # Keep the 61-day VG v2 subset for repeated release blocks, reading one stored day at a time.
            inventory = stage.flux.sel(time=slice("2021-04-01", "2021-05-31"), source=list(_BASE))
            buffer = np.empty(inventory.shape, dtype=inventory.dtype)
            for day in range(0, len(inventory.time), 24):
                buffer[day : day + 24] = inventory.isel(time=slice(day, day + 24)).to_numpy()
            inventory = inventory.copy(data=buffer)
            errors = np.zeros(len(_BASE))
            checked = 0
            for block in prepare_flux_period_rows(
                selection,
                inventory,
                period="month",
                tail="calendar",
                tail_end_hour=last_lag,
                block_size=16,
            ):
                assert block.attrs["resolved_hours"] == first_lag
                np.testing.assert_array_equal(block.source, reference.source)
                for axis in ("lat", "lon"):
                    np.testing.assert_allclose(block[axis], reference[axis], atol=1e-5, rtol=0)
                actual = block.fp_x_flux.sum(dim="flux_period").to_numpy()
                expected = reference.sel(time=block.time).to_numpy()
                errors = np.maximum(errors, _maxima(actual, expected, (0, 2, 3)))
                checked += len(block.time)
            assert checked == len(reference.time)
        results[site] = {
            "releases": checked,
            "max_abs_ppm_by_source": dict(zip(_BASE, errors.tolist(), strict=True)),
            "passed": bool(errors.max() <= _ATOL_PPM),
            "footprint": str(fp_path),
            "flux": str(flux_path),
            "reference": str(stem.with_suffix(".zarr")),
        }
    return results


def _read_name_layer(path: Path, stamp: pd.Timestamp, release: pd.Timestamp, lat, lon):
    """Read one sparse NAME hourly layer, validating its grid, clock, and units."""
    lines = path.read_text().splitlines()
    metadata = dict(line.strip().split(":", 1) for line in lines[1:18])
    assert metadata["End of release"].strip() == release.strftime("%d/%m/%Y %H:%M UTC"), path
    assert metadata["Start of release"].strip() == (release + pd.Timedelta(hours=1)).strftime(
        "%d/%m/%Y %H:%M UTC"
    ), path
    keys = (
        "X grid size",
        "Y grid size",
        "X grid origin",
        "Y grid origin",
        "X grid resolution",
        "Y grid resolution",
    )
    np.testing.assert_allclose(
        [float(metadata[key]) for key in keys],
        [len(lon), len(lat), lon[0], lat[0], np.diff(lon).mean(), np.diff(lat).mean()],
        rtol=0,
        atol=1e-5,
        err_msg=str(path),
    )
    tags = {line.split(",")[4].strip() for line in lines[20:37]}
    assert {"ppm s", "1hr 0min integral", stamp.strftime("%d/%m/%Y %H:%M UTC")} <= tags, path
    start = next(j + 1 for j, line in enumerate(lines) if "X Index" in line and "Y Index" in line)
    if start == len(lines):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), np.empty(0)
    x, y, longitude, latitude, values = np.loadtxt(lines[start:], delimiter=",", usecols=range(5), ndmin=2).T
    x_index, y_index = x.astype(np.intp) - 1, y.astype(np.intp) - 1
    assert ((x == x_index + 1) & (y == y_index + 1)).all(), path
    assert ((x_index >= 0) & (x_index < len(lon)) & (y_index >= 0) & (y_index < len(lat))).all(), path
    np.testing.assert_allclose(longitude, lon[x_index], atol=3e-5, rtol=0, err_msg=str(path))
    np.testing.assert_allclose(latitude, lat[y_index], atol=3e-5, rtol=0, err_msg=str(path))
    assert np.isfinite(values).all() and len(np.unique(y_index * len(lon) + x_index)) == len(values), path
    return y_index, x_index, values


def _name_footprint(row: dict, seed_paths: dict, lat: np.ndarray, lon: np.ndarray) -> xr.Dataset:
    """Stage verified NAME text as a sparse, unit-labelled footprint for a single release."""
    release = pd.Timestamp(row["interval_start"])
    # Match the NAME_processing area measure and one-hour conversion in the saved prototype.
    dy, dx = np.deg2rad(np.diff(lat).mean()), np.deg2rad(np.diff(lon).mean())
    phi = np.deg2rad(lat)
    area_per_second = 6_367_500.0**2 * dx * (np.sin(phi + dy / 2) - np.sin(phi - dy / 2)) / 3600
    indices, values = [], []
    lag_count = None
    for seed_index, seed in enumerate(row["seeds"]):
        case = Path(seed_paths[row["release"], seed])
        files = sorted(
            case.glob("Layer40_C1_T*_*.txt"),
            key=lambda path: path.stem.rsplit("_", 1)[1],
            reverse=True,
        )
        assert files, case
        if lag_count is None:
            lag_count = len(files)
        assert len(files) == lag_count, case
        for lag, file in enumerate(files):
            stamp = pd.to_datetime(file.stem.rsplit("_", 1)[1], format="%Y%m%d%H%M")
            assert stamp == release - pd.Timedelta(hours=lag), file
            y, x, raw = _read_name_layer(file, stamp, release, lat, lon)
            indices.append(
                np.stack((np.zeros_like(x), np.full_like(x, seed_index), np.full_like(x, lag), y, x))
            )
            values.append(raw * area_per_second[y])
    assert lag_count is not None
    field = sparse.COO(
        np.concatenate(indices, axis=1),
        np.concatenate(values),
        shape=(1, len(row["seeds"]), lag_count, len(lat), len(lon)),
        has_duplicates=False,
    )
    return xr.Dataset(
        {
            "fp_time_resolved": (
                ("time", "seed", "H_back", "lat", "lon"),
                field,
                {"units": "ppm s m^2 / mol"},
            ),
            "seed_weight": (("time", "seed"), np.ones((1, len(row["seeds"])))),
        },
        coords={
            "time": [release],
            "H_back": np.arange(lag_count),
            "seed": row["seeds"],
            "lat": lat,
            "lon": lon,
            "release": ("time", [row["release"]]),
        },
    )


def _daily(work: Path, shard: int, shards: int, limit: int | None) -> dict:
    """Compare the union of nonzeros in the saved and replayed flux-day rows."""
    network = work / "ope268-may-network-refit-20261207"
    full = work / "ope268-may-full24-refit-20261208"
    reference = work / "ope270-spain-null-20261208/prior-options/timing/daily-rows"
    manifests = {
        "pilot": network / "ten-site-240h-handoff/pilot-native-rows",
        "production": network / "ten-site-240h-handoff/production-native-rows",
        "full": full / "hourly-native-rows",
    }
    files = sorted((kind, path) for kind in manifests for path in (reference / kind).glob("*.npz"))
    assert len(files) == 684
    seed_paths = pd.read_csv(full / "full24-seeds.csv", usecols=["release", "seed", "path"]).drop_duplicates()
    paths = seed_paths.set_index(["release", "seed"], verify_integrity=True).path.to_dict()
    flux, flux_stage = _v3_flux(work)
    flux = flux.isel(source=slice(0, 2))
    cell_count = len(flux.lat) * len(flux.lon)
    lat, lon = flux.lat.values, flux.lon.values
    releases, seed_count = [], 0
    errors = np.zeros((2, len(_DAYS)))
    for kind, path in files[shard::shards]:
        with np.load(manifests[kind] / path.name) as manifest:
            rows = json.loads(str(manifest["rows"]))
        with np.load(path) as saved:
            want = csr_matrix((saved["data"], saved["indices"], saved["indptr"]), shape=tuple(saved["shape"]))
            np.testing.assert_array_equal(saved["hour_index"], [r["hour_index"] for r in rows])
            np.testing.assert_array_equal(saved["daily_row"], [r["daily_row"] for r in rows])
            assert want.shape == (len(rows), 2 * len(_DAYS) * cell_count)
        for i, row in enumerate(rows):
            footprint = _name_footprint(row, paths, lat, lon)
            (block,) = prepare_flux_period_rows(footprint, flux, period="day")
            assert block.release.item() == row["release"] and block.attrs["resolved_hours"] == 241
            np.testing.assert_array_equal(block.source, list(_BASE[:2]))
            np.testing.assert_array_equal(block.lat, lat)
            np.testing.assert_array_equal(block.lon, lon)
            np.testing.assert_array_equal(
                block.seed_weight, np.full((1, len(row["seeds"])), 1 / len(row["seeds"]))
            )
            period_positions = _DAYS.get_indexer(block.flux_period.values)
            assert (period_positions >= 0).all()
            values = block.fp_x_flux.isel(time=0).to_numpy().reshape(len(period_positions), 2, cell_count)
            day, sector, cell = np.nonzero(values)
            column = (sector * len(_DAYS) + period_positions[day]) * cell_count + cell
            got = csr_matrix(
                (values[day, sector, cell], (np.zeros_like(column), column)), shape=(1, want.shape[1])
            )
            delta = (got - want[i]).tocoo()
            if delta.nnz:
                sector, day = np.divmod(delta.col // cell_count, len(_DAYS))
                np.maximum.at(errors, (sector, day), np.abs(delta.data))
            releases.append(row["release"])
            seed_count += len(row["seeds"])
            if limit is not None and len(releases) == limit:
                break
        if limit is not None and len(releases) == limit:
            break
    assert len(releases) == len(set(releases))
    assert releases
    return {
        "releases": releases,
        "seed_count": seed_count,
        "reference": str(reference),
        "row_manifests": {k: str(p) for k, p in manifests.items()},
        "flux": str(flux_stage),
        "max_abs_ppm_by_source_and_day": {
            label: {day.date().isoformat(): float(error) for day, error in zip(_DAYS, row, strict=True)}
            for label, row in zip(_BASE[:2], errors, strict=True)
        },
        "passed": bool(errors.max() <= _ATOL_PPM),
    }


def _monthly(work: Path, shard: int, shards: int, limit: int | None) -> dict:
    """Reproduce the weighted receptor site-day rows for both OPE-266 treatments."""
    uniform = work / "ope266-march-august-source-month-20261203"
    aged = work / "ope266-march-august-age-weighted-20261204"
    provenance = _read_json(work / "ope188-residual-window-pilot-20261202/2021-05-inputs.json")
    first_lag, last_lag = provenance["residual_source_bins"]
    releases = pd.read_csv(uniform / "2021-05-used-hours.csv", parse_dates=["interval_start"])
    day_table = pd.read_csv(uniform / "2021-05-used-days.csv")
    assert len(releases) == 4073 and len(day_table) == 624
    flux, stage = _v3_flux(work)
    uniform_path, aged_path = (root / "2021-05-daily-native.h5" for root in (uniform, aged))
    results = {}
    with h5py.File(uniform_path) as uniform_ref, h5py.File(aged_path) as aged_ref:
        for ref in uniform_ref, aged_ref:
            assert ref.attrs["flux_stage"] == str(stage) and ref.attrs["units"] == "ppm"
            np.testing.assert_array_equal(ref["lat"][:], flux.lat)
            np.testing.assert_array_equal(ref["lon"][:], flux.lon)
        for site in sorted(releases.site.unique())[shard::shards]:
            days = day_table.loc[day_table.site == site, "day_index"].to_numpy()
            if limit is not None:
                days = days[:limit]
            hours = releases.loc[(releases.site == site) & releases.day_index.isin(days)]
            np.testing.assert_array_equal(hours.groupby("day_index").size().index, days)
            np.testing.assert_allclose(hours.groupby("day_index").weight.sum(), 1, atol=1e-12, rtol=0)
            # The final uniform May archive reused the May pilot inputs, with these exact footprint IDs.
            fp_path = Path(provenance["footprints"][site])
            with _open_footprint(fp_path) as footprint:
                site_rows = footprint.sel(time=hours.interval_start.to_numpy())
                modes = {}
                for mode, ref in (("uniform", uniform_ref), ("exponential", aged_ref)):
                    sums = np.zeros((len(_MONTHS), len(days), len(_BASE), len(flux.lat), len(flux.lon)))
                    for block in prepare_flux_period_rows(
                        site_rows,
                        flux,
                        period="month",
                        tail_end_hour=last_lag,
                        tail=mode,
                        block_size=24,
                        land_sources=_BASE[:3] if mode == "exponential" else (),
                        # OPE-266 built the age-weighted reference with a five-day e-folding time.
                        decay_days=5.0 if mode == "exponential" else None,
                    ):
                        assert block.attrs["resolved_hours"] == first_lag
                        selected = hours.set_index("interval_start").loc[block.time.values]
                        day_positions = np.searchsorted(days, selected.day_index)
                        periods = np.searchsorted(_MONTHS, block.flux_period.values)
                        np.testing.assert_array_equal(block.flux_period, _MONTHS[periods])
                        np.testing.assert_array_equal(block.source, list(_BASE))
                        for i, (day, weight) in enumerate(zip(day_positions, selected.weight, strict=True)):
                            sums[periods, day] += weight * block.fp_x_flux.isel(time=i).to_numpy()
                    if mode == "uniform":
                        uniform_ocean = sums[:, :, -1].copy()
                    else:
                        np.testing.assert_array_equal(sums[:, :, -1], uniform_ocean)
                    maxima = {}
                    for stamp, values in zip(_MONTHS, sums, strict=True):
                        month = pd.Timestamp(stamp).strftime("%Y-%m")
                        expected = ref[month][:, days, :].transpose(1, 0, 2).reshape(values.shape)
                        maximum = _maxima(values, expected, (0, 2, 3))
                        maxima[month] = dict(zip(_BASE, maximum.tolist(), strict=True))
                    modes[mode] = maxima
            results[site] = {
                "releases": len(hours),
                "site_days": days.tolist(),
                "flux": str(stage),
                "footprint": str(fp_path),
                "uniform_reference": str(uniform_path),
                "exponential_reference": str(aged_path),
                "ocean_identical": True,
                "max_abs_ppm_by_mode_month_source": modes,
                "passed": max(
                    value
                    for months in modes.values()
                    for sources in months.values()
                    for value in sources.values()
                )
                <= _ATOL_PPM,
            }
    return results


def main() -> None:
    """Run one parity shard and write its atomic, machine-readable receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("archive", "daily", "monthly"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--work", type=Path, default=_ROOT / "verification-games-work")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Only replay a small smoke subset of each shard.")
    args = parser.parse_args()
    if not (0 <= args.shard < args.shards) or (args.limit is not None and args.limit <= 0):
        parser.error("Require 0 <= shard < shards and a positive limit.")
    begin = time.monotonic()
    check = {"archive": _archive, "daily": _daily, "monthly": _monthly}[args.mode]
    results = check(args.work, args.shard, args.shards, args.limit)
    passed = results["passed"] if args.mode == "daily" else all(site["passed"] for site in results.values())
    with Path(flux_periods.__file__).open("rb") as implementation:
        digest = hashlib.file_digest(implementation, "sha256").hexdigest()
    receipt = {
        "mode": args.mode,
        "shard": args.shard,
        "shards": args.shards,
        "limit": args.limit,
        "passed": bool(results and passed),
        "atol_ppm": _ATOL_PPM,
        "results": results,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "elapsed_seconds": time.monotonic() - begin,
        "implementation_sha256": digest,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.mode}-{args.shard:03}.json"
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(path)
    print(path, "PASS" if receipt["passed"] else "FAIL", flush=True)
    if not receipt["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
