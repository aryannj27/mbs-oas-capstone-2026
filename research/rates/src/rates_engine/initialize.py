"""Populate the historical curve and antithetic innovation caches."""
from dataclasses import asdict
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from threading import Lock
from zipfile import BadZipFile

import numpy as np

from .config import Config, CURVE_LIMIT, FACTORS, PACKAGE, STEPS_PER_YEAR, TERMINAL

REFERENCE = PACKAGE / "term_structure"
REFERENCE_LOCK = Lock()


def _reference_module(name, filename):
    spec = spec_from_file_location(name, REFERENCE / filename)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reference():
    # The instructor entry points use absolute imports and share main.py.
    with REFERENCE_LOCK:
        sys.path.insert(0, str(REFERENCE))
        previous_main = sys.modules.get("main")
        try:
            main = _reference_module("_rates_curve_main", "main.py")
            sys.modules["main"] = main
            history = _reference_module("_rates_curve_history", "full_history_driver.py")
        finally:
            sys.path.remove(str(REFERENCE))
            if previous_main is None:
                sys.modules.pop("main", None)
            else:
                sys.modules["main"] = previous_main
    return main, history


def _atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, prefix=path.name, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _curve_sources(config):
    paths = {str(path.relative_to(REFERENCE)): path for path in (
        REFERENCE / "main.py", REFERENCE / "full_history_driver.py",
        *sorted((REFERENCE / "sofr_curve").glob("*.py")),
    )}
    for name in ("FedFundsFuturesData.csv", "OvernightRates202602to08.csv",
                 "SOFRFuturesData.csv", "SOFRSwapdataCSV.csv"):
        paths[f"data/{name}"] = config.data_dir / name
    return {name: sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def _read_curve(path, expected, grid, day, index):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        state = json.loads(data["state_json"].item())
        discounts = data["discount_factors"].copy()
        valid = (all(metadata.get(key) == value for key, value in expected.items() if key != "dates")
                 and metadata["dates"][:index + 1] == expected["dates"][:index + 1]
                 and np.array_equal(data["grid"], grid)
                 and discounts.shape == grid.shape
                 and np.all(np.isfinite(discounts)) and np.all(discounts > 0)
                 and np.isclose(discounts[0], 1.0)
                 and state["valuation_date"] == day.isoformat())
    if not valid:
        raise ValueError(f"Curve cache date, grid, configuration or inputs changed: {path}")
    return discounts, state


def curve_history(config=Config(), *, allow_missing_valuation_swaps=False):
    """Return validated 0–30Y curves, optionally allowing partial OIS quotes on the final date."""
    main, driver = _reference()
    history = driver.HistoricalMarketData.from_directory(config.data_dir)
    dates = [
        day for day in sorted(history.overnight_rows)
        if config.history_start <= day <= config.valuation_date
        and driver._is_full_cross_section(history, day)[0]
    ]
    if allow_missing_valuation_swaps and (not dates or dates[-1] != config.valuation_date):
        _, reasons = driver._is_full_cross_section(history, config.valuation_date)
        if (reasons and all(reason.startswith("missing swap quotes:") for reason in reasons)
                and history.snapshot(config.valuation_date).sofr_swaps):
            dates.append(config.valuation_date)
    if not dates or dates[-1] != config.valuation_date:
        raise ValueError(f"No complete curve input cross-section for {config.valuation_date}")
    curve_config = main.build_default_config()
    grid = np.arange(0.0, CURVE_LIMIT + 0.25, 0.25)
    metadata = json.loads(json.dumps(dict(
        cache_version=1, dates=[d.isoformat() for d in dates], grid_years=grid.tolist(),
        curve_config=asdict(curve_config), source_sha256=_curve_sources(config),
    )))
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    calibrator = None
    previous = None
    output = {}
    for index, day in enumerate(dates):
        path = config.cache_dir / f"curve_{day:%Y%m%d}.npz"
        if calibrator is None and path.exists():
            try:
                discounts, state = _read_curve(path, metadata, grid, day, index)
            except (ValueError, KeyError, OSError, EOFError, BadZipFile):
                pass
            else:
                output[day] = discounts
                previous = driver.CurveState(**state)
                continue
        # A changed date invalidates the suffix because the reference fit
        # uses the previous day's spline as a temporal regularization target.
        if calibrator is None:
            calibrator = driver.HybridCurveCalibrator(curve_config, sofr_calendar=history.calendar)
        snapshot = history.snapshot(day)
        result = calibrator.calibrate(snapshot, previous_state=previous)
        if not result.sofr_basis.success or not result.spline.success:
            raise RuntimeError(f"SOFR curve calibration failed on {day}")
        discounts = np.asarray(result.curve.discount(grid))
        if not np.all(np.isfinite(discounts)) or np.any(discounts <= 0):
            raise FloatingPointError(f"Invalid discount factors on {day}")
        previous = driver.CurveState.from_calibration(snapshot, result)

        def write(temporary):
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, grid=grid, discount_factors=discounts,
                                    metadata=np.array(json.dumps(metadata)),
                                    state_json=np.array(previous.to_json()))

        _atomic(path, write)
        output[day] = discounts
    return grid, output


def shock_cache(config=Config(), steps_per_year=STEPS_PER_YEAR):
    """Store the positive Gaussian member of each pair and its stable 1-based ID."""
    shape = (config.shock_pairs, int(TERMINAL * steps_per_year), FACTORS)
    if shape[0] < 1:
        raise ValueError("shock_pairs must be positive")
    config.cache_dir.mkdir(parents=True, exist_ok=True)
    path = config.cache_dir / f"normals_{steps_per_year}_{config.shock_seed}_{shape[0]}.npy"
    ids_path = path.with_name(path.stem + "_pair_ids.npy")
    if not path.exists():
        def write(temporary):
            generator = np.random.default_rng(config.shock_seed)
            draws = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float64, shape=shape)
            for begin in range(0, shape[0], 256):
                block = draws[begin:begin + 256]
                generator.standard_normal(block.shape, out=block)
            draws.flush()

        _atomic(path, write)
    if not ids_path.exists():
        def write_ids(temporary):
            with temporary.open("wb") as handle:
                np.save(handle, np.arange(1, shape[0] + 1, dtype=np.int64))

        _atomic(ids_path, write_ids)
    normals = np.load(path, mmap_mode="r", allow_pickle=False)
    ids = np.load(ids_path, mmap_mode="r", allow_pickle=False)
    if normals.shape != shape or normals.dtype != np.float64 or not np.array_equal(ids, np.arange(1, shape[0] + 1)):
        raise ValueError(f"Invalid innovations cache: {path}")
    return normals, ids


def initialize(config=Config()):
    grid, history = curve_history(config)
    normals, ids = shock_cache(config)
    return grid, history, normals, ids


if __name__ == "__main__":
    _, history, normals, _ = initialize()
    print(f"Initialized {len(history)} curves and {2 * len(normals):,} antithetic paths.")
