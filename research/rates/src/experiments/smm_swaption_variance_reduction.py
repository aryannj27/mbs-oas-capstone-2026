"""Compare Monte Carlo sampling methods for the cached SMM V3 30Y × 20Y swaption."""

import argparse
import csv
import json
from bisect import bisect_left
from collections import deque
from dataclasses import replace
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats.qmc import Sobol

from rates_engine._simulation import PricingRun
from rates_engine.config import Config, FACTORS, ROOT, STEPS_PER_YEAR

from .dense_surface_calibration import load_dense_quotes
from .dense_surface_jacobians import restore_model
from .dense_v3_parallel_calibration import CACHE_DIR, SURFACE_FILE
from .rates_engine_calibration import BASIS_POINTS, write_csv

PATHS = 100_000
DRAW_BATCH_SIZE = 8_192
METHODS = (
    ("standard_mc", False, False, False),
    ("antithetic_mc", False, False, True),
    ("scrambled_sobol_bridge", True, True, False),
    ("scrambled_sobol_bridge_antithetic", True, True, True),
)


def bridge_plan(steps, *, anchors=(), priority=()):
    dates = (0, *(anchors or (steps,)))
    if dates[-1] != steps or any(left >= right for left, right in zip(dates, dates[1:])):
        raise ValueError("Bridge anchors must increase from zero to the last time step")
    plan = []

    def add_point(left, middle, right):
        weight = (middle - left) / (right - left)
        plan.append((left, middle, right, weight, np.sqrt(weight * (right - middle))))

    known = list(dates)
    for middle in priority:
        position = bisect_left(known, middle)
        if position == 0 or position == len(known) or known[position] == middle:
            raise ValueError("Priority dates must be distinct interior dates outside the anchor set")
        add_point(known[position - 1], middle, known[position])
        known.insert(position, middle)

    intervals = deque(zip(known, known[1:]))
    while intervals:
        left, right = intervals.popleft()
        if right - left == 1:
            continue
        middle = (left + right) // 2
        add_point(left, middle, right)
        intervals.extend(((left, middle), (middle, right)))
    return plan


def bridge_increments(normals, plan, *, anchors=()):
    """Map independent normals to increments on a unit-spaced Brownian grid."""
    inputs = np.ascontiguousarray(np.moveaxis(normals, 1, 0))
    steps, paths, factors = inputs.shape
    levels = np.empty((steps + 1, paths, factors))
    levels[0] = 0.0
    dates = (0, *(anchors or (steps,)))
    for i, (left, right) in enumerate(zip(dates, dates[1:])):
        levels[right] = levels[left] + np.sqrt(right - left) * inputs[i]
    for i, (left, middle, right, weight, std) in enumerate(plan, len(dates) - 1):
        levels[middle] = (1 - weight) * levels[left] + weight * levels[right] + std * inputs[i]
    return np.moveaxis(np.diff(levels, axis=0), 0, 1)


def sample_payoffs(run, config, rng, *, sobol, bridge, antithetic, plan, paths=PATHS):
    draws = paths // 2 if antithetic else paths
    engine = Sobol(d=run.steps * FACTORS, scramble=True, rng=rng) if sobol else None
    estimates = np.empty(draws)
    for begin in range(0, draws, DRAW_BATCH_SIZE):
        end = min(begin + DRAW_BATCH_SIZE, draws)
        count = end - begin
        if engine is None:
            normals = rng.standard_normal((count, run.steps, FACTORS))
        else:
            # Consume the requested prefix of one scramble in bounded-memory batches.
            if begin == 0 and count < DRAW_BATCH_SIZE:
                uniforms = engine.random_base2((count - 1).bit_length())[:count]
            else:
                uniforms = engine.random(count)
            np.clip(uniforms, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), out=uniforms)
            normals = ndtri(uniforms, out=uniforms).reshape(count, run.steps, FACTORS)
        if bridge:
            normals = bridge_increments(normals, plan)
        payoffs, _ = run.run(run.model.parameters, normals, config, antithetic=antithetic)
        estimates[begin:end] = BASIS_POINTS * payoffs[:, 0]
    return estimates


def load_swaption():
    path = CACHE_DIR / "smm_v3_dense_S0.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    if ((entry["model"], entry["version"], entry["scenario"]) != ("SMM", "V3", "S0")
            or entry.get("factor_count", FACTORS) != FACTORS or not entry["converged"]):
        raise ValueError(f"Expected a converged three-factor SMM V3 baseline in {path}")
    config = replace(Config(), valuation_date=date.fromisoformat(entry["valuation_date"]),
                     history_start=date.fromisoformat(entry["history_start"]))
    training, _ = load_dense_quotes(SURFACE_FILE)
    model = restore_model("SMM", entry, config, training)
    swaption, = (item for item in model.fit.instruments if item.quote.label == "30y20y")
    return config, replace(model, fit=replace(model.fit, instruments=(swaption,)))


def load_saved_results(path, valuation_date, saved_methods):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = {row["method"]: row for row in csv.DictReader(handle)}
    parsed = {}
    for name, sobol, _, antithetic in saved_methods:
        row = rows[name]
        draws = PATHS // 2 if antithetic else PATHS
        if (int(row["paths"]) != PATHS or int(row["draws"]) != draws
                or row["valuation_date"] != valuation_date.isoformat()):
            raise ValueError(f"Saved result is incompatible with this run: {name}")
        variance = row.get("estimator_variance_bp_squared") or row["iid_estimator_variance_bp_squared"]
        runs = int(row["runs"]) if sobol else 1
        parsed[name] = float(variance), float(row["seconds"]), int(row["seed"]), runs
    return parsed


def run_experiment(output, *, workers, seed, sobol_runs, reuse_iid, only_method=None):
    config, model = load_swaption()
    config = replace(config, workers=workers)
    run = PricingRun(model, STEPS_PER_YEAR)
    plan = bridge_plan(run.steps)
    sequences = np.random.SeedSequence(seed).spawn(len(METHODS))
    summary, scramble_rows = [], []
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "variance_reduction.csv"
    scrambles_path = output / "scramble_estimates.csv"
    saved_methods = [method for method in METHODS if
                     method[0] != only_method and (only_method is not None or (reuse_iid and not method[1]))]
    saved = load_saved_results(summary_path, config.valuation_date, saved_methods) if saved_methods else {}
    saved_sobol = {name for name, sobol, _, _ in saved_methods if sobol}
    if saved_sobol:
        with scrambles_path.open(newline="", encoding="utf-8") as handle:
            scramble_rows.extend(row for row in csv.DictReader(handle) if row["method"] in saved_sobol)
    for (name, sobol, bridge, antithetic), sequence in zip(METHODS, sequences, strict=True):
        settings = dict(sobol=sobol, bridge=bridge, antithetic=antithetic, plan=plan)
        runs = sobol_runs if sobol else 1
        method_seed = seed
        if name in saved:
            variance, seconds, method_seed, runs = saved[name]
        elif sobol:
            estimates = np.empty(runs)
            timings = np.empty(runs)
            for i, scramble_seed in enumerate(sequence.spawn(runs)):
                started = perf_counter()
                estimates[i] = sample_payoffs(run, config, np.random.default_rng(scramble_seed), **settings).mean()
                timings[i] = perf_counter() - started
                if i == 0 or (i + 1) % 5 == 0 or i + 1 == runs:
                    print(f"{name} | {i + 1}/{runs} scrambles | {timings[:i + 1].mean():.2f}s per run", flush=True)
            variance = estimates.var(ddof=1)
            seconds = timings.mean()
            scramble_rows.extend(dict(method=name, scramble=i + 1, centered_estimate_bp=value, seconds=timings[i])
                                 for i, value in enumerate(estimates - estimates.mean()))
        else:
            started = perf_counter()
            payoffs = sample_payoffs(run, config, np.random.default_rng(sequence), **settings)
            variance = payoffs.var(ddof=1) / len(payoffs)
            seconds = perf_counter() - started
        if not np.isfinite(variance) or variance <= 0:
            raise ValueError(f"Expected a finite positive variance for {name}")
        baseline_variance = variance if not summary else summary[0]["estimator_variance_bp_squared"]
        standard_error = np.sqrt(variance)
        reduction = 100 * (1 - variance / baseline_variance)
        summary.append(dict(method=name, paths=PATHS, draws=PATHS // 2 if antithetic else PATHS,
                            sobol_dimension=run.steps * FACTORS if sobol else None, runs=runs,
                            variance_estimator="independent scramble means" if sobol else "IID sampling units",
                            estimator_variance_bp_squared=variance, standard_error_bp=standard_error,
                            variance_reduction_pct=reduction, seconds=seconds,
                            valuation_date=config.valuation_date, seed=method_seed))
        print(f"{name} | full-run standard error {standard_error:.4f} bp", flush=True)
    write_csv(summary_path, summary)
    write_csv(scrambles_path, scramble_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "smm_swaption_variance_reduction")
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--sobol-runs", type=int, default=20, help="Independent scrambles per Sobol method.")
    parser.add_argument("--reuse-iid", action="store_true", help="Reuse the IID rows from the existing results CSV.")
    parser.add_argument("--only-method", choices=[method[0] for method in METHODS],
                        help="Rerun this method and keep the other saved results.")
    args = parser.parse_args()
    if args.workers < 1 or args.seed < 0 or args.sobol_runs < 2:
        parser.error("Use positive workers, a nonnegative seed, and at least two independent scrambles")
    run_experiment(args.output, workers=args.workers, seed=args.seed, sobol_runs=args.sobol_runs,
                   reuse_iid=args.reuse_iid, only_method=args.only_method)


if __name__ == "__main__":
    main()
