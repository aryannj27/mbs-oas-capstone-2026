"""Measure SMM price variance and convergence across the ATM SOFR swaption surface."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats.qmc import Sobol

from experiments.dense_surface_calibration import load_dense_quotes
from experiments.dense_v3_parallel_calibration import SURFACE_FILE
from experiments.rates_engine_calibration import BASIS_POINTS, write_csv
from experiments.smm_swaption_variance_reduction import bridge_increments, bridge_plan
from rates_engine._simulation import PricingRun
from rates_engine.config import Config, FACTORS, ROOT, STEPS_PER_YEAR
from rates_engine.smm.calibrate import calibrate

from .frozen_weight_accuracy import FIGURES, maturity_label, plt

BENCHMARK_PATHS = 25_000
CONVERGENCE_PATHS = (1_024, 2_048, 4_096, 8_192, 16_384)
SOBOL_PATHS = (*CONVERGENCE_PATHS, BENCHMARK_PATHS)
REPLICATIONS = 100
TIMING_RUNS = 9
BLOCK_SIZE = 8_192
SEED = 20261126
OUTPUT = ROOT / "outputs" / "rates_research" / "efficient_simulation"


def price_surface(run, config, rng, counts, *, bridge=None):
    """Price prefixes of one simulation, using the same paths across all quotes."""
    sampler = Sobol(d=run.steps * FACTORS, scramble=True, rng=rng) if bridge is not None else None
    total = np.zeros(len(run.instruments))
    estimates = []
    target = iter(counts)
    next_count = next(target)
    for begin in range(0, counts[-1], BLOCK_SIZE):
        end = min(counts[-1], begin + BLOCK_SIZE)
        shape = (end - begin, run.steps, FACTORS)
        if sampler is None:
            normals = rng.standard_normal(shape)
        else:
            uniforms = sampler.random(shape[0])
            np.clip(uniforms, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), out=uniforms)
            normals = bridge_increments(ndtri(uniforms, out=uniforms).reshape(shape), bridge)
        payoffs, _ = run.run(run.model.parameters, normals, config, antithetic=False)
        while next_count is not None and next_count <= end:
            prefix = payoffs[:next_count - begin].sum(axis=0)
            estimates.append(BASIS_POINTS * (total + prefix) / next_count)
            next_count = next(target, None)
        total += payoffs.sum(axis=0)
    return np.asarray(estimates)


def fit_exponent(variances):
    log_n = np.log(CONVERGENCE_PATHS)
    log_variance = np.log(variances)
    slopes, intercepts = np.polyfit(log_n, log_variance, 1)
    error = log_variance - (log_n.reshape((-1,) + (1,) * slopes.ndim) * slopes + intercepts)
    total = np.sum((log_variance - log_variance.mean(axis=0))**2, axis=0)
    return -slopes, 1 - np.sum(error**2, axis=0) / total


def heatmap(instruments, values, colorbar, decimals, output):
    expiries = sorted({quote.expiry for quote in instruments})
    tenors = sorted({quote.quote.tenor for quote in instruments})
    grid = np.full((len(expiries), len(tenors)), np.nan)
    for option, value in zip(instruments, values, strict=True):
        grid[expiries.index(option.expiry), tenors.index(option.quote.tenor)] = value

    figure, axis = plt.subplots(figsize=(7.5, 5.3), layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="#e6e6e6")
    image = axis.imshow(grid, cmap=cmap, aspect="auto", interpolation="nearest")
    axis.set(xlabel="Swap tenor", ylabel="Option expiry")
    axis.set_xticks(np.arange(len(tenors)), [maturity_label(t) for t in tenors])
    axis.set_yticks(np.arange(len(expiries)), [maturity_label(t) for t in expiries])
    axis.set_xticks(np.arange(-0.5, len(tenors), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(expiries), 1), minor=True)
    axis.tick_params(which="both", length=0, labelsize=8)
    axis.grid(which="minor", color="white", linewidth=0.4, alpha=0.55)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for i, j in zip(*np.where(np.isfinite(grid)), strict=True):
        value = grid[i, j]
        rgb = np.asarray(cmap(image.norm(value))[:3])
        color = "black" if rgb @ np.array([0.213, 0.715, 0.072]) > 0.525 else "white"
        axis.text(j, i, f"{value:.{decimals}f}", ha="center", va="center", color=color, fontsize=7)
    figure.colorbar(image, ax=axis, pad=0.02, label=colorbar)
    figure.savefig(output)
    plt.close(figure)


def plot_mean_variance(variances, regular_variance, exponent, output):
    counts = np.array(CONVERGENCE_PATHS)
    reference_counts = np.r_[counts, BENCHMARK_PATHS]
    figure, axis = plt.subplots(figsize=(6.9, 4.15), layout="constrained")
    axis.loglog(counts, variances, "o-", color="#154d70", label=rf"Sobol + bridge ($\alpha={exponent:.2f}$)")
    axis.loglog(reference_counts, regular_variance * BENCHMARK_PATHS / reference_counts, "--", color="#7c6254",
                label=r"Plain MC $N^{-1}$, scaled from benchmark")
    axis.scatter(BENCHMARK_PATHS, regular_variance, marker="D", color="#7c6254", label="Plain MC benchmark")
    axis.set(xlabel="Paths per price estimate", ylabel="Mean price-estimator variance (bp²)")
    axis.set_xticks(reference_counts, [f"{count:,}" for count in reference_counts])
    axis.set_xticks([], minor=True)
    axis.grid(which="major", alpha=0.22)
    axis.legend(frameon=False)
    figure.savefig(output)
    plt.close(figure)


def timing_rows(run, config, streams, equivalent_paths, sobol_bridge, *, plain_paths=BENCHMARK_PATHS):
    rows = []
    for trial, seed in enumerate(streams.spawn(TIMING_RUNS), 1):
        for method, count, bridge, sequence in zip(
            ("plain_mc", "sobol_bridge"), (plain_paths, equivalent_paths),
            (None, sobol_bridge), seed.spawn(2), strict=True,
        ):
            rng = np.random.default_rng(sequence)
            started = perf_counter()
            price_surface(run, config, rng, (count,), bridge=bridge)
            rows.append(dict(method=method, paths=count, trial=trial, seconds=perf_counter() - started))
    return rows


def fitted_surface_run(config):
    training, holdouts = load_dense_quotes(SURFACE_FILE)
    quotes = tuple(sorted((*training, *holdouts), key=lambda quote: (quote.expiry, quote.tenor)))
    print(f"Fitting the frozen-weight SMM to {len(quotes)} quotes", flush=True)
    model = calibrate(config, quotes=quotes, weight_method="two_rate", frozen_only=True, exhaustion_only=True)
    run = PricingRun(model, STEPS_PER_YEAR)
    if not model.fit.success or [q.quote for q in run.instruments] != list(quotes) or run.steps != 360:
        raise ValueError("Expected the converged frozen-weight SMM on the full 30Y-expiry surface")
    return run, quotes


def run_experiment(output, figures, *, seed, workers):
    config = replace(Config(), workers=workers)
    run, quotes = fitted_surface_run(config)
    model = run.model
    mc_stream, sobol_stream, timing_stream = np.random.SeedSequence(seed).spawn(3)
    bridge = bridge_plan(run.steps)
    plain_prices = np.empty((REPLICATIONS, len(quotes)))
    sobol_prices = np.empty((REPLICATIONS, len(SOBOL_PATHS), len(quotes)))
    started = perf_counter()
    for i, (mc_seed, sobol_seed) in enumerate(zip(mc_stream.spawn(REPLICATIONS),
                                                sobol_stream.spawn(REPLICATIONS), strict=True), 1):
        plain_prices[i - 1], = price_surface(run, config, np.random.default_rng(mc_seed), (BENCHMARK_PATHS,))
        sobol_prices[i - 1] = price_surface(run, config, np.random.default_rng(sobol_seed), SOBOL_PATHS, bridge=bridge)
        if i == 1 or i % 10 == 0:
            print(f"Completed {i}/{REPLICATIONS} independent replications in {perf_counter() - started:.1f}s", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "price_estimates.npz", quote_labels=[quote.label for quote in quotes],
                        parameters=model.parameters, plain_mc_bp=plain_prices, sobol_bp=sobol_prices,
                        mc_paths=BENCHMARK_PATHS, sobol_paths=SOBOL_PATHS, seed=seed, workers=workers,
                        valuation_date=config.valuation_date.isoformat())
    plain_variance = plain_prices.var(axis=0, ddof=1)
    all_sobol_variances = sobol_prices.var(axis=0, ddof=1)
    if not all(np.all(np.isfinite(values) & (values > 0)) for values in (plain_variance, all_sobol_variances)):
        raise FloatingPointError("Expected positive finite price variances across replications")
    convergence, benchmark = all_sobol_variances[:-1], all_sobol_variances[-1]
    reduction = 100 * (1 - benchmark / plain_variance)
    alpha, r_squared = fit_exponent(convergence)
    mean_variance = convergence.mean(axis=1)
    mean_alpha, mean_r_squared = fit_exponent(mean_variance)
    base_mean = plain_variance.mean()
    equivalent = next((i for i, variance in enumerate(mean_variance) if variance <= base_mean), None)
    if equivalent is None:
        raise RuntimeError("No convergence sample reached the plain-MC surface-mean variance")
    equivalent_paths = CONVERGENCE_PATHS[equivalent]
    print(f"Timing plain MC at {BENCHMARK_PATHS:,} paths and Sobol at {equivalent_paths:,} paths", flush=True)
    timings = timing_rows(run, config, timing_stream, equivalent_paths, bridge)
    medians = {method: np.median([row["seconds"] for row in timings if row["method"] == method])
               for method in ("plain_mc", "sobol_bridge")}

    coordinates = [dict(quote=q.label, expiry_years=q.expiry, tenor_years=q.tenor) for q in quotes]
    write_csv(output / "variance_reduction.csv", [
        dict(**row, paths=BENCHMARK_PATHS, replications=REPLICATIONS, plain_mc_variance_bp_squared=plain_variance[i],
             sobol_bridge_variance_bp_squared=benchmark[i], variance_reduction_pct=reduction[i])
        for i, row in enumerate(coordinates)
    ])
    write_csv(output / "convergence_by_quote.csv", [
        dict(**row, alpha=alpha[i], r_squared=r_squared[i],
             **{f"variance_{count}_bp_squared": convergence[j, i] for j, count in enumerate(CONVERGENCE_PATHS)})
        for i, row in enumerate(coordinates)
    ])
    write_csv(output / "convergence_summary.csv", [
        dict(paths=count, replications=REPLICATIONS, mean_variance_bp_squared=mean_variance[i],
             median_variance_bp_squared=np.median(convergence[i]),
             quotes_at_or_below_mc_benchmark=int(np.count_nonzero(convergence[i] <= plain_variance)))
        for i, count in enumerate(CONVERGENCE_PATHS)
    ])
    write_csv(output / "timing.csv", timings)
    write_csv(output / "summary.csv", [dict(
        quotes=len(quotes), replications=REPLICATIONS, seed=seed, workers=workers,
        benchmark_paths=BENCHMARK_PATHS, plain_mc_mean_variance_bp_squared=base_mean,
        sobol_benchmark_mean_variance_bp_squared=benchmark.mean(),
        mean_reduction_pct=reduction.mean(), median_reduction_pct=np.median(reduction),
        min_reduction_pct=reduction.min(), max_reduction_pct=reduction.max(),
        quotes_with_lower_variance=int(np.count_nonzero(reduction > 0)),
        median_quote_alpha=np.median(alpha), min_quote_alpha=alpha.min(), max_quote_alpha=alpha.max(),
        mean_variance_alpha=mean_alpha, mean_variance_r_squared=mean_r_squared,
        sobol_equivalent_paths=equivalent_paths, sobol_equivalent_mean_variance_bp_squared=mean_variance[equivalent],
        sobol_equivalent_quotes_at_or_below_mc=int(np.count_nonzero(convergence[equivalent] <= plain_variance)),
        plain_mc_median_seconds=medians["plain_mc"], sobol_median_seconds=medians["sobol_bridge"],
        timing_speedup=medians["plain_mc"] / medians["sobol_bridge"],
    )])

    with plt.rc_context({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42}):
        heatmap(run.instruments, reduction, "Price variance reduction (%)", 1,
                figures / "sobol_variance_reduction.pdf")
        heatmap(run.instruments, alpha, r"Estimated variance exponent $\alpha$", 2,
                figures / "sobol_convergence_exponents.pdf")
        plot_mean_variance(mean_variance, base_mean, mean_alpha, figures / "sobol_mean_variance_convergence.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=Config.workers)
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 1:
        parser.error("Use a nonnegative seed and a positive worker count")
    run_experiment(args.output, args.figures, seed=args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
