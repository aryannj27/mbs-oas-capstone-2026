"""Time full-surface SMM pricing at the precision of 100,000 IID paths."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.rates_engine_calibration import quote_conversion, write_csv
from experiments.smm_swaption_variance_reduction import bridge_plan
from rates_engine.config import Config

from .efficient_simulation import (
    CONVERGENCE_PATHS, OUTPUT, SEED, SOBOL_PATHS, TIMING_RUNS, fitted_surface_run, timing_rows,
)
from .frozen_weight_accuracy import PATHS as MC_PATHS, mc_volatilities


def run_experiment(convergence_archive, output, *, seed, workers):
    config = replace(Config(), workers=workers)
    run, quotes = fitted_surface_run(config)
    labels = [quote.label for quote in quotes]
    with np.load(convergence_archive, allow_pickle=False) as saved:
        if (not np.array_equal(saved["quote_labels"], labels)
                or not np.array_equal(saved["sobol_paths"], SOBOL_PATHS)
                or saved["valuation_date"].item() != config.valuation_date.isoformat()):
            raise ValueError("The saved convergence sample uses a different surface or path grid")
        np.testing.assert_allclose(saved["parameters"], run.model.parameters, rtol=1e-10, atol=1e-12)
        sobol_prices = saved["sobol_bp"][:, :len(CONVERGENCE_PATHS)]
    sobol_variance = sobol_prices.var(axis=0, ddof=1)

    _, vol_se = mc_volatilities(run.model, config, seed=seed, name="Plain MC benchmark")
    # Undo the ATM premium-to-vol conversion. The standard error returned by
    # mc_volatilities already includes the division by sqrt(MC_PATHS).
    mc_variance = (vol_se / quote_conversion(run.instruments))**2
    sobol_mean = sobol_variance.mean(axis=1)
    mc_mean = mc_variance.mean()
    if not np.all(np.isfinite(mc_variance) & (mc_variance > 0)):
        raise FloatingPointError("Expected positive finite IID price variance for every quote")
    matches = np.flatnonzero(sobol_mean <= mc_mean)
    if not len(matches) or matches[0] == 0:
        raise ValueError("Expected the tested Sobol sizes to bracket the IID mean variance")
    upper = int(matches[0])
    bracket_counts = CONVERGENCE_PATHS[upper - 1:upper + 1]
    bracket_variances = sobol_mean[upper - 1:upper + 1]
    estimate = np.exp(np.interp(np.log(mc_mean), np.log(bracket_variances[::-1]), np.log(bracket_counts[::-1])))
    timed_paths = CONVERGENCE_PATHS[upper]
    print(f"Estimated equivalent Sobol count {estimate:,.0f}. Timing {timed_paths:,} Sobol and {MC_PATHS:,} plain MC paths.",
          flush=True)
    timings = timing_rows(run, config, np.random.SeedSequence(seed).spawn(1)[0], timed_paths,
                          bridge_plan(run.steps), plain_paths=MC_PATHS)
    medians = {method: np.median([row["seconds"] for row in timings if row["method"] == method])
               for method in ("plain_mc", "sobol_bridge")}
    coverage = (sobol_variance <= mc_variance).sum(axis=1)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "timing.csv", timings)
    write_csv(output / "variance_by_quote.csv", [
        dict(quote=q.label, expiry_years=q.expiry, tenor_years=q.tenor, mc_100000_variance_bp_squared=mc_variance[i],
             **{f"sobol_{count}_variance_bp_squared": sobol_variance[j, i]
                for j, count in enumerate(CONVERGENCE_PATHS)})
        for i, q in enumerate(quotes)
    ])
    write_csv(output / "variance_by_path_count.csv", [
        dict(sobol_paths=count, sobol_mean_variance_bp_squared=sobol_mean[i],
             mc_100000_mean_variance_bp_squared=mc_mean, quotes_at_or_below_mc=int(coverage[i]))
        for i, count in enumerate(CONVERGENCE_PATHS)
    ])
    speedup = medians["plain_mc"] / medians["sobol_bridge"]
    write_csv(output / "summary.csv", [dict(
        quotes=len(quotes), seed=seed, workers=workers, timing_runs_per_method=TIMING_RUNS,
        plain_mc_paths=MC_PATHS, plain_mc_mean_variance_bp_squared=mc_mean,
        interpolated_sobol_paths=estimate, timed_sobol_paths=timed_paths,
        timed_sobol_mean_variance_bp_squared=sobol_mean[upper],
        timed_sobol_quotes_at_or_below_mc=int(coverage[upper]),
        plain_mc_median_seconds=medians["plain_mc"], sobol_median_seconds=medians["sobol_bridge"],
        timing_speedup=speedup,
    )])
    print(f"Median full-surface time {medians['plain_mc']:.3f}s vs {medians['sobol_bridge']:.3f}s ({speedup:.2f}x)",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convergence-archive", type=Path, default=OUTPUT / "price_estimates.npz")
    parser.add_argument("--output", type=Path, default=OUTPUT / "speedup_100k")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=Config.workers)
    args = parser.parse_args()
    if args.seed < 0 or args.workers < 1:
        parser.error("Use a nonnegative seed and a positive worker count")
    run_experiment(args.convergence_archive, args.output, seed=args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
