"""Fit frozen-weight market models and validate them with plain spot-measure MC."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from experiments.dense_surface_calibration import load_dense_quotes
from experiments.dense_v3_parallel_calibration import SURFACE_FILE
from experiments.rates_engine_calibration import BASIS_POINTS, quote_conversion, write_csv
from rates_engine._simulation import PricingRun
from rates_engine.config import Config, FACTORS, ROOT, STEPS_PER_YEAR
from rates_engine.lmm.calibrate import calibrate as calibrate_lmm
from rates_engine.smm.calibrate import calibrate as calibrate_smm


PATHS = 100_000
BATCH_SIZE = 5_000
SEED = 20261126
FIGURES = ROOT / "docs" / "rates_research" / "figures"
OUTPUT = ROOT / "outputs" / "rates_research" / "frozen_weight_accuracy"


def maturity_label(years):
    return f"{12 * years:g}M" if years < 1 else f"{years:g}Y"


def mc_volatilities(model, config, *, seed, name):
    run = PricingRun(model, STEPS_PER_YEAR)
    rng = np.random.default_rng(seed)
    total = np.zeros(len(run.instruments))
    squares = np.zeros_like(total)
    started = perf_counter()
    for begin in range(0, PATHS, BATCH_SIZE):
        end = min(PATHS, begin + BATCH_SIZE)
        draws = rng.standard_normal((end - begin, run.steps, FACTORS))
        payoffs, _ = run.run(model.parameters, draws, config, antithetic=False)
        total += payoffs.sum(axis=0)
        squares += np.einsum("pq,pq->q", payoffs, payoffs)
        if end % 25_000 == 0 or end == PATHS:
            print(f"{name} | {end:,}/{PATHS:,} IID paths in {perf_counter() - started:.1f}s", flush=True)

    mean = total / PATHS
    sample_variance = np.maximum(0.0, (squares - total * mean) / (PATHS - 1))
    conversion = BASIS_POINTS * quote_conversion(run.instruments)
    return conversion * mean, conversion * np.sqrt(sample_variance / PATHS)


def plot_relative_errors(records, field, maximum, output):
    expiries = sorted({row["expiry_years"] for row in records})
    tenors = sorted({row["tenor_years"] for row in records})
    expiry_index = {value: index for index, value in enumerate(expiries)}
    tenor_index = {value: index for index, value in enumerate(tenors)}
    scale = TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#e6e6e6")
    with plt.rc_context({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42}):
        figure, axes = plt.subplots(1, 2, figsize=(8, 4.15), sharey=True, layout="constrained")
        for name, axis in zip(("LMM", "SMM"), axes, strict=True):
            grid = np.full((len(expiries), len(tenors)), np.nan)
            for row in records:
                if row["model"] == name:
                    grid[expiry_index[row["expiry_years"]], tenor_index[row["tenor_years"]]] = row[field]
            image = axis.imshow(grid, norm=scale, cmap=cmap, aspect="auto", interpolation="nearest")
            axis.set_title(name, fontsize=12, pad=7)
            axis.set_xlabel("Swap tenor")
            axis.set_xticks(np.arange(len(tenors)), [maturity_label(tenor) for tenor in tenors],
                            rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
            axis.set_yticks(np.arange(len(expiries)), [maturity_label(expiry) for expiry in expiries], fontsize=8)
            axis.set_xticks(np.arange(-0.5, len(tenors), 1), minor=True)
            axis.set_yticks(np.arange(-0.5, len(expiries), 1), minor=True)
            axis.grid(which="minor", color="#ffffff", linewidth=0.35, alpha=0.6)
            axis.tick_params(which="both", length=0)
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[0].set_ylabel("Option expiry")
        figure.colorbar(image, ax=axes, shrink=0.91, pad=0.03, label="Relative normal-volatility error (%)")
        figure.savefig(output)
        plt.close(figure)


def run_experiment(output, figures, *, seed, workers):
    config = replace(Config(), workers=workers)
    training, holdouts = load_dense_quotes(SURFACE_FILE)
    quotes = tuple(sorted((*training, *holdouts), key=lambda quote: (quote.expiry, quote.tenor)))
    labels = [quote.label for quote in quotes]
    market = BASIS_POINTS * np.array([quote.normal_vol for quote in quotes])
    records, summary = [], []
    for name in ("LMM", "SMM"):
        print(f"{name} | fitting all {len(quotes)} quotes using frozen weights", flush=True)
        if name == "LMM":
            model = calibrate_lmm(config, quotes=quotes, weight_method="rebonato", exhaustion_only=True)
        else:
            model = calibrate_smm(config, quotes=quotes, weight_method="two_rate", frozen_only=True,
                                  exhaustion_only=True)
        if not model.fit.success:
            raise RuntimeError(f"{name} frozen-weight fit failed: {model.fit.message}")
        if [option.quote.label for option in model.fit.instruments] != labels:
            raise ValueError(f"{name} changed the calibration surface")

        fitted = BASIS_POINTS * model.fit.frozen_normal_volatilities
        mc, mc_se = mc_volatilities(model, config, seed=seed, name=name)
        calibration_error = fitted - market
        validation_error = mc - market
        calibration_relative = 100 * calibration_error / market
        validation_relative = 100 * validation_error / market
        peak = int(np.argmax(np.abs(validation_relative)))
        summary.append(dict(
            model=name, calibration_rmse_bp=np.sqrt(np.mean(calibration_error**2)),
            mc_validation_rmse_bp=np.sqrt(np.mean(validation_error**2)),
            mc_max_abs_relative_error_pct=abs(validation_relative[peak]),
            max_error_expiry=maturity_label(quotes[peak].expiry), max_error_tenor=maturity_label(quotes[peak].tenor),
        ))
        records.extend(dict(model=name, quote=quote.label, expiry_years=quote.expiry, tenor_years=quote.tenor,
                            market_normal_vol_bp=market[i], calibration_normal_vol_bp=fitted[i],
                            mc_normal_vol_bp=mc[i], mc_normal_vol_standard_error_bp=mc_se[i],
                            calibration_relative_error_pct=calibration_relative[i],
                            mc_relative_error_pct=validation_relative[i])
                       for i, quote in enumerate(quotes))
        print(f"{name} | fit RMSE {summary[-1]['calibration_rmse_bp']:.3f} bp | "
              f"MC RMSE {summary[-1]['mc_validation_rmse_bp']:.3f} bp", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "relative_errors.csv", records)
    panels = {"calibration_relative_error_pct": "frozen_weight_calibration_errors.pdf",
              "mc_relative_error_pct": "frozen_weight_mc_validation_errors.pdf"}
    maximum = max(abs(row[field]) for row in records for field in panels)
    for field, filename in panels.items():
        plot_relative_errors(records, field, maximum, figures / filename)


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
