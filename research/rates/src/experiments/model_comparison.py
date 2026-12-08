"""Run the LMM/SMM comparison specified in the model comparison instructions."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from rates_engine._calibration import FrozenPricer
from rates_engine._mc_calibration import fit_mc
from rates_engine._simulation import PricingRun
from rates_engine.config import Config, ROOT, STEPS_PER_YEAR
from rates_engine.curve import AnnualCurve, fixed_schedule
from rates_engine.initialize import shock_cache
from rates_engine.lmm.calibrate import _frozen_seed, calibrate as calibrate_lmm
from rates_engine.lmm.calibrate import frozen_weights as lmm_weights
from rates_engine.quotes import SQRT_2PI, Quote, Swaption, load_quotes
from rates_engine.smm.calibrate import calibrate as calibrate_smm
from rates_engine.smm.calibrate import frozen_weights as smm_weights

if __package__:
    from .rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, plot_surfaces, surface_rows, write_csv
else:
    from rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, plot_surfaces, surface_rows, write_csv

BUMP_BP = 1.0
SCENARIOS = (("S0", 0.0), ("S+1", BUMP_BP), ("S-1", -BUMP_BP))
VERSIONS = ("V1", "V2", "V3")
FAMILIES = ("LMM", "SMM")
EXPIRY, TENOR = 3.0, 7.0


def fit_model(family, version, config, quotes, *, max_mc_evaluations, progress):
    weight_method = {"LMM": "rebonato", "SMM": "two_rate"}[family]
    if version == "V2":
        weight_method = "hull_white"

    if family == "SMM":
        return calibrate_smm(
            config, quotes=quotes, weight_method=weight_method, frozen_only=version != "V3",
            exhaustion_only=True, max_mc_evaluations=max_mc_evaluations, progress=progress,
        )
    if version == "V3":
        seed, surrogate = _frozen_seed(config, quotes, 600, weight_method=weight_method)
        return fit_mc(seed, surrogate, config, max_mc_evaluations=max_mc_evaluations,
                      early_stop=False, exhaustion_only=True, progress=progress)
    return calibrate_lmm(config, quotes=quotes, weight_method=weight_method, exhaustion_only=True)


def atm_swaption(curve):
    end = EXPIRY + TENOR
    dates, accruals = fixed_schedule(EXPIRY, end)
    annuity = float(curve(dates) @ accruals)
    strike = float((curve(EXPIRY) - curve(end)) / annuity)
    return Swaption(Quote("3y7y", EXPIRY, TENOR, np.nan), dates, accruals, strike, annuity, np.nan)


def black_premium_bp(family, version, model, target):
    starts = model.maturity_grid[:-1]
    instruments = (target,)
    if family == "LMM":
        method = "rebonato" if version == "V1" else "hull_white"
        weights = lmm_weights(instruments, model.curve, model.maturity_grid, weight_method=method)
    else:
        method = "two_rate" if version == "V1" else "hull_white"
        weights = smm_weights(instruments, AnnualCurve(model.curve, starts), weight_method=method)
    frozen = FrozenPricer(instruments, starts, model.historical_loadings, weights)
    # The ATM normal vol is the exact premium-equivalent transform of the Black vol.
    normal_vol, = frozen.normal(model.parameters)
    return float(BASIS_POINTS * target.annuity * np.sqrt(target.expiry) * normal_vol / SQRT_2PI)


def mc_payoffs(model, instruments, draws, config):
    pricing_model = replace(model, fit=replace(model.fit, instruments=instruments))
    run = PricingRun(pricing_model, STEPS_PER_YEAR)
    payoffs, _ = run.run(model.parameters, draws, config)
    return payoffs


def run_experiment(config, output, cache, *, max_mc_evaluations):
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    market = load_quotes(config.data_dir / "USDNvols.xlsx", config.valuation_date)
    if any((quote.expiry, quote.tenor) == (EXPIRY, TENOR) for quote in market):
        raise ValueError("The pricing swaption must be outside the calibration surface")
    normals, pair_ids = shock_cache(config)
    first = config.calibration_pairs
    draws = normals[first:first + config.validation_pairs]
    prices, mc_target = {}, {}
    surface_tables = {version: {} for version in VERSIONS}
    fit_table, baseline_rows, price_rows = [], [], []
    expected_quotes = target = None

    for scenario, bump in SCENARIOS:
        quotes = tuple(replace(q, normal_vol=q.normal_vol + bump / BASIS_POINTS) for q in market)
        for version in VERSIONS:
            for family in FAMILIES:
                name = f"{family} {version}"
                print(f"{name} {scenario} | calibrating at {bump:+g} normal-vol bp", flush=True)

                def progress(evaluation, errors):
                    metric = "invalid" if errors is None else f"{error_metrics(errors * BASIS_POINTS)[0]:.3f} bp"
                    print(f"  {name} {scenario} | MC evaluation {evaluation} | RMSE {metric}", flush=True)

                started = perf_counter()
                model = fit_model(family, version, config, quotes, max_mc_evaluations=max_mc_evaluations,
                                  progress=progress)
                elapsed = perf_counter() - started
                fit = model.fit
                labels = tuple(item.quote.label for item in fit.instruments)
                if expected_quotes is None:
                    expected_quotes = labels
                    target = atm_swaption(model.curve)
                if labels != expected_quotes:
                    raise ValueError("The calibrations must use the same ordered quote set")
                vol_errors = BASIS_POINTS * (fit.normal_volatilities - [i.quote.normal_vol for i in fit.instruments])
                rmse, maximum = error_metrics(vol_errors)
                fitted_with_mc = version == "V3"
                fit_row = dict(model=family, version=version, scenario=scenario, market_bump_bp=bump,
                               pricing="MC" if fitted_with_mc else "Black", fit_rmse_bp=rmse,
                               fit_max_abs_error_bp=maximum, calibration_seconds=elapsed,
                               evaluations=fit.evaluations, converged=fit.success,
                               early_stopped=fit.early_stopped, termination=fit.message)

                path = cache / f"{family.lower()}_{version.lower()}_{scenario}.json"
                entry = dict(**fit_row, valuation_date=config.valuation_date.isoformat(),
                             history_start=config.history_start.isoformat(), quotes=labels,
                             calibration_pairs=fit.calibration_pairs, calibration_seed=fit.calibration_seed,
                             parameters=dict(zip(PARAMETERS, model.parameters.tolist(), strict=True)))
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                temporary.replace(path)

                validation_rmse = validation_max = None
                if scenario == "S0":
                    instruments = (*fit.instruments, target) if fitted_with_mc else fit.instruments
                    payoffs = mc_payoffs(model, instruments, draws, config)
                    rows, _, (validation_rmse, validation_max) = surface_rows(model, payoffs[:, :len(labels)])
                    for row in rows:
                        market_bp = row["market_normal_vol_bp"]
                        row["calibration_relative_error_pct"] = 100 * (
                            row["calibration_normal_vol_bp"] - market_bp
                        ) / market_bp
                    surface_tables[version][family] = rows
                    baseline_rows.extend(dict(model=family, version=version, **row) for row in rows)
                    write_csv(output / "baseline_surfaces.csv", baseline_rows)
                    if fitted_with_mc:
                        mc_target[family, scenario] = BASIS_POINTS * payoffs[:, -1]
                elif fitted_with_mc:
                    payoffs = mc_payoffs(model, (target,), draws, config)
                    mc_target[family, scenario] = BASIS_POINTS * payoffs[:, 0]

                if fitted_with_mc:
                    price = float(mc_target[family, scenario].mean())
                else:
                    price = black_premium_bp(family, version, model, target)
                prices[family, version, scenario] = price
                fit_table.append(dict(**fit_row, validation_rmse_bp=validation_rmse,
                                      validation_max_abs_error_bp=validation_max))
                price_rows.append(dict(model=family, version=version, scenario=scenario, market_bump_bp=bump,
                                       pricing=fit_row["pricing"], premium_bp=price))
                write_csv(output / "calibration_summary.csv", fit_table)
                write_csv(output / "scenario_prices.csv", price_rows)
                print(f"  {name} {scenario} | fit RMSE {rmse:.3f} bp | premium {price:.4f} bp | "
                      f"{elapsed:.1f}s calibration | {fit.message}", flush=True)

            if scenario == "S0":
                plot_surfaces(market, surface_tables[version], output / f"{version.lower()}_calibration_surfaces.png",
                              calibration=True)
                plot_surfaces(market, surface_tables[version], output / f"{version.lower()}_mc_validation_surfaces.png")

    comparison = []
    for version in VERSIONS:
        for family in FAMILIES:
            base, up, down = (prices[family, version, scenario] for scenario, _ in SCENARIOS)
            vega = (up - down) / (2 * BUMP_BP)
            se = None
            if version == "V3":
                per_pair_vega = (mc_target[family, "S+1"] - mc_target[family, "S-1"]) / (2 * BUMP_BP)
                se = float(per_pair_vega.std(ddof=1) / np.sqrt(len(draws)))
            comparison.append(dict(model=family, version=version, pricing="MC" if version == "V3" else "Black",
                                   strike_pct=100 * target.strike, base_premium_bp=base, up_premium_bp=up,
                                   down_premium_bp=down, vega_bp_per_vol_bp=vega, vega_mc_se=se))
    write_csv(output / "swaption_comparison.csv", comparison)
    print(f"Saved fit and pricing tables to {output} and parameters to {cache}. "
          f"Validation/pricing pair IDs {pair_ids[first]}–{pair_ids[first + len(draws) - 1]}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=25_000, help="Antithetic pairs per disjoint MC sample.")
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--max-mc-evaluations", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "rates_model_comparisons")
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs" / "rates_model_caches")
    args = parser.parse_args()
    config = replace(Config(), calibration_pairs=args.pairs, validation_pairs=args.pairs, workers=args.workers)
    if not 2 <= args.pairs <= config.shock_pairs // 2:
        parser.error(f"--pairs must be between 2 and {config.shock_pairs // 2}")
    if min(args.workers, args.max_mc_evaluations) < 1:
        parser.error("--workers and --max-mc-evaluations must be positive")
    run_experiment(config, args.output, args.cache, max_mc_evaluations=args.max_mc_evaluations)


if __name__ == "__main__":
    main()
