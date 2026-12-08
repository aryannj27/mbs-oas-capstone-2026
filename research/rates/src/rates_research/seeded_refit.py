"""Restart the full Monte Carlo SMM calibration at the saved hybrid fit."""

import argparse
import csv
from dataclasses import replace
from datetime import date
import json
from pathlib import Path

import numpy as np

from experiments.dense_surface_calibration import load_dense_quotes
from experiments.dense_v3_parallel_calibration import SURFACE_FILE
from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, write_csv
from rates_engine._calibration import FrozenPricer
from rates_engine.config import Config, STEPS_PER_YEAR
from rates_engine.curve import AnnualCurve
from rates_engine.smm.calibrate import calibrate as calibrate_smm, frozen_weights

from .frozen_weight_accuracy import maturity_label
from .monte_carlo_calibration import EARLY_STOP_OUTPUT, PATHS, calibrate, normal_vols, sobol_draws


def hybrid_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if (row["model"], row["method"]) == ("SMM", "hybrid")]


def run_experiment(source, output):
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    if (settings["calibration_paths"], settings["validation_paths"], settings["steps_per_year"]) != (
        PATHS, PATHS, STEPS_PER_YEAR
    ):
        raise ValueError("Saved path counts or time grid differ from the simulation settings")
    config = replace(Config(), workers=settings["workers"], shock_seed=settings["seed"],
                     valuation_date=date.fromisoformat(settings["valuation_date"]))
    training, holdouts = load_dense_quotes(SURFACE_FILE)
    quotes = tuple(sorted((*training, *holdouts), key=lambda quote: (quote.expiry, quote.tenor)))
    steps = round(max(quote.expiry for quote in quotes) * STEPS_PER_YEAR)
    calibration_stream = np.random.SeedSequence(config.shock_seed, spawn_key=tuple(settings["calibration_spawn_key"]))
    validation_stream = np.random.SeedSequence(config.shock_seed, spawn_key=tuple(settings["validation_spawn_key"]))
    draws = sobol_draws(steps, calibration_stream)
    validation_draws = sobol_draws(steps, validation_stream)
    if np.array_equal(draws, validation_draws):
        raise ValueError("Expected distinct calibration and validation scrambles")

    (saved_parameters,) = hybrid_rows(source / "parameters.csv")
    hybrid_parameters = np.array([float(saved_parameters[name]) for name in PARAMETERS])
    template = calibrate_smm(config, quotes=quotes, weight_method="two_rate", frozen_only=True)
    instruments = template.fit.instruments
    if tuple(option.quote for option in instruments) != quotes:
        raise ValueError("SMM pricing instruments differ from the saved calibration surface")
    annual = AnnualCurve(template.curve, template.maturity_grid[:-1])
    weights = frozen_weights(instruments, annual, weight_method="two_rate")
    pricer = FrozenPricer(instruments, template.maturity_grid[:-1], template.historical_loadings, weights)
    hybrid = replace(template, parameters=hybrid_parameters)

    hybrid_calibration = normal_vols(hybrid, draws, config, hybrid_parameters)
    hybrid_validation = normal_vols(hybrid, validation_draws, config, hybrid_parameters)
    saved_quotes = hybrid_rows(source / "relative_errors.csv")
    if [row["quote"] for row in saved_quotes] != [quote.label for quote in quotes]:
        raise ValueError("Saved quote order differs from the current surface")
    for field, regenerated in (("calibration_normal_vol_bp", hybrid_calibration),
                               ("validation_normal_vol_bp", hybrid_validation)):
        np.testing.assert_allclose(regenerated, [float(row[field]) for row in saved_quotes], rtol=0, atol=1e-8)
    print("Reproduced the saved hybrid calibration and validation volatilities.", flush=True)

    refit, timing = calibrate(hybrid, pricer, config, draws, name="SMM", method="seeded_full_mc",
                              max_evaluations=settings["max_evaluations"], trial=1,
                              prediction_stop=True, use_mc_stopping_jacobian=True)
    refit_calibration = BASIS_POINTS * refit.fit.normal_volatilities
    refit_validation = normal_vols(refit, validation_draws, config, refit.parameters)
    market = np.array([quote.normal_vol for quote in quotes]) * BASIS_POINTS
    summary, parameters = [], []
    for method, fitted, validated, values in (
        ("hybrid", hybrid_calibration, hybrid_validation, hybrid_parameters),
        ("seeded_full_mc", refit_calibration, refit_validation, refit.parameters),
    ):
        calibration_errors = fitted - market
        validation_errors = validated - market
        relative = 100 * validation_errors / market
        peak = int(np.argmax(np.abs(relative)))
        residuals = calibration_errors / np.linalg.norm(market)
        summary.append(dict(
            model="SMM", method=method, calibration_rmse_bp=np.sqrt(np.mean(calibration_errors**2)),
            calibration_objective=0.5 * (residuals @ residuals),
            validation_rmse_bp=np.sqrt(np.mean(validation_errors**2)),
            validation_max_abs_relative_error_pct=abs(relative[peak]),
            max_error_expiry=maturity_label(quotes[peak].expiry), max_error_tenor=maturity_label(quotes[peak].tenor),
        ))
        parameters.append(dict(model="SMM", method=method, **dict(zip(PARAMETERS, values, strict=True))))

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "parameters.csv", parameters)
    write_csv(output / "timing.csv", [timing])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=EARLY_STOP_OUTPUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.source / "seeded_refit_mc_jacobian"
    if args.source.resolve() == output.resolve():
        parser.error("Use a separate output directory to preserve the source calibration")
    run_experiment(args.source, output)


if __name__ == "__main__":
    main()
