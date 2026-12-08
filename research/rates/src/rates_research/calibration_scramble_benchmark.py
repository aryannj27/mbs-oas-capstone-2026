"""Benchmark SMM calibration across scrambles and calibration path counts."""

from dataclasses import replace
import json
from time import perf_counter

import numpy as np

from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, write_csv
from rates_engine._calibration import seed_fit
from rates_engine.config import ROOT

from .calibration_robustness import calibration_inputs
from .historical_correlation_calibration import model_inputs
from .monte_carlo_calibration import EARLY_STOP_OUTPUT, PATHS, calibrate, normal_vols, sobol_draws

OUTPUT = ROOT / "outputs" / "rates_research" / "calibration_scramble_benchmark"
PATH_COUNTS = (512, 1024, 2048, 4096, 8192)
VALIDATION_PATHS = 16_384


def run(*, source=EARLY_STOP_OUTPUT, output=OUTPUT):
    config, quotes, reference_draws, _, budget = calibration_inputs(source)
    settings = json.loads((source / "settings.json").read_text())
    fit_key = tuple(settings["calibration_spawn_key"])
    validation_key = tuple(settings["validation_spawn_key"])
    validation = sobol_draws(reference_draws.shape[1], np.random.SeedSequence(settings["seed"], spawn_key=validation_key),
                             paths=VALIDATION_PATHS)
    market = BASIS_POINTS * np.array([quote.normal_vol for quote in quotes])
    template, pricer = model_inputs(config, quotes, "SMM")
    start = perf_counter()
    parameters, frozen = seed_fit(pricer, 600)
    seed_seconds = perf_counter() - start
    if not frozen.success:
        raise RuntimeError(f"Frozen-weight seed failed: {frozen.message}")
    model = replace(template, parameters=parameters)
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(seed=settings["seed"], valuation_date=settings["valuation_date"], quotes=len(quotes),
                    workers=config.workers, stopping_rule="jacobian", max_evaluations=budget,
                    calibration_path_counts=PATH_COUNTS, validation_paths=VALIDATION_PATHS,
                    path_count_spawn_key=fit_key, validation_spawn_key=validation_key,
                    fresh_calibration_spawn_keys=[(i,) for i in range(2, 7)], seed_seconds=seed_seconds)
    (output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def fit(draws, method, trial, key):
        fitted, timing = calibrate(model, pricer, config, draws, name="SMM", method=method,
                                   max_evaluations=budget, trial=trial, prediction_stop=True)
        cal_rmse, cal_max = error_metrics(BASIS_POINTS * fitted.fit.normal_volatilities - market)
        val_rmse, _ = error_metrics(normal_vols(fitted, validation, config, fitted.parameters) - market)
        return dict(calibration_paths=len(draws), validation_paths=len(validation), spawn_key=str(key),
                    calibration_rmse_bp=cal_rmse, calibration_max_abs_error_bp=cal_max,
                    validation_rmse_bp=val_rmse, seed_plus_refinement_seconds=seed_seconds + timing["seconds"],
                    **timing, **dict(zip(PARAMETERS, fitted.parameters, strict=True)))

    nested = sobol_draws(reference_draws.shape[1], np.random.SeedSequence(settings["seed"], spawn_key=fit_key),
                         paths=max(PATH_COUNTS))
    np.testing.assert_array_equal(nested[:PATHS], reference_draws)
    path_rows = [fit(nested[:count], "hybrid", 1, fit_key) for count in PATH_COUNTS]
    write_csv(output / "path_counts.csv", path_rows)
    del nested, reference_draws

    rows = []
    for trial, key in enumerate(metadata["fresh_calibration_spawn_keys"], start=1):
        draws = sobol_draws(validation.shape[1], np.random.SeedSequence(settings["seed"], spawn_key=key))
        methods = ("hybrid", "full_mc") if trial % 2 else ("full_mc", "hybrid")
        pair = {method: fit(draws, method, trial, key) for method in methods}
        speedup = pair["full_mc"]["seconds"] / pair["hybrid"]["seconds"]
        rows.extend(dict(row, paired_speedup=speedup) for row in pair.values())
        write_csv(output / "scrambles.csv", rows)


if __name__ == "__main__":
    run()
