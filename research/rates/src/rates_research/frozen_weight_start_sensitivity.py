"""Measure sensitivity of frozen-weight calibration to matched envelope starts."""

import json
from time import perf_counter

import numpy as np
from scipy.stats.qmc import LatinHypercube

from experiments.dense_surface_calibration import load_dense_quotes
from experiments.dense_v3_parallel_calibration import SURFACE_FILE
from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, write_csv
from rates_engine._calibration import STARTS, seed_fit
from rates_engine.config import Config, ROOT
from rates_engine.initialize import curve_history

from .historical_correlation_calibration import model_inputs

OUTPUT = ROOT / "outputs" / "rates_research" / "frozen_weight_start_sensitivity"
TRIALS = 100
SEED = 20261203
MAX_EVALUATIONS = 600


def run(*, output=OUTPUT):
    config = Config()
    training, holdout = load_dense_quotes(SURFACE_FILE)
    quotes = tuple(sorted((*training, *holdout), key=lambda quote: (quote.expiry, quote.tenor)))
    curves = curve_history(config)
    families = ("LMM", "SMM")
    pricers = {name: model_inputs(config, quotes, name, curve_samples=curves)[1] for name in families}
    lower, upper = np.min(STARTS, axis=0), np.max(STARTS, axis=0)
    sample = LatinHypercube(d=len(lower), rng=np.random.default_rng(SEED)).random(TRIALS)
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(trials=TRIALS, seed=SEED, design="scrambled Latin hypercube", quotes=len(quotes),
                    valuation_date=config.valuation_date.isoformat(), max_evaluations=MAX_EVALUATIONS,
                    envelope_bounds=dict(zip(PARAMETERS[:4], zip(lower.tolist(), upper.tolist()), strict=True)),
                    initial_spline_and_correlation_parameters=0)
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    rows = []
    for trial, envelope in enumerate(lower + sample * (upper - lower), start=1):
        start = np.r_[envelope, np.zeros(len(PARAMETERS) - len(envelope))]
        for name in (families if trial % 2 else families[::-1]):
            pricer = pricers[name]
            started = perf_counter()
            fitted, result = seed_fit(pricer, MAX_EVALUATIONS, start=start)
            seconds = perf_counter() - started
            rmse, maximum = error_metrics(BASIS_POINTS * (pricer.normal(fitted) - pricer.normal_quotes))
            rows.append(dict(trial=trial, model=name, rmse_bp=rmse, max_error_bp=maximum,
                             seconds=seconds, evaluations=result.nfev, converged=result.success,
                             termination=result.message,
                             **{f"start_{key}": value for key, value in zip(PARAMETERS[:4], envelope, strict=True)},
                             **dict(zip(PARAMETERS, fitted, strict=True))))
        if trial == 1 or trial % 10 == 0:
            write_csv(output / "trials.csv", rows)
            print(f"Completed {trial}/{TRIALS} matched starting guesses", flush=True)

    summary = []
    for name in families:
        fits = [row for row in rows if row["model"] == name]
        rmse = np.array([row["rmse_bp"] for row in fits])
        seconds = np.array([row["seconds"] for row in fits])
        summary.append(dict(model=name, trials=len(fits), converged=sum(row["converged"] for row in fits),
                            mean_rmse_bp=rmse.mean(), std_rmse_bp=rmse.std(ddof=1),
                            mean_seconds=seconds.mean(), std_seconds=seconds.std(ddof=1),
                            min_rmse_bp=rmse.min(), max_rmse_bp=rmse.max()))
    write_csv(output / "summary.csv", summary)


if __name__ == "__main__":
    run()
