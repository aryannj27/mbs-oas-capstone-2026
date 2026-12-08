"""Cache dense LMM V3 and SMM V3 fits for the baseline and parallel vol shocks."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from rates_engine.config import Config, ROOT

if __package__:
    from .dense_surface_calibration import HOLDOUT_LABELS, load_dense_quotes
    from .model_comparison import FAMILIES, SCENARIOS, fit_model
    from .rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics
else:
    from dense_surface_calibration import HOLDOUT_LABELS, load_dense_quotes
    from model_comparison import FAMILIES, SCENARIOS, fit_model
    from rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics

SURFACE_FILE = ROOT / "data" / "USD_SOFR_ATM_Normal_Vol_2026-08-31.csv"
CACHE_DIR = ROOT / "outputs" / "rates_model_caches" / "dense_v3_parallel"


def run_experiment(config, surface, cache, *, max_mc_evaluations):
    training, _ = load_dense_quotes(surface)
    labels = [quote.label for quote in training]
    source_digest = hashlib.sha256(surface.read_bytes()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)

    for family in FAMILIES:
        for scenario, bump_bp in SCENARIOS:
            name = f"{family} V3 {scenario}"
            quotes = tuple(replace(quote, normal_vol=quote.normal_vol + bump_bp / BASIS_POINTS) for quote in training)
            print(f"{name} | fitting {len(quotes)} quotes at {bump_bp:+g} normal-vol bp", flush=True)

            def progress(evaluation, errors):
                if evaluation == 1 or evaluation % 5 == 0:
                    detail = "invalid trial" if errors is None else f"RMSE {error_metrics(BASIS_POINTS * errors)[0]:.4f} bp"
                    print(f"  {name} | MC evaluation {evaluation} | {detail}", flush=True)

            started = perf_counter()
            model = fit_model(family, "V3", config, quotes, max_mc_evaluations=max_mc_evaluations, progress=progress)
            fit = model.fit
            elapsed = perf_counter() - started
            if [item.quote.label for item in fit.instruments] != labels:
                raise ValueError(f"{name} changed the ordered dense training quote set")
            if not fit.success:
                raise RuntimeError(f"{name} did not converge: {fit.message}")
            normal_vols = np.array([quote.normal_vol for quote in quotes])
            rmse, maximum = error_metrics(BASIS_POINTS * (fit.normal_volatilities - normal_vols))
            entry = dict(
                model=family, version="V3", scenario=scenario, market_bump_bp=bump_bp, pricing="MC",
                valuation_date=config.valuation_date.isoformat(), history_start=config.history_start.isoformat(),
                market_surface=surface.name, surface_sha256=source_digest, quotes=labels, holdouts=HOLDOUT_LABELS,
                training_quotes=len(labels), holdout_quotes=len(HOLDOUT_LABELS),
                fit_rmse_bp=rmse, fit_max_abs_error_bp=maximum, evaluation_limit=max_mc_evaluations,
                calibration_pairs=fit.calibration_pairs, calibration_seed=fit.calibration_seed,
                validation_pairs=config.validation_pairs, first_validation_pair=config.calibration_pairs + 1,
                last_validation_pair=config.calibration_pairs + config.validation_pairs,
                evaluations=fit.evaluations, calibration_seconds=elapsed, converged=fit.success,
                early_stopped=fit.early_stopped, termination=fit.message,
                parameters=dict(zip(PARAMETERS, model.parameters.tolist(), strict=True)),
            )
            path = cache / f"{family.lower()}_v3_dense_{scenario}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(path)
            print(f"  Saved {path.name} | fit RMSE {rmse:.3f} bp | max {maximum:.3f} bp | {elapsed:.1f}s",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, default=SURFACE_FILE)
    parser.add_argument("--cache", type=Path, default=CACHE_DIR)
    parser.add_argument("--pairs", type=int, default=25_000, help="Antithetic pairs in each reserved sample.")
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--max-mc-evaluations", type=int, default=100)
    args = parser.parse_args()
    config = replace(Config(), calibration_pairs=args.pairs, validation_pairs=args.pairs, workers=args.workers)
    if not 2 <= args.pairs <= config.shock_pairs // 2 or min(args.workers, args.max_mc_evaluations) < 1:
        parser.error("Use 2 to 25,000 pairs and positive worker and MC evaluation counts")
    run_experiment(config, args.surface, args.cache, max_mc_evaluations=args.max_mc_evaluations)


if __name__ == "__main__":
    main()
