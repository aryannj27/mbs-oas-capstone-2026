"""Compare LMM and SMM V1–V3 on a common dense ATM normal-vol surface."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from rates_engine.config import Config, ROOT, TERMINAL
from rates_engine.initialize import shock_cache
from rates_engine.quotes import Quote, instruments

if __package__:
    from .model_comparison import FAMILIES, VERSIONS, fit_model, mc_payoffs
    from .rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, quote_conversion, write_csv
else:
    from model_comparison import FAMILIES, VERSIONS, fit_model, mc_payoffs
    from rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, quote_conversion, write_csv

HOLDOUT_LABELS = (
    "6m5y", "1y2y", "2y10y", "3y7y", "5y5y",
    "7y15y", "10y20y", "15y3y", "20y15y", "30y10y",
)


def load_dense_quotes(path, *, allow_missing=False):
    """Select the shared 6M and whole-year expiries and split fixed holdouts."""
    quotes = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        header, *rows = csv.reader(handle)
    if header[0].strip().lower() != "expiry":
        raise ValueError("Expected the first CSV column to be Expiry")
    tenors = [label.strip().lower() for label in header[1:]]
    if any(not label.endswith("y") or not label[:-1].isdigit() for label in tenors):
        raise ValueError("Expected positive whole-year swap tenor columns")
    for raw_expiry, *values in rows:
        label = raw_expiry.strip().lower()
        if label != "6m" and not (label.endswith("y") and label[:-1].isdigit()):
            continue
        expiry = 0.5 if label == "6m" else float(label[:-1])
        for tenor_label, value in zip(tenors, values, strict=True):
            tenor = float(tenor_label[:-1])
            if expiry + tenor > TERMINAL or (allow_missing and not value.strip()):
                continue
            key = label + tenor_label
            normal = float(value) / BASIS_POINTS
            if key in quotes or not np.isfinite(normal) or min(expiry, tenor, normal) <= 0:
                raise ValueError(f"Duplicate or invalid quote {key}")
            quotes[key] = Quote(key, expiry, tenor, normal)
    if (missing := set(HOLDOUT_LABELS) - quotes.keys()) and not allow_missing:
        raise ValueError(f"Missing holdout quotes: {sorted(missing)}")
    training = tuple(quote for label, quote in quotes.items() if label not in HOLDOUT_LABELS)
    holdout = tuple(quotes[label] for label in HOLDOUT_LABELS)
    if not allow_missing and len(training) != 197:
        raise ValueError(f"Expected 197 training quotes on the August 31 dense grid, got {len(training)}")
    return training, holdout


def run_experiment(config, surface, output, cache, *, max_mc_evaluations,
                   families=FAMILIES, versions=VERSIONS, fit_variant=fit_model, export_parameters=None):
    training, holdout = load_dense_quotes(surface)
    first = config.calibration_pairs
    last = first + config.validation_pairs
    normals, pair_ids = shock_cache(config)
    draws = normals[first:last]
    print(f"Loaded {len(training)} training and {len(holdout)} holdout quotes | "
          f"{len(draws):,} independent MC validation pairs", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    summary, quote_rows = [], []
    models = {}
    training_labels = tuple(q.label for q in training)
    for version in versions:
        for family in families:
            name = f"{family} {version}"
            print(f"{name} | fitting the dense surface", flush=True)

            def progress(evaluation, errors):
                metric = "invalid trial" if errors is None else f"RMSE {error_metrics(errors * BASIS_POINTS)[0]:.4f} bp"
                print(f"  {name} | MC evaluation {evaluation} | {metric}", flush=True)

            started = perf_counter()
            model = fit_variant(family, version, config, training, max_mc_evaluations=max_mc_evaluations, progress=progress)
            elapsed = perf_counter() - started
            fit = model.fit
            if tuple(item.quote.label for item in fit.instruments) != training_labels:
                raise ValueError(f"{name} dropped or reordered shared training quotes")
            test, excluded = instruments(holdout, model.curve, model.maturity_grid)
            if excluded:
                raise ValueError(f"{name} cannot reprice holdouts: {excluded}")
            contracts = fit.instruments + test
            market_bp = BASIS_POINTS * np.array([item.quote.normal_vol for item in contracts])
            cutoff = len(training)
            fitted_bp = BASIS_POINTS * fit.normal_volatilities
            fit_rmse, fit_max = error_metrics(fitted_bp - market_bp[:cutoff])
            print(f"  {name} | repricing both sets on independent MC paths", flush=True)
            started = perf_counter()
            payoffs = mc_payoffs(model, contracts, draws, config)
            validation_seconds = perf_counter() - started
            conversion = BASIS_POINTS * quote_conversion(contracts)
            mc_bp = payoffs.mean(axis=0) * conversion
            mc_se_bp = payoffs.std(axis=0, ddof=1) * conversion / np.sqrt(len(draws))
            mc_errors = mc_bp - market_bp
            train_rmse, train_max = error_metrics(mc_errors[:cutoff])
            test_rmse, test_max = error_metrics(mc_errors[cutoff:])
            row = dict(model=family, version=version, valuation_date=config.valuation_date.isoformat(),
                       training_quotes=cutoff, holdout_quotes=len(test),
                       fit_rmse_bp=fit_rmse, fit_max_abs_error_bp=fit_max,
                       mc_training_rmse_bp=train_rmse, mc_training_max_abs_error_bp=train_max,
                       mc_holdout_rmse_bp=test_rmse, mc_holdout_max_abs_error_bp=test_max,
                       calibration_seconds=elapsed, validation_seconds=validation_seconds,
                       evaluations=fit.evaluations, jacobian_mc_evaluations=fit.jacobian_mc_evaluations,
                       converged=fit.success, early_stopped=fit.early_stopped,
                       termination=fit.message, calibration_pairs=fit.calibration_pairs,
                       calibration_paths=fit.calibration_paths,
                       validation_pairs=len(draws), first_validation_pair=int(pair_ids[first]),
                       last_validation_pair=int(pair_ids[last - 1]))
            summary.append(row)
            for i, item in enumerate(contracts):
                quote_rows.append(dict(model=family, version=version, sample="training" if i < cutoff else "holdout",
                                       quote=item.quote.label, expiry_years=item.expiry, tenor_years=item.quote.tenor,
                                       market_normal_vol_bp=market_bp[i], fit_normal_vol_bp=fitted_bp[i] if i < cutoff else None,
                                       fit_error_bp=fitted_bp[i] - market_bp[i] if i < cutoff else None,
                                       mc_normal_vol_bp=mc_bp[i], mc_error_bp=mc_errors[i], mc_se_bp=mc_se_bp[i]))
            entry = dict(**row, history_start=config.history_start.isoformat(), market_surface=surface.name,
                         scenario="S0", market_bump_bp=0.0, pricing="MC" if fit.calibration_paths else "Black",
                         calibration_seed=fit.calibration_seed, quotes=training_labels, holdouts=HOLDOUT_LABELS)
            if export_parameters is None:
                entry["parameters"] = dict(zip(PARAMETERS, model.parameters.tolist(), strict=True))
            else:
                entry.update(export_parameters(model.parameters))
            cache_path = cache / f"{family.lower()}_{version.lower()}_dense_S0.json"
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(cache_path)
            write_csv(output / "calibration_summary.csv", summary)
            write_csv(output / "quote_validation.csv", quote_rows)
            print(f"  {name} | fit {fit_rmse:.3f} bp | MC train {train_rmse:.3f} bp | "
                  f"MC holdout {test_rmse:.3f} bp | {fit.message}", flush=True)
            models[family, version] = model
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, default=ROOT / "data" / "USD_SOFR_ATM_Normal_Vol_2026-08-31.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "dense_surface_calibration")
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs" / "rates_model_caches")
    parser.add_argument("--pairs", type=int, default=25_000, help="Antithetic pairs per MC sample.")
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--max-mc-evaluations", type=int, default=100)
    args = parser.parse_args()
    config = replace(Config(), calibration_pairs=args.pairs, validation_pairs=args.pairs, workers=args.workers)
    if not 2 <= args.pairs <= config.shock_pairs // 2 or min(args.workers, args.max_mc_evaluations) < 1:
        parser.error("Use 2 to 25,000 pairs and positive worker and MC evaluation counts")
    run_experiment(config, args.surface, args.output, args.cache, max_mc_evaluations=args.max_mc_evaluations)


if __name__ == "__main__":
    main()
