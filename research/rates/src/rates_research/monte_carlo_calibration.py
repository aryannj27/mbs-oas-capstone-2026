"""Calibrate the dense SMM and LMM with fixed scrambled Sobol paths."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.special import ndtri
from scipy.stats.qmc import Sobol

from experiments.dense_surface_calibration import load_dense_quotes
from experiments.dense_v3_parallel_calibration import SURFACE_FILE
from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, quote_conversion, write_csv
from experiments.smm_swaption_variance_reduction import bridge_increments, bridge_plan
from rates_engine._calibration import FrozenPricer, LOWER, UPPER, finite_jacobian
from rates_engine._mc_calibration import fit_mc
from rates_engine._simulation import PricingRun
from rates_engine.config import Config, FACTORS, ROOT, STEPS_PER_YEAR
from rates_engine.curve import AnnualCurve
from rates_engine.lmm.calibrate import _frozen_seed
from rates_engine.smm.calibrate import calibrate as calibrate_smm, frozen_weights

from .frozen_weight_accuracy import FIGURES, maturity_label, plot_relative_errors

PATHS = 4_096
SMM_TIMING_RUNS = 3
OUTPUT = ROOT / "outputs" / "rates_research" / "monte_carlo_calibration"
EARLY_STOP_OUTPUT = OUTPUT.with_name("monte_carlo_calibration_jacobian_stop")


def sobol_normals(steps, sequence, *, paths=PATHS):
    if paths < 2 or paths & (paths - 1):
        raise ValueError("Sobol path count must be a power of two")
    rng = np.random.default_rng(sequence)
    uniforms = Sobol(d=steps * FACTORS, scramble=True, rng=rng).random_base2(paths.bit_length() - 1)
    np.clip(uniforms, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0), out=uniforms)
    return ndtri(uniforms, out=uniforms)


def sobol_draws(steps, sequence, *, paths=PATHS, coordinate_order=None):
    normals = sobol_normals(steps, sequence, paths=paths)
    if coordinate_order is not None:
        order = np.asarray(coordinate_order)
        if not np.array_equal(np.sort(order), np.arange(steps * FACTORS)):
            raise ValueError("Expected a permutation of the bridge coordinates")
        normals = normals[:, np.argsort(order)]
    normals = normals.reshape(paths, steps, FACTORS)
    return np.ascontiguousarray(bridge_increments(normals, bridge_plan(steps)))


def calibrate(model, pricer, config, draws, *, name, method, max_evaluations, trial,
              prediction_stop=False, use_mc_stopping_jacobian=False):
    def progress(evaluation, errors):
        if evaluation == 1 or evaluation % 10 == 0:
            detail = "rejected simulation" if errors is None else f"RMSE {BASIS_POINTS * np.sqrt(np.mean(errors**2)):.3f} bp"
            print(f"{name} {method} run {trial} | residual evaluation {evaluation} | {detail}", flush=True)

    started = perf_counter()
    fitted = fit_mc(model, pricer, config, max_mc_evaluations=max_evaluations, early_stop=False,
                    exhaustion_only=not prediction_stop, calibration_normals=draws, calibration_antithetic=False,
                    use_frozen_jacobian=method == "hybrid", progress=progress, prediction_stop=prediction_stop,
                    use_mc_stopping_jacobian=use_mc_stopping_jacobian)
    seconds = perf_counter() - started
    fit = fitted.fit
    print(f"{name} {method} run {trial} | {seconds:.2f}s | {fit.evaluations} residual and "
          f"{fit.jacobian_mc_evaluations} Jacobian MC repricings | {fit.message}", flush=True)
    return fitted, dict(model=name, method=method, run=trial, seconds=seconds, residual_mc_calls=fit.evaluations,
                        jacobian_mc_calls=fit.jacobian_mc_evaluations, converged=fit.success,
                        early_stopped=fit.early_stopped, termination=fit.message)


def normal_vols(model, draws, config, parameters):
    run = PricingRun(model, STEPS_PER_YEAR)
    payoffs, _ = run.run(parameters, draws, config, antithetic=False)
    return payoffs.mean(axis=0) * quote_conversion(run.instruments) * BASIS_POINTS


def compare_jacobians(hybrid, full, pricer, config, draws, output):
    scale = BASIS_POINTS * np.linalg.norm(pricer.normal_quotes)
    frozen_at_hybrid = hybrid.fit.jacobian * scale
    mc_at_full = full.fit.jacobian * scale
    mc_at_hybrid = approx_derivative(
        lambda p: normal_vols(hybrid, draws, config, p), hybrid.parameters, method="2-point",
        f0=hybrid.fit.normal_volatilities * BASIS_POINTS,
        abs_step=1e-5 * np.maximum(np.abs(hybrid.parameters), 1), bounds=(LOWER, UPPER),
    )
    frozen_at_full = finite_jacobian(lambda p: BASIS_POINTS * pricer.normal(p), full.parameters)
    matrices = dict(frozen_at_hybrid=frozen_at_hybrid, mc_at_full=mc_at_full, mc_at_hybrid=mc_at_hybrid,
                    frozen_at_full=frozen_at_full)
    for name, matrix in matrices.items():
        write_csv(output / f"jacobian_{name}.csv", [
            dict(quote=option.quote.label, **dict(zip(PARAMETERS, row, strict=True)))
            for option, row in zip(hybrid.fit.instruments, matrix, strict=True)
        ])
    comparisons = (
        ("at_own_final_fits", frozen_at_hybrid, mc_at_full),
        ("at_hybrid_final_fit", frozen_at_hybrid, mc_at_hybrid),
        ("at_full_mc_final_fit", frozen_at_full, mc_at_full),
    )
    write_csv(output / "jacobian_disagreement.csv", [
        dict(comparison=name, frobenius_distance=np.linalg.norm(frozen - mc, ord="fro"),
             mc_frobenius_norm=np.linalg.norm(mc, ord="fro"),
             relative_distance_pct=100 * np.linalg.norm(frozen - mc, ord="fro") / np.linalg.norm(mc, ord="fro"))
        for name, frozen, mc in comparisons
    ])


def run_experiment(output, figures, *, seed, workers, max_evaluations):
    config = replace(Config(), workers=workers, shock_seed=seed)
    training, holdouts = load_dense_quotes(SURFACE_FILE)
    quotes = tuple(sorted((*training, *holdouts), key=lambda quote: (quote.expiry, quote.tenor)))
    steps = round(max(quote.expiry for quote in quotes) * STEPS_PER_YEAR)
    fit_stream, validation_stream = np.random.SeedSequence(seed).spawn(2)
    draws = sobol_draws(steps, fit_stream)
    validation_draws = sobol_draws(steps, validation_stream)
    if np.array_equal(draws, validation_draws):
        raise ValueError("Expected distinct calibration and validation scrambles")

    lmm_seed, lmm_pricer = _frozen_seed(config, quotes, 600, weight_method="rebonato")
    smm_seed = calibrate_smm(config, quotes=quotes, weight_method="two_rate", frozen_only=True)
    annual = AnnualCurve(smm_seed.curve, smm_seed.maturity_grid[:-1])
    weights = frozen_weights(smm_seed.fit.instruments, annual, weight_method="two_rate")
    smm_pricer = FrozenPricer(smm_seed.fit.instruments, smm_seed.maturity_grid[:-1],
                              smm_seed.historical_loadings, weights)
    for model in (lmm_seed, smm_seed):
        if not model.fit.success or [option.quote for option in model.fit.instruments] != list(quotes):
            raise ValueError("Expected converged frozen seeds on the full surface")

    options = dict(max_evaluations=max_evaluations, prediction_stop=True)
    lmm, lmm_timing = calibrate(lmm_seed, lmm_pricer, config, draws, name="LMM", method="hybrid", trial=1, **options)
    fitted = {("LMM", "hybrid"): lmm}
    timings = [lmm_timing]
    for trial in range(1, SMM_TIMING_RUNS + 1):
        methods = ("hybrid", "full_mc") if trial % 2 else ("full_mc", "hybrid")
        for method in methods:
            result, timing = calibrate(smm_seed, smm_pricer, config, draws, name="SMM", method=method, trial=trial,
                                       **options)
            key = "SMM", method
            if key in fitted:
                np.testing.assert_allclose(result.parameters, fitted[key].parameters, rtol=1e-10, atol=1e-12)
            else:
                fitted[key] = result
            timings.append(timing)

    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(output / "timing.csv", timings)
    smm_medians = {method: np.median([t["seconds"] for t in timings if t["model"] == "SMM" and t["method"] == method])
                   for method in ("full_mc", "hybrid")}
    write_csv(output / "speedup.csv", [dict(workers=workers, runs_per_method=SMM_TIMING_RUNS,
                                          full_mc_median_seconds=smm_medians["full_mc"],
                                          hybrid_median_seconds=smm_medians["hybrid"],
                                          speedup=smm_medians["full_mc"] / smm_medians["hybrid"])])
    market = BASIS_POINTS * np.array([quote.normal_vol for quote in quotes])
    records, summary, parameters = [], [], []
    for (name, method), model in fitted.items():
        fit = model.fit
        fitted_vol = BASIS_POINTS * fit.normal_volatilities
        validated_vol = normal_vols(model, validation_draws, config, model.parameters)
        calibration_error = fitted_vol - market
        validation_error = validated_vol - market
        relative = 100 * validation_error / market
        peak = int(np.argmax(np.abs(relative)))
        summary.append(dict(
            model=name, method=method, calibration_rmse_bp=np.sqrt(np.mean(calibration_error**2)),
            calibration_max_abs_error_bp=np.max(np.abs(calibration_error)),
            validation_rmse_bp=np.sqrt(np.mean(validation_error**2)),
            validation_max_abs_relative_error_pct=abs(relative[peak]),
            max_error_expiry=maturity_label(quotes[peak].expiry), max_error_tenor=maturity_label(quotes[peak].tenor),
            residual_mc_calls=fit.evaluations, jacobian_mc_calls=fit.jacobian_mc_evaluations,
            converged=fit.success, early_stopped=fit.early_stopped, termination=fit.message,
        ))
        parameters.append(dict(model=name, method=method, **dict(zip(PARAMETERS, model.parameters, strict=True))))
        records.extend(dict(model=name, method=method, quote=quote.label, expiry_years=quote.expiry,
                            tenor_years=quote.tenor, market_normal_vol_bp=market[i],
                            calibration_normal_vol_bp=fitted_vol[i], validation_normal_vol_bp=validated_vol[i],
                            calibration_relative_error_pct=100 * calibration_error[i] / market[i],
                            validation_relative_error_pct=relative[i])
                       for i, quote in enumerate(quotes))
    write_csv(output / "summary.csv", summary)
    write_csv(output / "parameters.csv", parameters)
    write_csv(output / "relative_errors.csv", records)
    (output / "settings.json").write_text(json.dumps(dict(
        calibration_paths=PATHS, validation_paths=PATHS, seed=seed, workers=workers,
        steps_per_year=STEPS_PER_YEAR, valuation_date=config.valuation_date.isoformat(),
        calibration_spawn_key=fit_stream.spawn_key, validation_spawn_key=validation_stream.spawn_key,
        max_evaluations=max_evaluations, stopping_rule="jacobian",
    ), indent=2) + "\n", encoding="utf-8")

    compare_jacobians(fitted["SMM", "hybrid"], fitted["SMM", "full_mc"], smm_pricer, config, draws, output)
    panels = {"calibration_relative_error_pct": "hybrid_mc_calibration_errors_jacobian_stop.pdf",
              "validation_relative_error_pct": "hybrid_mc_validation_errors_jacobian_stop.pdf"}
    plotted = [row for row in records if row["method"] == "hybrid"]
    maximum = max(abs(row[field]) for row in plotted for field in panels)
    for field, filename in panels.items():
        plot_relative_errors(plotted, field, maximum, figures / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--seed", type=int, default=Config.shock_seed)
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--max-evaluations", type=int, default=100)
    args = parser.parse_args()
    if args.seed < 0 or min(args.workers, args.max_evaluations) < 1:
        parser.error("Use a nonnegative seed and positive worker and evaluation counts")
    output = args.output or EARLY_STOP_OUTPUT
    run_experiment(output, args.figures, seed=args.seed, workers=args.workers,
                   max_evaluations=args.max_evaluations)


if __name__ == "__main__":
    main()
