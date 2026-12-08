"""Compare hybrid SMM and LMM fits with fixed and deformed historical correlations."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize._numdiff import approx_derivative

from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, write_csv
from rates_engine._calibration import FrozenPricer, LOWER, UPPER, empty_fit, market_inputs, seed_fit
from rates_engine._mc_calibration import fit_mc
from rates_engine.config import ROOT
from rates_engine.curve import AnnualCurve, forwards
from rates_engine.lmm.calibrate import frozen_weights as lmm_weights
from rates_engine.model import LMM, LMM_GRID, SMM, SMM_GRID
from rates_engine.smm.calibrate import _co_terminal, frozen_weights as smm_weights

from .calibration_robustness import calibration_inputs
from .monte_carlo_calibration import OUTPUT as CALIBRATION, normal_vols, sobol_draws

OUTPUT = ROOT / "outputs" / "rates_research" / "historical_correlation_calibration"
TIMING_RUNS = 3


def model_inputs(config, quotes, family, *, curve_samples=None):
    smm = family == "SMM"
    grid = SMM_GRID if smm else LMM_GRID
    curve, instruments, excluded, historical = market_inputs(config, quotes, grid, smm=smm, curve_samples=curve_samples)
    if tuple(option.quote for option in instruments) != quotes:
        raise ValueError("Expected the full calibration surface")
    if smm:
        annual = AnnualCurve(curve, grid[:-1])
        if sum(_co_terminal(option, annual) for option in instruments) >= 10:
            raise ValueError("The saved benchmark assumes a joint SMM frozen seed on this surface")
        initial, weights = annual.initial_rates, smm_weights(instruments, annual, weight_method="two_rate")
    else:
        initial, weights = forwards(curve, grid), lmm_weights(instruments, curve, grid, weight_method="rebonato")
    model_cls = SMM if smm else LMM
    model = model_cls(grid, curve, initial, historical, np.zeros(len(PARAMETERS)), empty_fit(instruments, excluded))
    return model, FrozenPricer(instruments, grid[:-1], historical, weights)


def mc_jacobian(model, active, config, draws):
    def reprice(values):
        params = model.parameters.copy()
        params[active] = values
        return normal_vols(model, draws, config, params)

    x = model.parameters[active]
    return approx_derivative(reprice, x, method="2-point",
                             f0=BASIS_POINTS * model.fit.normal_volatilities,
                             abs_step=1e-5 * np.maximum(np.abs(x), 1),
                             bounds=(LOWER[active], UPPER[active]))


def plot_spectra(spectra, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, method in zip(axes, ("fixed", "deformed"), strict=True):
        ranks = np.arange(1, len(spectra["LMM", method]) + 1)
        ax.bar(ranks - 0.19, spectra["LMM", method], 0.38, color="#285c83", label="LMM")
        ax.bar(ranks + 0.19, spectra["SMM", method], 0.38, color="#c86735", label="SMM")
        ax.set(xticks=ranks, xlabel="Rank", yscale="log",
               title="Historical correlation" if method == "fixed" else "Deformed correlation")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("MC singular value (normal-vol bp per parameter unit)")
    axes[0].legend(frameon=False)
    fig.savefig(output / "jacobian_spectra.png", dpi=180)
    plt.close(fig)


def run_experiment(source, output):
    config, quotes, draws, saved, max_evaluations = calibration_inputs(source)
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    validation_stream = np.random.SeedSequence(settings["seed"], spawn_key=tuple(settings["validation_spawn_key"]))
    validation_draws = sobol_draws(draws.shape[1], validation_stream)
    inputs = {name: model_inputs(config, quotes, name) for name in ("LMM", "SMM")}
    timings, fitted, results, parameters, errors = [], {}, [], [], []
    for trial in range(TIMING_RUNS):
        for model, pricer in inputs.values():
            name = type(model).__name__
            methods = ("deformed", "fixed") if trial % 2 == 0 else ("fixed", "deformed")
            for method in methods:
                active = slice(0, 10) if method == "fixed" else slice(None)
                start = perf_counter()
                initial, seed_result = seed_fit(pricer, 600, active=active)
                seeded = perf_counter()
                result = fit_mc(replace(model, parameters=initial), pricer, config,
                                max_mc_evaluations=max_evaluations, early_stop=False,
                                exhaustion_only=True, active=active, calibration_normals=draws,
                                calibration_antithetic=False, use_frozen_jacobian=True)
                end = perf_counter()
                key = name, method
                if method == "fixed":
                    np.testing.assert_array_equal(result.parameters[10:], np.zeros(4))
                if key in fitted:
                    np.testing.assert_allclose(result.parameters, fitted[key][0].parameters, rtol=1e-9, atol=1e-10)
                else:
                    fitted[key] = result, active
                    if method == "deformed":
                        np.testing.assert_allclose(result.parameters, saved[name, "hybrid"], rtol=1e-8, atol=1e-10)
                timings.append(dict(model=name, method=method, trial=trial + 1, seed_seconds=seeded - start,
                                    refinement_seconds=end - seeded, total_seconds=end - start,
                                    residual_evaluations=result.fit.evaluations, seed_success=seed_result.success,
                                    success=result.fit.success, plateau=result.fit.early_stopped,
                                    termination=result.fit.message))
                print(f"{name} {method} | trial {trial + 1} | {end-start:.2f}s | {result.fit.message}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    spectra = {}
    market = BASIS_POINTS * np.array([quote.normal_vol for quote in quotes])
    for (name, method), (model, active) in fitted.items():
        calibration = BASIS_POINTS * model.fit.normal_volatilities
        validation = normal_vols(model, validation_draws, config, model.parameters)
        calibration_rmse, calibration_max = error_metrics(calibration - market)
        validation_rmse, validation_max = error_metrics(validation - market)
        jacobian = mc_jacobian(model, active, config, draws)
        names = PARAMETERS[active]
        spectrum = np.linalg.svd(jacobian, compute_uv=False)
        spectra[name, method] = spectrum
        write_csv(output / f"{name.lower()}_{method}_mc_jacobian.csv", [
            dict(quote=quote.label, **dict(zip(names, row, strict=True)))
            for quote, row in zip(quotes, jacobian, strict=True)
        ])
        runs = [r for r in timings if (r["model"], r["method"]) == (name, method)]
        results.append(dict(model=name, method=method, parameters=len(names), calibration_rmse_bp=calibration_rmse,
                            calibration_max_error_bp=calibration_max, validation_rmse_bp=validation_rmse,
                            validation_max_error_bp=validation_max, residual_evaluations=model.fit.evaluations,
                            median_seed_seconds=np.median([r["seed_seconds"] for r in runs]),
                            median_refinement_seconds=np.median([r["refinement_seconds"] for r in runs]),
                            median_total_seconds=np.median([r["total_seconds"] for r in runs]),
                            singular_value_max=spectrum[0], singular_value_min=spectrum[-1],
                            condition_number=spectrum[0] / spectrum[-1], termination=model.fit.message))
        parameters.append(dict(model=name, method=method, **dict(zip(PARAMETERS, model.parameters, strict=True))))
        errors.extend(dict(model=name, method=method, quote=q.label, market_bp=m, calibration_bp=c, validation_bp=v)
                      for q, m, c, v in zip(quotes, market, calibration, validation, strict=True))
    write_csv(output / "summary.csv", results)
    write_csv(output / "timing.csv", timings)
    write_csv(output / "parameters.csv", parameters)
    write_csv(output / "quote_fits.csv", errors)
    write_csv(output / "singular_values.csv", [
        dict(model=name, method=method, rank=i, singular_value=value)
        for (name, method), spectrum in spectra.items() for i, value in enumerate(spectrum, 1)
    ])
    plot_spectra(spectra, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CALIBRATION)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run_experiment(args.source, args.output)


if __name__ == "__main__":
    main()
