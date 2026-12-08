"""Compare Monte Carlo Jacobians and recalibrate to perturbed quote surfaces."""

import argparse
import csv
from dataclasses import replace
from datetime import date
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize._numdiff import approx_derivative

from experiments.dense_surface_calibration import load_dense_quotes
from experiments.dense_v3_parallel_calibration import SURFACE_FILE
from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, write_csv
from rates_engine._calibration import FrozenPricer, LOWER, UPPER
from rates_engine.config import Config, ROOT, STEPS_PER_YEAR
from rates_engine.curve import AnnualCurve
from rates_engine.initialize import curve_history
from rates_engine.lmm.calibrate import _frozen_seed
from rates_engine.model import LMM_GRID, SMM_GRID, historical_directions, state_volatility, unit_directions
from rates_engine.smm.calibrate import calibrate as calibrate_smm, frozen_weights

from .frozen_weight_accuracy import FIGURES
from .monte_carlo_calibration import OUTPUT as CALIBRATION_OUTPUT, PATHS, calibrate, normal_vols, sobol_draws

OUTPUT = ROOT / "outputs" / "rates_research" / "calibration_robustness"
JACOBIAN_BASELINES = {"LMM": "hybrid", "SMM": "full_mc"}
CORRELATION = [PARAMETERS.index(name) for name in ("alpha_2", "beta_2", "alpha_3", "beta_3")]
SHOCK_SIZES_BP = (0.25, 0.5, 1.0, 2.0)
TRIALS = 10
QUOTE_SHOCK_SEED = 20261126


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def calibration_inputs(source):
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    if (settings["calibration_paths"], settings["steps_per_year"]) != (PATHS, STEPS_PER_YEAR):
        raise ValueError("The saved calibration uses a different path count or time grid")
    parameters = {
        (row["model"], row["method"]): np.array([float(row[field]) for field in PARAMETERS])
        for row in read_csv(source / "parameters.csv")
    }
    training, holdout = load_dense_quotes(SURFACE_FILE)
    quotes = tuple(sorted((*training, *holdout), key=lambda quote: (quote.expiry, quote.tenor)))
    config = replace(Config(), workers=settings["workers"], shock_seed=settings["seed"],
                     valuation_date=date.fromisoformat(settings["valuation_date"]))
    steps = round(max(quote.expiry for quote in quotes) * STEPS_PER_YEAR)
    stream = np.random.SeedSequence(config.shock_seed, spawn_key=tuple(settings["calibration_spawn_key"]))
    draws = sobol_draws(steps, stream)
    return config, quotes, draws, parameters, settings["max_evaluations"]


def load_jacobians(source, config, quotes, draws, lmm_params):
    labels = [quote.label for quote in quotes]
    smm_rows = read_csv(source / "jacobian_mc_at_full.csv")
    lmm_rows = [row for row in read_csv(source / "relative_errors.csv")
                if (row["model"], row["method"]) == ("LMM", JACOBIAN_BASELINES["LMM"])]
    if any([row["quote"] for row in rows] != labels for rows in (smm_rows, lmm_rows)):
        raise ValueError("The Jacobian and calibration quote orders must match the market surface")
    smm = np.array([[float(row[field]) for field in PARAMETERS] for row in smm_rows])

    template, _ = _frozen_seed(config, quotes, 600, weight_method="rebonato")
    if tuple(option.quote for option in template.fit.instruments) != quotes:
        raise ValueError("Expected LMM simulation instruments on the full surface")
    lmm = replace(template, parameters=lmm_params)

    def price(candidate):
        return normal_vols(lmm, draws, config, candidate)

    baseline = price(lmm_params)
    np.testing.assert_allclose(baseline, [float(row["calibration_normal_vol_bp"]) for row in lmm_rows],
                               rtol=0, atol=1e-8)
    lmm_jacobian = approx_derivative(price, lmm_params, method="2-point", f0=baseline,
                                     abs_step=1e-5 * np.maximum(np.abs(lmm_params), 1), bounds=(LOWER, UPPER))
    return {"LMM": lmm_jacobian, "SMM": smm}


def plot_singular_values(spectra, path):
    ranks = np.arange(1, len(PARAMETERS) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(ranks - 0.19, spectra["LMM"], width=0.38, color="#285c83", label="LMM")
    ax.bar(ranks + 0.19, spectra["SMM"], width=0.38, color="#c86735", label="SMM")
    ax.set(yscale="log", xticks=ranks, xlabel="Singular-value rank",
           ylabel="Singular value (normal-vol bp per parameter unit)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_svd(labels, jacobians, output, figures, *, figure_name="calibration_jacobian_singular_values.pdf"):
    spectra, loadings, dominant = {}, [], []
    for name, jacobian in jacobians.items():
        write_csv(output / f"{name.lower()}_jacobian.csv", [
            dict(quote=label, **dict(zip(PARAMETERS, values, strict=True)))
            for label, values in zip(labels, jacobian, strict=True)
        ])
        _, spectra[name], directions = np.linalg.svd(jacobian, full_matrices=False)
        np.testing.assert_allclose(directions @ directions.T, np.eye(len(PARAMETERS)), atol=1e-12)
        for rank, vector in enumerate(directions, start=1):
            top = np.argsort(-np.abs(vector), kind="stable")[:3]
            vector = vector if vector[top[0]] >= 0 else -vector
            loadings.append(dict(model=name, rank=rank, **dict(zip(PARAMETERS, vector, strict=True))))
            dominant.extend(dict(model=name, rank=rank, order=order, parameter=PARAMETERS[i], loading=vector[i])
                            for order, i in enumerate(top, start=1))

    write_csv(output / "singular_values.csv", [dict(rank=rank, lmm=lmm, smm=smm)
              for rank, (lmm, smm) in enumerate(zip(spectra["LMM"], spectra["SMM"], strict=True), start=1)])
    write_csv(output / "direction_vectors.csv", loadings)
    write_csv(output / "dominant_loadings.csv", dominant)
    plot_singular_values(spectra, figures / figure_name)

def refit(name, quotes, config, draws, trial, max_evaluations):
    if name == "LMM":
        seed, pricer = _frozen_seed(config, quotes, 600, weight_method="rebonato")
    else:
        seed = calibrate_smm(config, quotes=quotes, weight_method="two_rate", frozen_only=True)
        annual = AnnualCurve(seed.curve, seed.maturity_grid[:-1])
        weights = frozen_weights(seed.fit.instruments, annual, weight_method="two_rate")
        pricer = FrozenPricer(seed.fit.instruments, seed.maturity_grid[:-1], seed.historical_loadings, weights)
    if tuple(option.quote for option in seed.fit.instruments) != quotes:
        raise ValueError("Expected all shocked quotes in their original order")
    fitted, timing = calibrate(seed, pricer, config, draws, name=name, method="hybrid",
                              max_evaluations=max_evaluations, trial=trial)
    errors = BASIS_POINTS * (fitted.fit.normal_volatilities - pricer.normal_quotes)
    rmse, max_error = error_metrics(errors)
    return fitted.parameters, dict(frozen_seed_converged=seed.fit.success, calibration_rmse_bp=rmse,
                                   calibration_max_abs_error_bp=max_error, **timing)


def response_metrics(fitted, baseline):
    change = fitted - baseline
    total_change = np.linalg.norm(change)
    return dict(
        total_response=total_change / np.linalg.norm(baseline),
        correlation_share=np.linalg.norm(change[CORRELATION]) / total_change if total_change else np.nan,
    )


def write_response_summary(output, results):
    responses = []
    for sigma in sorted({row["sigma_bp"] for row in results}):
        for name in JACOBIAN_BASELINES:
            rows = [row for row in results if row["sigma_bp"] == sigma and row["model"] == name]
            for metric in ("total_response", "correlation_share"):
                values = np.array([row[metric] for row in rows])
                observed = values[np.isfinite(values)]
                p50, p95 = np.quantile(observed, (0.50, 0.95)) if len(observed) else (np.nan, np.nan)
                responses.append(dict(sigma_bp=sigma, model=name, metric=metric, p50_response=p50,
                                      p95_response=p95, trials=len(rows), observations=len(observed),
                                      successful=sum(row["converged"] for row in rows)))
    write_csv(output / "recalibration_percentiles.csv", responses)


def save_matrix_responses(config, baselines, trials, output):
    curve_grid, history = curve_history(config)
    distances = []
    for model, model_grid in (("LMM", LMM_GRID), ("SMM", SMM_GRID)):
        starts = model_grid[:-1]
        live = starts > 0
        historical = historical_directions(curve_grid, history, model_grid, smm=model == "SMM")[live]
        starts = starts[live]

        def matrices(parameters):
            directions = unit_directions(starts, historical, parameters)
            diffusion = state_volatility(starts, historical, parameters, np.array([0.0]))[0]
            return directions @ directions.T, diffusion @ diffusion.T

        baseline_corr, baseline_cov = matrices(baselines[model])
        corr_scale = np.linalg.norm(baseline_corr, ord="fro")
        cov_scale = np.linalg.norm(baseline_cov, ord="fro")
        for trial in trials:
            if trial["model"] == model:
                fitted = np.array([float(trial[field]) for field in PARAMETERS])
                corr, cov = matrices(fitted)
                distances.append(dict(
                    sigma_bp=trial["sigma_bp"], model=model, run=trial["run"], live_rates=len(starts),
                    relative_correlation_distance=np.linalg.norm(corr - baseline_corr, ord="fro") / corr_scale,
                    relative_covariance_distance=np.linalg.norm(cov - baseline_cov, ord="fro") / cov_scale,
                ))
    write_csv(output / "matrix_response_trials.csv", distances)
    summary = []
    for sigma in sorted({row["sigma_bp"] for row in distances}):
        for model in baselines:
            rows = [row for row in distances if row["sigma_bp"] == sigma and row["model"] == model]
            percentiles = {}
            for metric in ("relative_correlation_distance", "relative_covariance_distance"):
                p50, p95 = np.quantile([row[metric] for row in rows], (0.50, 0.95))
                percentiles.update({f"{metric}_p50": p50, f"{metric}_p95": p95})
            summary.append(dict(sigma_bp=sigma, model=model, trials=len(rows), live_rates=rows[0]["live_rates"],
                                **percentiles))
    write_csv(output / "matrix_response_percentiles.csv", summary)


def summarize_saved_trials(source, output):
    parameters = {row["model"]: np.array([float(row[field]) for field in PARAMETERS])
                  for row in read_csv(output / "baseline_parameters.csv")}
    trials_path = output / "recalibration_trials.csv"
    trials = read_csv(trials_path)
    for row in trials:
        fitted = np.array([float(row[field]) for field in PARAMETERS])
        row.pop("correlation_response", None)
        row.update(sigma_bp=float(row["sigma_bp"]), converged=row["converged"] == "True",
                   **response_metrics(fitted, parameters[row["model"]]))
    write_csv(trials_path, trials)
    write_response_summary(output, trials)
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    config = replace(Config(), valuation_date=date.fromisoformat(settings["valuation_date"]))
    save_matrix_responses(config, parameters, trials, output)


def perturb_and_refit(config, quotes, draws, baselines, max_evaluations, output):
    rng = np.random.default_rng(QUOTE_SHOCK_SEED)
    results = []
    for sigma in SHOCK_SIZES_BP:
        shocks = rng.normal(scale=sigma, size=(TRIALS, len(quotes)))
        for trial, shock in enumerate(shocks, start=1):
            print(f"Quote noise {sigma:g} bp | surface {trial}/{TRIALS}", flush=True)
            shocked = tuple(replace(quote, normal_vol=quote.normal_vol + change / BASIS_POINTS)
                            for quote, change in zip(quotes, shock, strict=True))
            for name, baseline in baselines.items():
                fitted, timing = refit(name, shocked, config, draws, trial, max_evaluations)
                results.append(dict(sigma_bp=sigma, **timing, **response_metrics(fitted, baseline),
                                    **dict(zip(PARAMETERS, fitted, strict=True))))
                write_csv(output / "recalibration_trials.csv", results)
        write_response_summary(output, results)
    save_matrix_responses(config, baselines, results, output)


def run_experiment(source, output, figures):
    config, quotes, draws, parameters, max_evaluations = calibration_inputs(source)
    output.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    baselines = {name: parameters[name, "hybrid"] for name in JACOBIAN_BASELINES}
    jacobians = load_jacobians(source, config, quotes, draws, baselines["LMM"])
    save_svd([quote.label for quote in quotes], jacobians, output, figures)
    for name, baseline in baselines.items():
        unshocked, _ = refit(name, quotes, config, draws, 0, max_evaluations)
        np.testing.assert_allclose(unshocked, baseline, rtol=1e-8, atol=1e-10)
    write_csv(output / "baseline_parameters.csv", [
        dict(model=name, method="hybrid", **dict(zip(PARAMETERS, values, strict=True)))
        for name, values in baselines.items()
    ])
    (output / "settings.json").write_text(json.dumps(dict(
        quotes=len(quotes), trials_per_sigma=TRIALS, sigma_bp=SHOCK_SIZES_BP, quote_shock_seed=QUOTE_SHOCK_SEED,
        calibration_paths=PATHS, max_evaluations=max_evaluations, jacobian_baselines=JACOBIAN_BASELINES,
        perturbation_baselines={name: "hybrid" for name in baselines},
    ), indent=2) + "\n", encoding="utf-8")
    perturb_and_refit(config, quotes, draws, baselines, max_evaluations, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=CALIBRATION_OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    parser.add_argument("--summarize-only", action="store_true", help="Update responses from saved fitted parameters")
    args = parser.parse_args()
    if args.summarize_only:
        summarize_saved_trials(args.source, args.output)
    else:
        run_experiment(args.source, args.output, args.figures)


if __name__ == "__main__":
    main()
