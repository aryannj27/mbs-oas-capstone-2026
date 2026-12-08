"""Compare hybrid fits with free, zero, or midpoint correlation deformations."""

from dataclasses import replace
import json

import numpy as np

from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, error_metrics, write_csv
from rates_engine._calibration import LOWER, STARTS, UPPER, seed_fit
from rates_engine._mc_calibration import fit_mc
from rates_engine.config import ROOT

from .calibration_robustness import OUTPUT as ROBUSTNESS, calibration_inputs, read_csv, save_svd
from .frozen_weight_accuracy import FIGURES
from .historical_correlation_calibration import mc_jacobian, model_inputs
from .monte_carlo_calibration import EARLY_STOP_OUTPUT, normal_vols, sobol_draws

OUTPUT = ROOT / "outputs" / "rates_research" / "correlation_constraints"
BETA = np.isin(PARAMETERS, ("beta_2", "beta_3"))
DEFORMATION = BETA | np.isin(PARAMETERS, ("alpha_2", "alpha_3"))


def run(*, source=EARLY_STOP_OUTPUT, output=OUTPUT, figures=FIGURES,
        spectrum_output=ROBUSTNESS / "hybrid_jacobian_analysis", include_alternatives=True):
    config, quotes, draws, saved, budget = calibration_inputs(source)
    settings = json.loads((source / "settings.json").read_text(encoding="utf-8"))
    stream = np.random.SeedSequence(settings["seed"], spawn_key=tuple(settings["validation_spawn_key"]))
    validation = sobol_draws(draws.shape[1], stream, paths=settings["validation_paths"])
    market = BASIS_POINTS * np.array([quote.normal_vol for quote in quotes])
    benchmarks = {row["model"]: row for row in read_csv(source / "summary.csv")
                  if row["method"] == "hybrid"}
    rows, ranges, full_jacobians = [], [], {}
    output.mkdir(parents=True, exist_ok=True)

    for family in ("LMM", "SMM"):
        model, pricer = model_inputs(config, quotes, family)
        original = saved[family, "hybrid"]
        specifications = [("full", np.zeros(len(PARAMETERS), dtype=bool), np.zeros_like(original))]
        if include_alternatives:
            path = output.with_name(f"{family.lower()}_fit_region") / "parameter_intervals.csv"
            intervals = {row["parameter"]: row for row in read_csv(path)}
            midpoints = np.zeros(len(PARAMETERS))
            for i in np.flatnonzero(DEFORMATION):
                interval = intervals[PARAMETERS[i]]
                np.testing.assert_equal(float(interval["baseline"]), original[i])
                midpoints[i] = (float(interval["lower"]) + float(interval["upper"])) / 2
                ranges.append(dict(model=family, **interval, midpoint=midpoints[i]))
            specifications.extend((
                ("all_zero", DEFORMATION, np.zeros_like(original)),
                ("beta_zero", BETA, np.zeros_like(original)),
                ("midpoint", DEFORMATION, midpoints),
            ))
        for name, pinned, values in specifications:
            active = ~pinned
            if name == "full":
                normal = normal_vols(model, draws, config, original) / BASIS_POINTS
                benchmark = benchmarks[family]
                fitted = replace(model, parameters=original, fit=replace(
                    model.fit, normal_volatilities=normal, success=True,
                    evaluations=int(benchmark["residual_mc_calls"]), message=benchmark["termination"],
                ))
            else:
                starts = [np.r_[envelope, np.zeros(10)] for envelope in STARTS]
                if name == "midpoint":
                    # Reproduce the previous midpoint fit's additional start.
                    starts.append(original.copy())
                for start in starts:
                    start[pinned] = values[pinned]
                seeds = [seed_fit(pricer, 600, active=active, start=start) for start in starts]
                initial, frozen = min(seeds, key=lambda candidate: (not candidate[1].success, candidate[1].cost))
                fitted = fit_mc(replace(model, parameters=initial), pricer, config, max_mc_evaluations=budget,
                                early_stop=False, active=active, calibration_normals=draws,
                                calibration_antithetic=False, prediction_stop=True)
                if not frozen.success or not fitted.fit.success:
                    raise RuntimeError(f"{family} {name}: {frozen.message} / {fitted.fit.message}")
            np.testing.assert_array_equal(fitted.parameters[pinned], values[pinned])
            calibration = BASIS_POINTS * fitted.fit.normal_volatilities
            validated = normal_vols(model, validation, config, fitted.parameters)
            cal_rmse, cal_max = error_metrics(calibration - market)
            val_rmse, val_max = error_metrics(validated - market)
            if name == "full":
                np.testing.assert_allclose([cal_rmse, val_rmse],
                                           [float(benchmarks[family][f"{stage}_rmse_bp"])
                                            for stage in ("calibration", "validation")], atol=1e-8, rtol=0)
            jac = mc_jacobian(fitted, active, config, draws)
            if name == "full":
                full_jacobians[family] = jac
            native = np.linalg.cond(jac)
            scaled = np.linalg.cond(jac * (UPPER - LOWER)[active])
            np.save(output / f"{family.lower()}_{name}_jacobian.npy", jac)
            rows.append(dict(model=family, specification=name, free_parameters=int(active.sum()),
                             calibration_rmse_bp=cal_rmse, validation_rmse_bp=val_rmse,
                             calibration_max_abs_error_bp=cal_max, validation_max_abs_error_bp=val_max,
                             native_condition_number=native, scaled_condition_number=scaled,
                             residual_mc_calls=fitted.fit.evaluations, termination=fitted.fit.message,
                             **dict(zip(PARAMETERS, fitted.parameters, strict=True))))
            write_csv(output / "summary.csv", rows)
            print(f"{family} {name}: RMSE {cal_rmse:.3f} / {val_rmse:.3f} bp, "
                  f"condition numbers {native:.1f} / {scaled:.1f}", flush=True)
    if include_alternatives:
        write_csv(output / "parameter_intervals.csv", ranges)
    figures.mkdir(parents=True, exist_ok=True)
    spectrum_output.mkdir(parents=True, exist_ok=True)
    save_svd([quote.label for quote in quotes], full_jacobians, spectrum_output, figures,
             figure_name="calibration_jacobian_singular_values_hybrid.pdf")


if __name__ == "__main__":
    run()
