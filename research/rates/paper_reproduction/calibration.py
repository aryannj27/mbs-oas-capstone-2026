"""Hybrid and full Monte Carlo fits, scramble benchmarks, and Jacobian checks."""

import numpy as np

from experiments.rates_engine_calibration import PARAMETERS, write_csv
from rates_engine._calibration import LOWER, UPPER
from rates_engine.config import Config
from rates_research import (
    calibration_scramble_benchmark, jacobian_step_disagreement, monte_carlo_calibration, seeded_refit,
)

DIRECTORY = "monte_carlo_calibration_jacobian_stop"


def save_bounds(destination):
    write_csv(destination / "bounds.csv", [
        dict(parameter=name, lower=lo, upper=hi,
             lower_q=np.exp(lo) if name.startswith("log_q") else "",
             upper_q=np.exp(hi) if name.startswith("log_q") else "")
        for name, lo, hi in zip(PARAMETERS, LOWER, UPPER, strict=True)
    ])


def run(output):
    destination = output / DIRECTORY
    monte_carlo_calibration.run_experiment(destination, output / "figures", seed=Config.shock_seed,
                                            workers=Config.workers, max_evaluations=100)
    save_bounds(destination)
    jacobian_step_disagreement.run_experiment(destination)
    seeded_refit.run_experiment(destination, destination / "seeded_refit_mc_jacobian")
    calibration_scramble_benchmark.run(source=destination, output=output / "calibration_scramble_benchmark")
