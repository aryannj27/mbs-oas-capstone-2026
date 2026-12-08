"""Compare first calibration trial steps at the saved hybrid SMM fit."""

import argparse
from pathlib import Path

import numpy as np

from experiments.rates_engine_calibration import PARAMETERS, write_csv
from rates_engine._calibration import least_squares_subset

from .calibration_robustness import CORRELATION, read_csv
from .monte_carlo_calibration import EARLY_STOP_OUTPUT


class TrialStep(Exception):
    """Stop the solver as soon as it proposes its first trial."""


def first_trial_step(theta, residual, jac):
    start = None

    def evaluate(parameters):
        nonlocal start
        if start is not None:
            raise TrialStep(parameters - start)
        start = parameters.copy()
        return residual

    try:
        least_squares_subset(evaluate, theta, slice(None), 2, jacobian=lambda _: jac)
    except TrialStep as trial:
        return trial.args[0]
    raise RuntimeError("The calibration solver stopped before proposing a trial step")


def jacobian(path, quotes):
    rows = read_csv(path)
    if [row["quote"] for row in rows] != quotes:
        raise ValueError(f"Quote order in {path.name} differs from the calibration surface")
    return np.array([[float(row[name]) for name in PARAMETERS] for row in rows])


def run_experiment(source):
    (parameters,) = [row for row in read_csv(source / "parameters.csv")
                     if (row["model"], row["method"]) == ("SMM", "hybrid")]
    theta = np.array([float(parameters[name]) for name in PARAMETERS])
    rows = [row for row in read_csv(source / "relative_errors.csv")
            if (row["model"], row["method"]) == ("SMM", "hybrid")]
    labels = [row["quote"] for row in rows]
    market = np.array([float(row["market_normal_vol_bp"]) for row in rows])
    calibrated = np.array([float(row["calibration_normal_vol_bp"]) for row in rows])
    residual = calibrated - market
    fw = jacobian(source / "jacobian_frozen_at_hybrid.csv", labels)
    mc = jacobian(source / "jacobian_mc_at_hybrid.csv", labels)

    scale = np.linalg.norm(market)
    step_fw = first_trial_step(theta, residual / scale, fw / scale)
    step_mc = first_trial_step(theta, residual / scale, mc / scale)
    delta = step_fw - step_mc
    distance = np.linalg.norm(delta)
    mc_step_norm = np.linalg.norm(step_mc)
    summary = dict(
        fit="hybrid", fw_step_norm=np.linalg.norm(step_fw), mc_step_norm=mc_step_norm,
        step_distance=distance,
        relative_step_distance_pct=100 * distance / mc_step_norm if mc_step_norm else "",
        correlation_share_squared_distance_pct=100 * (np.linalg.norm(delta[CORRELATION]) / distance)**2
        if distance else "",
    )
    step_rows = [
        dict(fit="hybrid", parameter=name, baseline=value,
             fw_step=fw_value, mc_step=mc_value, difference=change)
        for name, value, fw_value, mc_value, change in
        zip(PARAMETERS, theta, step_fw, step_mc, delta, strict=True)
    ]

    output = source / "step_disagreement"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "summary.csv", [summary])
    write_csv(output / "steps.csv", step_rows)
    print(f"Saved calibration trial steps to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=EARLY_STOP_OUTPUT)
    run_experiment(parser.parse_args().source)


if __name__ == "__main__":
    main()
