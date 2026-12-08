"""Propagate swaption quote noise along parameter covariance directions."""

import numpy as np

from experiments.rates_engine_calibration import PARAMETERS
from rates_engine._calibration import FLOOR, LOWER, UPPER
from rates_engine.model import minimum_envelope

QUOTE_SD_BP = 1.0
BUMP_FRACTION_OF_SD = 0.25


def quote_risk(values, theta, jacobian, active, name):
    _, singular, vectors = np.linalg.svd(jacobian[:, active], full_matrices=False)
    if singular[-1] <= np.finfo(float).eps * max(jacobian.shape) * singular[0]:
        raise ValueError(f"{name}: calibration Jacobian is rank deficient")
    outside = set()
    pc_moves = []
    for sd, vector in zip(QUOTE_SD_BP / singular[::-1], vectors[::-1], strict=True):
        direction = np.zeros_like(theta)
        direction[active] = vector * np.copysign(1.0, vector[np.argmax(np.abs(vector))])
        step = BUMP_FRACTION_OF_SD * sd * direction
        down, up = theta - step, theta + step
        if min(minimum_envelope(down), minimum_envelope(up)) < FLOOR:
            raise ValueError(f"{name}: covariance bump violates the volatility envelope floor")
        outside.update(np.flatnonzero((down < LOWER) | (down > UPPER) | (up < LOWER) | (up > UPPER)))
        pc_moves.append((values(up) - values(down)) / (2 * BUMP_FRACTION_OF_SD))
        print(f"{name} | {len(pc_moves)}/{len(singular)} directions", flush=True)

    pc_moves = np.stack(pc_moves)
    pc_means = pc_moves.mean(axis=1)
    quote_sd = np.linalg.norm(pc_means, axis=0)
    weights = np.divide(pc_means, quote_sd, out=np.zeros_like(pc_means), where=quote_sd > 0)
    # Use common-pair covariance across directions in the delta-method MC error.
    quote_se = np.einsum("kpi,ki->pi", pc_moves, weights).std(axis=0, ddof=1) / np.sqrt(pc_moves.shape[1])
    return quote_sd, np.linalg.norm(pc_means[:5], axis=0), quote_se, " ".join(PARAMETERS[i] for i in sorted(outside))
