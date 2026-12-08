from __future__ import annotations

import numpy as np


def quote_scale(bid, ask, fallback: float, minimum: float = 1e-7) -> float:
    if bid is not None and ask is not None and ask >= bid:
        half = 0.5 * (ask - bid)
        return max(float(half), minimum)
    return max(float(fallback), minimum)


def normalized_residual(model: float, market: float, scale: float, weight: float = 1.0) -> float:
    return float(np.sqrt(max(weight, 0.0)) * (model - market) / scale)
