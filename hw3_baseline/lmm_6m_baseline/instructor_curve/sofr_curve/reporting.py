from __future__ import annotations

import numpy as np


def calibration_report(result, grid=None) -> dict:
    if grid is None:
        grid = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50], dtype=float)
    grid = grid[grid <= result.curve.spline_basis.end]
    return {
        "diagnostics": dict(result.diagnostics),
        "convexity": {
            "sigma": result.convexity.sigma,
            "success": result.convexity.success,
            "message": result.convexity.message,
        },
        "effr": {
            "edges": [d.isoformat() for d in result.effr.curve.edges],
            "levels": result.effr.curve.levels.tolist(),
            "residuals": result.effr.residuals.tolist(),
        },
        "sofr_basis": {
            "levels": result.sofr_basis.basis_levels.tolist(),
            "event_amplitudes": result.sofr_basis.event_amplitudes.tolist(),
        },
        "curve_grid": {
            "T": grid.tolist(),
            "discount": np.asarray(result.curve.discount(grid)).tolist(),
            "forward": np.asarray(result.curve.forward(grid)).tolist(),
            "fpp": np.asarray(result.curve.forward(grid, 2)).tolist(),
        },
    }
