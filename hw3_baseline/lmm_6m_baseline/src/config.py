"""Run configuration. Nothing downstream hard-codes the calibration date or grid.

Unit conventions used everywhere in src/ (see README "Units"):
  * rates            : decimals internally (0.0412 = 4.12% = 412 bp)
  * times            : years, ACT/365F from the valuation date
  * normal vols      : decimal per sqrt(year) internally; reported in bp/sqrt(yr) (x 1e4)
  * lognormal vols   : decimal per sqrt(year) (sigma_i(t) in dL/L = ... + sigma dW)
  * option premiums  : as quoted (price points for SOFR futures options), converted /100
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    valuation_date: dt.date = dt.date(2026, 8, 31)
    root: str = "."

    # LMM grid: T_i = 0, 0.5, ..., 29.5 (years ACT/365F) ; forwards L_i = L(t; T_i, T_i+1)
    tenor: float = 0.5
    # accrual delta_i in L_i = (P_i/P_{i+1} - 1)/delta_i. Default = the instructor's convention in
    # full_history_driver.py: annualisation (365.25/360)*2  ->  delta = 360/730.5 = 0.49281.
    # (A pure Act/360 accrual of a 182.5-day half-year would be 0.50694; see README.)
    delta: float = 360.0 / (2.0 * 365.25)
    horizon: float = 30.0                   # end of the historical-correlation domain
    ext_horizon: float = 60.0               # extended grid for swaptions with expiry+tenor > 30Y

    # q(T): cubic spline in log q, normalised q(q_norm_T) = 1
    q_knots: tuple = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
    q_norm_T: float = 5.0

    # joint objective  L = wF*sum(eF^2) + wS*sum(eS^2) + lambda_q * int q''(T)^2 dT   (errors in bp)
    w_fut: float = 1.0
    w_swpt: float = 1.0
    lambda_q: float = 50.0
    swaption_fit_domain: str = "all"        # "all" or "inside" (expiry+tenor <= 30Y only)

    # Monte Carlo
    mc_paths: int = 2 ** 14
    mc_dt: float = 0.25
    mc_seed: int = 20260831
    mc_scrambles: int = 4
    mc_fast: bool = False

    # long-end diagnostic block
    longend_start: float = 10.0

    @property
    def grid(self) -> np.ndarray:
        """Tenor dates T_0..T_N (N+1 points, 0..30)."""
        n = int(round(self.horizon / self.tenor))
        return np.arange(n + 1) * self.tenor

    @property
    def ext_grid(self) -> np.ndarray:
        n = int(round(self.ext_horizon / self.tenor))
        return np.arange(n + 1) * self.tenor

    @property
    def n_fwd(self) -> int:
        return len(self.grid) - 1

    @property
    def data_dir(self) -> str:
        return f"{self.root}/instructor_curve/data"

    @property
    def out_dir(self) -> str:
        return f"{self.root}/output"
