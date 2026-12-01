"""Run configuration (Stage-wide). Nothing downstream hard-codes the valuation date or the grids.

Units used everywhere in src/:
  rates            decimals (0.0412); tables state % or bp explicitly
  time             years ACT/365F from the valuation date (the production curve's model time)
  normal vols      decimal per sqrt(yr) internally; bp/sqrt(yr) in tables
  lognormal vols   decimal per sqrt(yr)
  prices           points per 100 original principal
  DV01 / KR01      price points per 100 per 1bp synthetic par-rate move
  Vega01           price points per 100 per 1 normal-vol bp (RMS) quote-direction move
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, asdict, field

import numpy as np


@dataclass
class OASConfig:
    valuation_date: dt.date = dt.date(2026, 8, 31)

    # ---- forward grid (Stage A/B): quarterly tenors, absolute maturity horizon
    tenor: float = 0.25                      # forward tenor (years of model time)
    accrual_scale: float = 365.0 / 360.0     # delta_i = (T_{i+1}-T_i) * 365/360  (ACT/360 on the ACT/365F grid)
    liquid_horizon: float = 30.0             # last market-supported maturity of the SOFR curve
    horizon: float = 50.0                    # absolute LMM maturity horizon (Stage B); 30.0 for Stage A
    tail_kappa: float = 2.0                  # 30-50Y forward tail: f(T)=f30 + f'30*kappa*(1-exp(-(T-30)/kappa))

    # ---- LMM volatility / correlation specification carried over from HW2
    corr_spec: str = "Deformed PCA3"         # HW2 challenger spec (HW2 memo recommended Structured 3F; see report S1)
    q_knots: tuple = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
    q_norm_T: float = 5.0
    w_fut: float = 1.0
    w_swpt: float = 1.0
    lambda_q: float = 50.0
    swaption_fit_domain: str = "all"

    # ---- simulation (Stage C/D)
    dt: float = 1.0 / 12.0                   # stochastic time step (monthly); 1/24 for the half-monthly check
    seed: int = 20261116
    n_pairs: int = 128                       # antithetic pairs for smoke tests
    n_pairs_final: int = 2048                # final check
    batch_pairs: int = 256                   # pairs simulated per batch (streaming, no full cube)

    # ---- instruments (Stage D/E/G)
    n_months: int = 360
    note_rate: float = 0.0725                # borrower note / WAC (scheduled amortisation)
    investor_coupon: float = 0.06            # pass-through coupon
    market_price: float = 100.0              # illustrative market price for OAS

    # ---- prepayment (Stage F): fixed, labelled classroom assumptions
    s_mort: float = 0.025                    # mortgage-over-10Y-swap spread (synthetic-dataset assumption)
    seasoning_months: float = 30.0
    swap_benchmark_years: float = 10.0

    # ---- risk (Stage H)
    bump: float = 1e-4                       # 1bp synthetic par shift
    half_bump: float = 0.5e-4
    key_rates: tuple = (0.5, 1, 2, 3, 5, 7, 10, 15, 20, 25, 30)
    vol_bump: float = 1e-4                   # 1 normal-vol bp
    duration_bump: float = 25e-4             # final figure 1

    @property
    def n_fwd(self) -> int:
        return int(round(self.horizon / self.tenor))

    @property
    def grid(self) -> np.ndarray:
        return np.arange(self.n_fwd + 1) * self.tenor

    def save(self, path: str, extra: dict | None = None):
        d = asdict(self)
        d["valuation_date"] = str(self.valuation_date)
        d.update(extra or {})
        with open(path, "w") as f:
            json.dump(d, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
