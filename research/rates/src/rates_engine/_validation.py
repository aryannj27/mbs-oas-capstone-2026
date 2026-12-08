"""Common reporting for spot-measure validation with independent pair averages."""
from dataclasses import dataclass

import numpy as np

from ._simulation import PricingRun
from .config import FACTORS, STEPS_PER_YEAR
from .initialize import shock_cache
from .quotes import SQRT_2PI

MATURITY_CHECKS = tuple((float(t), float(t)) for t in (1, 5, 10, 20, 30))
PRE_MATURITY_CHECKS = ((1.0, 5.0), (2.0, 10.0), (5.0, 20.0))


@dataclass(frozen=True)
class Validation:
    bond_checks: list[dict]
    swaptions: list[dict]
    normal_vol_rmse_bp: float
    jacobian_singular_values: list[float]
    step_comparison: list[dict]


def _mean_se(values):
    means = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / np.sqrt(len(values))
    # A deterministic cash flow can acquire a tiny computed variance from
    # floating-point rounding in the reduction.
    deterministic = np.ptp(values, axis=0) == 0
    return np.where(deterministic, values[0], means), np.where(deterministic, 0, se)


def _bond_report(model, observations, samples, flag_limit):
    means, errors = _mean_se(samples)
    records = []
    for (time, maturity), price, se in zip(observations, means, errors):
        target = float(model.curve(maturity))
        difference = float(price - target)
        z = float(difference / se) if se > 0 else (0.0 if abs(difference) <= 1e-12 else None)
        records.append(dict(time=float(time), maturity=float(maturity), estimate=float(price),
                            initial_price=target, difference=difference, standard_error=float(se),
                            z_score=z, flagged=z is None or abs(z) > flag_limit))
    return records


def validate_model(model, config, flag_limit, refine):
    checks = MATURITY_CHECKS + PRE_MATURITY_CHECKS
    run = PricingRun(model, STEPS_PER_YEAR, checks)
    normals, _ = shock_cache(config)
    start = config.calibration_pairs
    if config.shock_seed == model.fit.calibration_seed:
        start = max(start, model.fit.calibration_pairs)
    end = start + config.validation_pairs
    if start < 0 or end > len(normals) or config.validation_pairs < 2:
        raise ValueError("The shock cache must cover the validation pair range")
    prices, bonds = run.run(model.parameters, normals[start:end, :run.steps], config)
    price_mean, price_se = _mean_se(prices)
    expiries = np.array([item.expiry for item in model.fit.instruments])
    annuities = np.array([item.annuity for item in model.fit.instruments])
    market = np.array([item.quote.normal_vol for item in model.fit.instruments])
    frozen = model.fit.frozen_normal_volatilities
    conversion = SQRT_2PI / (annuities * np.sqrt(expiries))
    normal = price_mean * conversion
    rows = [
        dict(label=item.quote.label, expiry=item.expiry, tenor=item.quote.tenor,
             premium=float(price_mean[i]), premium_se=float(price_se[i]),
             market_premium=float(market[i] / conversion[i]),
             frozen_premium=float(frozen[i] / conversion[i]),
             market_normal_vol_bp=float(market[i] * 10_000),
             frozen_normal_vol_bp=float(frozen[i] * 10_000),
             mc_normal_vol_bp=float(normal[i] * 10_000),
             mc_normal_vol_se_bp=float(price_se[i] * conversion[i] * 10_000))
        for i, item in enumerate(model.fit.instruments)
    ]
    comparison = []
    if refine:
        fine_run = PricingRun(model, 2 * STEPS_PER_YEAR, checks)
        fresh = np.random.default_rng(np.random.SeedSequence([config.shock_seed, 24, 1]))
        fine = fresh.standard_normal((config.validation_pairs, fine_run.steps, FACTORS))
        coarse = fine.reshape(len(fine), run.steps, 2, FACTORS).sum(axis=2) / np.sqrt(2)
        coarse_prices, coarse_bonds = run.run(model.parameters, coarse, config)
        fine_prices, fine_bonds = fine_run.run(model.parameters, fine, config)
        price_change, price_error = _mean_se((fine_prices - coarse_prices) * conversion * 10_000)
        bond_change, bond_error = _mean_se(fine_bonds - coarse_bonds)
        comparison = [dict(label=item.quote.label, fine_minus_coarse=float(change),
                           paired_se=float(se), units="normal volatility bp")
                      for item, change, se in zip(model.fit.instruments, price_change, price_error)]
        comparison.extend(dict(time=float(t), maturity=float(maturity), fine_minus_coarse=float(change),
                               paired_se=float(se), units="bond price")
                          for (t, maturity), change, se in zip(run.bond_checks, bond_change, bond_error))
    return Validation(_bond_report(model, run.bond_checks, bonds, flag_limit), rows,
                      float(np.sqrt(np.mean((normal - market) ** 2)) * 10_000),
                      np.linalg.svd(model.jacobian, compute_uv=False).tolist(), comparison)
