"""Price European CMS spread options and propagate swaption quote noise."""

from dataclasses import replace
import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from experiments.rates_engine_calibration import BASIS_POINTS, PARAMETERS, write_csv
from rates_engine._calibration import FLOOR, LOWER, UPPER, empty_fit
from rates_engine._mc_calibration import fit_mc
from rates_engine._simulation import PricingRun
from rates_engine.config import FACTORS, STEPS_PER_YEAR
from rates_engine.model import minimum_envelope
from rates_engine.quotes import SQRT_2PI
from rates_research.calibration_robustness import calibration_inputs, read_csv
from rates_research.historical_correlation_calibration import mc_jacobian, model_inputs
from rates_research.monte_carlo_calibration import normal_vols, sobol_draws

from .calibration import DIRECTORY as CALIBRATION
from .identification import FULL_FITS
from .quote_risk import quote_risk

DIRECTORY = "cms_spread_options"
EXPIRY = 5
OFFSETS = np.array([0, 25, 75, -25, -75])
PAIRS = 50_000
SEED = 20261127
VOL_BUMP_BP = 1.0


def normal_volatility(premium_bp, signed_moneyness, discount):
    """Return the Bachelier volatility in bp and vega in premium bp per vol bp."""
    target = float(premium_bp) / BASIS_POINTS
    intrinsic = discount * max(signed_moneyness, 0)
    if target <= intrinsic:
        raise ValueError("Bachelier implied volatility requires a premium above intrinsic value")

    def price(total_sd):
        d = signed_moneyness / total_sd
        return discount * (signed_moneyness * ndtr(d) + total_sd * np.exp(-0.5 * d*d) / SQRT_2PI)

    upper = 2 * (abs(signed_moneyness) + target / discount + 1e-10) * SQRT_2PI
    total_sd = brentq(lambda sd: price(sd) - target, 1e-12, upper, xtol=1e-14)
    vol = total_sd / np.sqrt(EXPIRY)
    vega = discount * np.sqrt(EXPIRY) * np.exp(-0.5 * (signed_moneyness/total_sd)**2) / SQRT_2PI
    return BASIS_POINTS * vol, vega


def add_implied_vol_results(rows, risks, comparisons, prices, discount):
    """Apply the inverse Bachelier vega to the local premium sensitivities."""
    quoting = {}
    for row in rows:
        offset = int(row["strike_offset_bp"])
        # Every strike on the ladder is at or out of the money for its payoff sign.
        moneyness = -abs(offset) / BASIS_POINTS
        vol, vega = normal_volatility(row["premium_bp"], moneyness, discount)
        row.update(implied_vol_bp=vol, bachelier_vega=vega,
                   implied_vol_mc_se_bp=float(row["premium_mc_se_bp"]) / vega,
                   parallel_iv_sensitivity=float(row["parallel_vega"]) / vega,
                   parallel_iv_mc_se=float(row["parallel_vega_mc_se"]) / vega)
        quoting[row["model"], offset] = vol, vega
    for row in risks:
        offset = int(row["strike_offset_bp"])
        vol, vega = normal_volatility(row["premium_bp"], -abs(offset) / BASIS_POINTS, discount)
        row.update(implied_vol_bp=vol, implied_vol_noise_sd_bp=float(row["quote_noise_sd_bp"]) / vega,
                   implied_vol_noise_mc_se_bp=float(row["quote_noise_sd_mc_se_bp"]) / vega,
                   top_five_implied_vol_noise_sd_bp=float(row["top_five_quote_noise_sd_bp"]) / vega)
    for i, row in enumerate(comparisons):
        offset = int(row["strike_offset_bp"])
        lmm, lmm_vega = quoting["LMM", offset]
        smm, smm_vega = quoting["SMM", offset]
        paired = prices["SMM"][:, i] / smm_vega - prices["LMM"][:, i] / lmm_vega
        row.update(smm_minus_lmm_iv_bp=smm - lmm, paired_iv_mc_se_bp=paired.std(ddof=1) / np.sqrt(len(paired)))


def paired_payoffs(pricer, theta, draws, config, strikes):
    _, _, rates, discounts = pricer.run(theta, draws, config, record_swap_rates=True, antithetic=True)
    spread = (rates[..., 0] - rates[..., 1])[..., None]
    intrinsic = (spread - strikes) * np.where(OFFSETS >= 0, 1, -1)
    return BASIS_POINTS * (discounts * np.maximum(intrinsic, 0)).mean(axis=1)


def covariance_loadings(name, specification, jacobian, active):
    """Return the five leading covariance directions in the original coordinates."""
    _, singular, vectors = np.linalg.svd(jacobian, full_matrices=False)
    rows = []
    for pc, (s, vector) in enumerate(zip(singular[:-6:-1], vectors[:-6:-1], strict=True), start=1):
        direction = np.zeros(len(PARAMETERS))
        direction[active] = vector * np.copysign(1.0, vector[np.argmax(abs(vector))])
        rows.append(dict(model=name, specification=specification, pc=pc, parameter_sd=1 / s,
                         **dict(zip(PARAMETERS, direction, strict=True))))
    return rows


def run(output):
    calibration = output / CALIBRATION
    full_fits = output / FULL_FITS
    output = output / DIRECTORY
    output.mkdir(parents=True, exist_ok=True)
    config, quotes, calibration_draws, parameters, budget = calibration_inputs(calibration)
    settings = json.loads((calibration / "settings.json").read_text())
    validation_seed = np.random.SeedSequence(settings["seed"], spawn_key=tuple(settings["validation_spawn_key"]))
    validation = sobol_draws(calibration_draws.shape[1], validation_seed, paths=settings["validation_paths"])
    avg_errors = read_csv(calibration / "relative_errors.csv")
    fits = {row["model"]: row for row in read_csv(full_fits / "summary.csv") if row["specification"] == "full"}
    market = BASIS_POINTS * np.array([q.normal_vol for q in quotes])
    draws = np.random.default_rng(SEED).standard_normal((PAIRS, EXPIRY * STEPS_PER_YEAR, FACTORS))
    fixed = ~np.isin(PARAMETERS, ("beta_2", "beta_3"))
    widths = UPPER - LOWER
    rows, risks, conditions, refits, components, prices = [], [], [], [], [], {}

    def append_condition(name, specification, j, active):
        conditions.append(dict(model=name, specification=specification, free_parameters=int(active.sum()),
                               native_condition_number=np.linalg.cond(j),
                               scaled_condition_number=np.linalg.cond(j * widths[active])))

    for name in ("LMM", "SMM"):
        theta = parameters[name, "hybrid"]
        np.testing.assert_array_equal(theta, [float(fits[name][p]) for p in PARAMETERS])
        quote_labels = [row["quote"] for row in avg_errors if (row["model"], row["method"]) == (name, "hybrid")]
        if quote_labels != [q.label for q in quotes]:
            raise ValueError(f"{name}: calibration quote order differs from the Jacobian")
        full_jacobian = np.load(full_fits / f"{name.lower()}_full_jacobian.npy")
        if full_jacobian.shape != (len(quotes), len(PARAMETERS)) or not np.isfinite(full_jacobian).all():
            raise ValueError(f"{name}: invalid calibration Jacobian")

        model, frozen = model_inputs(config, quotes, name)
        instruments = {item.quote.label: item for item in model.fit.instruments}
        legs = (instruments["5y10y"], instruments["5y2y"])
        atm_spread = legs[0].strike - legs[1].strike
        strikes = atm_spread + OFFSETS / BASIS_POINTS
        hedge = instruments["3y7y"]
        hedge_vega = hedge.annuity * np.sqrt(hedge.expiry) / SQRT_2PI
        pricer = PricingRun(replace(model, fit=empty_fit(legs, ())), STEPS_PER_YEAR)

        def values(params):
            if minimum_envelope(params) < FLOOR:
                raise ValueError(f"{name}: pricing parameters violate the volatility envelope floor")
            return paired_payoffs(pricer, params, draws, config, strikes)

        prices[name] = base = values(theta)
        shift = np.linalg.pinv(full_jacobian) @ np.full(len(quotes), VOL_BUMP_BP)
        vega = (values(theta + shift) - values(theta - shift)) / (2 * VOL_BUMP_BP)
        base_se = base.std(axis=0, ddof=1) / np.sqrt(PAIRS)
        vega_se = vega.std(axis=0, ddof=1) / np.sqrt(PAIRS)
        for i, offset in enumerate(OFFSETS):
            rows.append(dict(model=name, strike_offset_bp=offset, strike_bp=BASIS_POINTS * strikes[i],
                             premium_bp=base[:, i].mean(), premium_mc_se_bp=base_se[i],
                             parallel_vega=vega[:, i].mean(), parallel_vega_mc_se=vega_se[i],
                             hedge_notional=-vega[:, i].mean() / hedge_vega,
                             hedge_notional_mc_se=vega_se[i] / hedge_vega))

        fit = fit_mc(replace(model, parameters=theta), frozen, config, active=fixed,
                     max_mc_evaluations=budget, early_stop=False, prediction_stop=True,
                     calibration_normals=calibration_draws, calibration_antithetic=False)
        if not fit.fit.success:
            raise RuntimeError(f"{name}: {fit.fit.message}")
        np.testing.assert_array_equal(fit.parameters[~fixed], theta[~fixed])
        unchanged = np.array_equal(fit.parameters, theta)
        constrained_jacobian = mc_jacobian(fit, fixed, config, calibration_draws)
        if unchanged:
            np.testing.assert_allclose(constrained_jacobian, full_jacobian[:, fixed], rtol=1e-7, atol=1e-6)
            constrained_jacobian = full_jacobian[:, fixed]
        constrained_premium = base.mean(axis=0) if unchanged else values(fit.parameters).mean(axis=0)
        valid = normal_vols(fit, validation, config, fit.parameters)
        refits.append(dict(model=name, same_fit=unchanged, validation_rmse_bp=np.sqrt(np.mean((valid-market)**2)),
                           residual_mc_calls=fit.fit.evaluations, termination=fit.fit.message))

        all_params = np.ones(len(theta), dtype=bool)
        specifications = (
            ("free", theta, full_jacobian, all_params, base.mean(axis=0)),
            ("fixed", theta, full_jacobian, fixed, base.mean(axis=0)),
            ("fixed_refit", fit.parameters, constrained_jacobian, fixed, constrained_premium),
        )
        for specification, params, jacobian, active, premium in specifications:
            # The refit routine returns the reduced Jacobian. The risk routine takes full coordinates.
            if specification == "fixed_refit":
                full_coordinates = np.zeros_like(full_jacobian)
                full_coordinates[:, active] = jacobian
            else:
                full_coordinates = jacobian
            reduced = full_coordinates[:, active]
            append_condition(name, specification, reduced, active)
            components.extend(covariance_loadings(name, specification, reduced, active))
            if specification == "fixed_refit" and unchanged:
                risks.extend(dict(row, specification=specification) for row in list(risks)
                             if row["model"] == name and row["specification"] == "fixed")
                continue
            sd, top_five, se, bounds = quote_risk(values, params, full_coordinates, active,
                                                f"{name} {specification}")
            for i, offset in enumerate(OFFSETS):
                risks.append(dict(model=name, specification=specification, strike_offset_bp=offset,
                                  premium_bp=premium[i], quote_noise_sd_bp=sd[i], quote_noise_sd_mc_se_bp=se[i],
                                  quote_noise_pct_premium=100 * sd[i] / premium[i] if premium[i] else "",
                                  top_five_quote_noise_sd_bp=top_five[i], parameters_outside_bounds=bounds))
            write_csv(output / "quote_noise.csv", risks)

    pair_difference = prices["SMM"] - prices["LMM"]
    comparisons = [
        dict(strike_offset_bp=offset, smm_minus_lmm_bp=mean, paired_mc_se_bp=se)
        for offset, mean, se in zip(OFFSETS, pair_difference.mean(axis=0),
                                   pair_difference.std(axis=0, ddof=1) / np.sqrt(PAIRS), strict=True)
    ]
    discount = float(pricer.model.curve(EXPIRY))
    add_implied_vol_results(rows, risks, comparisons, prices, discount)
    write_csv(output / "premiums_and_hedges.csv", rows)
    write_csv(output / "model_comparison.csv", comparisons)
    write_csv(output / "quote_noise.csv", risks)
    write_csv(output / "condition_numbers.csv", conditions)
    write_csv(output / "refits.csv", refits)
    write_csv(output / "covariance_components.csv", components)
    (output / "settings.json").write_text(json.dumps(dict(
        pairs=PAIRS, seed=SEED, expiry_years=EXPIRY, tenors_years=[10, 2], atm_spread_bp=BASIS_POINTS * atm_spread,
        strike_offsets_bp=OFFSETS.tolist(), parallel_vega_bump_bp=VOL_BUMP_BP, hedge_vega=hedge_vega,
        expiry_discount_factor=discount,
        quote_sd_bp=1, covariance_bump_fraction=0.25, risk_components="all free directions",
    ), indent=2) + "\n")
