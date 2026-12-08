"""Run the calibration experiment described in src/instructions/experiments/model_calibration.md."""

import argparse
import csv
from dataclasses import replace
from datetime import date
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
from scipy.special import erfinv

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize

from rates_engine._calibration import finite_jacobian
from rates_engine._simulation import PricingRun
from rates_engine._validation import MATURITY_CHECKS, PRE_MATURITY_CHECKS, _bond_report, _mean_se
from rates_engine.config import Config, ROOT, STEPS_PER_YEAR
from rates_engine.initialize import shock_cache
from rates_engine.lmm.calibrate import calibrate as calibrate_lmm
from rates_engine.quotes import SQRT_2PI, load_quotes
from rates_engine.smm.calibrate import calibrate as calibrate_smm

PARAMETERS = ("a", "b", "c", "d", "log_q_0.5Y", "log_q_2Y", "log_q_10Y", "log_q_20Y",
              "log_q_30Y", "log_q_50Y", "alpha_2", "beta_2", "alpha_3", "beta_3")
BASIS_POINTS = 10_000
ANNUITY_TOLERANCE = 1e-10


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def error_metrics(errors_bp):
    return float(np.sqrt(np.mean(errors_bp**2))), float(np.max(np.abs(errors_bp)))


def annuity_schedule():
    """Instructor Stage D cash flows per 100 principal, with zero prepayment."""
    months = 360
    principal, note, coupon = 100.0, 0.0725 / 12, 0.06 / 12
    level_payment = principal * note / -np.expm1(-months * np.log1p(note))
    dates = np.arange(1, months + 1) / 12
    balances = np.empty(months + 1)
    scheduled = np.empty(months)
    balances[0] = principal
    for month in range(months):
        scheduled[month] = level_payment - note * balances[month]
        balances[month + 1] = balances[month] - scheduled[month]
    interest = coupon * balances[:-1]
    cashflows = scheduled + interest
    conservation_error = max(abs(balances[-1]), abs(scheduled.sum() - principal),
                             np.max(np.abs(balances[:-1] - balances[1:] - scheduled)))
    rows = [
        dict(month=i + 1, time=t, opening_balance=balances[i], scheduled_principal=scheduled[i],
             interest=interest[i], cashflow=cashflows[i], closing_balance=balances[i + 1])
        for i, t in enumerate(dates)
    ]
    return dates, cashflows, float(conservation_error), rows


def annuity_validation(model, run, draws, config, path_discounts, dates, cashflows, conservation_error):
    """Validate the fixed-cash-flow PV on the same independent pairs as the swaps."""
    initial = model.curve(dates)
    tenor_dates = np.unique(np.r_[0, model.maturity_grid])
    # The native account accrues geometrically between rolls. Match its
    # intra-period stub to the initial curve with a deterministic ratio that
    # equals one at all roll dates. It leaves on-grid discounting unchanged.
    log_grid_prices = np.log(model.curve(tenor_dates))
    correction = initial / np.exp(np.interp(dates, tenor_dates, log_grid_prices))
    deterministic = model.parameters.copy()
    deterministic[[0, 1, 3]] = 0.0
    _, _, zero_discounts = run.run(deterministic, draws[:2], config, record_discounts=True)
    zero_discounts = zero_discounts[0, :len(dates)] * correction
    exact = float(initial @ cashflows)
    zero_pv = float(zero_discounts @ cashflows)
    discount_error = float(np.max(np.abs(zero_discounts - initial)))
    values = path_discounts[:, :len(dates)] @ (correction * cashflows)
    estimate, se = map(float, _mean_se(values))
    error = estimate - exact
    z = error / se if se > 0 else None

    def row(test, analytic, estimate, se=None, z=None, passed=True):
        return dict(test=test, analytic=analytic, estimate=estimate, difference=estimate - analytic,
                    standard_error=se, z_score=z, status="PASS" if passed else "FLAG")

    return [
        row("D1 principal conservation", 0.0, conservation_error,
            passed=conservation_error <= ANNUITY_TOLERANCE),
        row("D2 analytic fixed-cash-flow price", exact, exact),
        row("D3 zero-volatility annuity price", exact, zero_pv,
            passed=abs(zero_pv - exact) <= ANNUITY_TOLERANCE),
        row("D4 largest zero-volatility discount error", 0.0, discount_error,
            passed=discount_error <= ANNUITY_TOLERANCE),
        row("D5 stochastic annuity price", exact, estimate, se, z,
            abs(error) <= ANNUITY_TOLERANCE or (z is not None and abs(z) <= 3)),
    ]


def quote_conversion(instruments):
    return SQRT_2PI / np.array([option.annuity * np.sqrt(option.expiry) for option in instruments])


def lmm_normal_jacobian(model):
    """Convert the normalized Black Jacobian by the exact ATM premium chain rule."""
    options = model.fit.instruments
    expiry = np.array([option.expiry for option in options])
    strike = np.array([option.strike for option in options])
    erf_argument = model.fit.normal_volatilities * np.sqrt(expiry) / (strike * SQRT_2PI)
    black_to_normal = strike * np.exp(-erfinv(erf_argument)**2)
    black_scale = np.linalg.norm([option.black_vol for option in options])
    return BASIS_POINTS * black_scale * black_to_normal[:, None] * model.jacobian


def mc_normal_jacobian(model, run, draws, config, name):
    """Differentiate MC normal vols under common shocks at the final parameters."""
    conversion = BASIS_POINTS * quote_conversion(run.instruments)
    evaluations = 0

    def repriced_normal(parameters):
        nonlocal evaluations
        payoffs, _ = run.run(parameters, draws, config)
        evaluations += 1
        if evaluations % 8 == 0:
            print(f"{name} Monte Carlo Jacobian: {evaluations}/{2 * len(parameters)} repricings", flush=True)
        return payoffs.mean(axis=0) * conversion

    started = perf_counter()
    jacobian = finite_jacobian(repriced_normal, model.parameters)
    return jacobian, evaluations, perf_counter() - started


def surface_rows(model, payoffs):
    options = model.fit.instruments
    market = BASIS_POINTS * np.array([option.quote.normal_vol for option in options])
    fitted = BASIS_POINTS * model.fit.normal_volatilities
    frozen = BASIS_POINTS * model.fit.frozen_normal_volatilities
    conversion = BASIS_POINTS * quote_conversion(options)
    average, se = _mean_se(payoffs)
    mc = average * conversion
    rows = [
        dict(label=option.quote.label, expiry_years=option.expiry, tenor_years=option.quote.tenor,
             market_normal_vol_bp=market[i], calibration_normal_vol_bp=fitted[i],
             frozen_normal_vol_bp=frozen[i], mc_normal_vol_bp=mc[i],
             mc_standard_error_bp=se[i] * conversion[i], mc_error_bp=mc[i] - market[i],
             mc_relative_error_pct=100 * (mc[i] - market[i]) / market[i])
        for i, option in enumerate(options)
    ]
    return rows, error_metrics(fitted - market), error_metrics(mc - market)


def plot_surfaces(quotes, surfaces, output, *, calibration=False):
    expiries = sorted({q.expiry for q in quotes})
    tenors = sorted({q.tenor for q in quotes})

    def matrix(observations):
        grid = np.full((len(expiries), len(tenors)), np.nan)
        for expiry, tenor, value in observations:
            grid[expiries.index(expiry), tenors.index(tenor)] = value
        return grid

    market = matrix((q.expiry, q.tenor, BASIS_POINTS * q.normal_vol) for q in quotes)
    market_norm = Normalize(np.nanmin(market), np.nanmax(market))
    value_field = "calibration_normal_vol_bp" if calibration else "mc_normal_vol_bp"
    error_field = "calibration_relative_error_pct" if calibration else "mc_relative_error_pct"
    source = "calibration" if calibration else "Monte Carlo"
    error_limit = max(1e-12, max(abs(row[error_field])
                                for rows in surfaces.values() for row in rows))
    error_norm = Normalize(-error_limit, error_limit)
    figure, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    axes[1, 0].axis("off")

    def draw(axis, values, title, norm, cmap):
        image = axis.imshow(values, cmap=cmap, norm=norm, aspect="auto")
        axis.set_title(title)
        axis.set_xticks(np.arange(len(tenors)), [f"{tenor:g}Y" for tenor in tenors])
        axis.set_yticks(np.arange(len(expiries)), [
            f"{expiry:g}Y" if expiry >= 1 else f"{12 * expiry:g}M" for expiry in expiries
        ])
        axis.set_xlabel("Swap tenor")
        axis.set_ylabel("Expiry")
        axis.set_facecolor("#e8e8e8")
        for i, j in zip(*np.where(np.isfinite(values))):
            rgba = image.cmap(image.norm(values[i, j]))
            luminance = sum(rgba[k] * weight for k, weight in enumerate((0.213, 0.715, 0.072)))
            axis.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center",
                      fontsize=7, color="black" if luminance > 0.55 else "white")
        return image

    volumes = draw(axes[0, 0], market, "Market", market_norm, "viridis")
    for i, (name, records) in enumerate(surfaces.items()):
        model_vol = matrix((r["expiry_years"], r["tenor_years"], r[value_field]) for r in records)
        error = matrix((r["expiry_years"], r["tenor_years"], r[error_field]) for r in records)
        draw(axes[i, 1], model_vol, f"{name} {source}", market_norm, "viridis")
        errors = draw(axes[i, 2], error, f"{name} relative error", error_norm, "RdBu_r")
    figure.colorbar(volumes, ax=[axes[0, 0], *axes[:, 1]], label="ATM normal volatility (bp)")
    figure.colorbar(errors, ax=axes[:, 2], label=f"({source} − market) / market (%)")
    figure.savefig(output, dpi=170)
    plt.close(figure)


def plot_singular_values(spectra, output):
    figure, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    count = min(10, max(map(len, spectra.values())))
    indices = np.arange(1, count + 1)
    for (name, values), offset in zip(spectra.items(), (-0.18, 0.18)):
        top = values[:count]
        axis.bar(indices[:len(top)] + offset, top, width=0.36, label=name)
    if all(np.all(values[:count] > 0) for values in spectra.values()):
        axis.set_yscale("log")
    axis.set(xticks=indices, xlabel="Singular value rank", ylabel="Normal-volatility bp per parameter unit")
    axis.set_title(
        "A 0.001 move along a ranked parameter direction gives about 1 bp "
        "at a bar height of 1,000.\n"
        "Surface movement is measured as the Euclidean norm across quotes.",
        fontsize=10, pad=10,
    )
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def run_experiment(config, output, *, early_stop=False, max_mc_evaluations=100):
    if min(config.calibration_pairs, config.validation_pairs) < 2:
        raise ValueError("Use at least two antithetic pairs in each sample")
    if config.calibration_pairs + config.validation_pairs > config.shock_pairs:
        raise ValueError("Calibration and validation require disjoint ranges in the shock cache")
    output.mkdir(parents=True, exist_ok=True)
    quotes = load_quotes(config.data_dir / "USDNvols.xlsx", config.valuation_date)
    normals, ids = shock_cache(config)
    begin = config.calibration_pairs
    end = begin + config.validation_pairs
    draws = normals[begin:end]
    dates, cashflows, conservation_error, schedule = annuity_schedule()
    write_csv(output / "annuity_cashflows.csv", schedule)
    surfaces, spectra, summary, reference_labels = {}, {}, [], None

    calibrators = {"LMM": calibrate_lmm, "SMM": calibrate_smm}
    for name, calibrate in calibrators.items():
        stem = name.lower().replace(" ", "_")
        uses_mc = name != "LMM"
        print(f"{name}: fitting {config.valuation_date} swaption quotes", flush=True)
        started = perf_counter()
        options = {"max_mc_evaluations": max_mc_evaluations} if uses_mc else {}
        model = calibrate(config, quotes=quotes, early_stop=early_stop, **options)
        calibration_seconds = perf_counter() - started
        labels = tuple(option.quote.label for option in model.fit.instruments)
        if reference_labels is None:
            reference_labels = labels
        elif labels != reference_labels:
            raise ValueError("Calibration models must use the same ordered quote set for the comparison")

        print(f"{name}: repricing with {len(draws):,} independent antithetic pairs", flush=True)
        validation_run = PricingRun(model, STEPS_PER_YEAR, MATURITY_CHECKS + PRE_MATURITY_CHECKS)
        started = perf_counter()
        payoffs, bonds, discounts = validation_run.run(model.parameters, draws, config, record_discounts=True)
        mc_seconds = perf_counter() - started
        bond_rows = _bond_report(model, validation_run.bond_checks, bonds, 5.0)
        write_csv(output / f"{stem}_bond_martingales.csv", bond_rows)
        annuity = annuity_validation(model, validation_run, draws, config, discounts,
                                     dates, cashflows, conservation_error)
        write_csv(output / f"{stem}_annuity.csv", annuity)
        del discounts
        if any(row["status"] == "FLAG" for row in annuity[:4]):
            raise RuntimeError(f"{name} deterministic annuity validation failed")

        rows, fit_error, mc_error = surface_rows(model, payoffs)
        surfaces[name] = rows
        write_csv(output / f"{stem}_surface.csv", rows)
        if not uses_mc:
            jacobian = lmm_normal_jacobian(model)
            jacobian_evaluations, jacobian_mc_seconds = 0, 0.0
        else:
            jacobian_run = PricingRun(model, STEPS_PER_YEAR)
            jacobian, jacobian_evaluations, jacobian_mc_seconds = mc_normal_jacobian(
                model, jacobian_run, draws, config, name,
            )
        spectra[name] = np.linalg.svd(jacobian, compute_uv=False)
        write_csv(output / f"{stem}_normal_vol_jacobian.csv", [
            {"quote": label, **dict(zip(PARAMETERS, row))}
            for label, row in zip(labels, jacobian)
        ])
        summary.append(dict(
            model=name, valuation_date=config.valuation_date, quotes=len(labels),
            calibration_rmse_bp=fit_error[0], calibration_max_abs_error_bp=fit_error[1],
            mc_rmse_bp=mc_error[0], mc_max_abs_error_bp=mc_error[1],
            calibration_seconds=calibration_seconds, calibration_evaluations=model.fit.evaluations,
            evaluation_kind=("MC objective evaluations; excludes frozen-weight seed" if uses_mc
                             else "selected-start optimizer residual evaluations"),
            calibration_mc_pairs=config.calibration_pairs if uses_mc else 0,
            mc_seconds=mc_seconds, mc_pairs=len(draws),
            first_validation_pair=int(ids[begin]), last_validation_pair=int(ids[end - 1]),
            mc_jacobian_evaluations=jacobian_evaluations, mc_jacobian_seconds=jacobian_mc_seconds,
            bond_flags=sum(row["flagged"] for row in bond_rows), annuity_status=annuity[-1]["status"],
            success=model.fit.success, early_stopped=model.fit.early_stopped, message=model.fit.message,
            excluded_quotes=", ".join(model.fit.excluded),
        ))
        write_csv(output / "summary.csv", summary)
        print(f"{name}: fit RMSE {fit_error[0]:.3f} bp, independent MC RMSE {mc_error[0]:.3f} bp", flush=True)

    write_csv(output / "jacobian_singular_values.csv", [
        {"rank": i + 1, **{name: values[i] if i < len(values) else None
                         for name, values in spectra.items()}}
        for i in range(max(map(len, spectra.values())))
    ])
    plot_surfaces(quotes, surfaces, output / "swaption_surfaces.png")
    plot_singular_values(spectra, output / "jacobian_singular_values.png")
    print(f"Saved experiment results to {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=Config.valuation_date)
    parser.add_argument("--pairs", type=int, default=25_000, help="Independent pairs in each sample.")
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--max-mc-evaluations", type=int, default=100)
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "rates_basic_experimentation")
    args = parser.parse_args()
    config = replace(Config(), valuation_date=args.date, workers=args.workers,
                     calibration_pairs=args.pairs, validation_pairs=args.pairs)
    run_experiment(config, args.output, early_stop=args.early_stop,
                   max_mc_evaluations=args.max_mc_evaluations)


if __name__ == "__main__":
    main()
