from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import numpy as np
from scipy.optimize import least_squares

from .bspline_basis import CubicBSplineBasis, LevelConstrainedSpline
from .calendars import BusinessCalendar
from .config import CurveConfig
from .convexity import ConvexityCalibrator, QuadraticHullConvexity, ConvexityCalibrationResult, bootstrap_futures_pillar_curve
from .dates import model_time
from .diagnostics import condition_diagnostics, roughness_value
from .fedfunds_frontend import FedFundsFrontendCalibrator, EffrFrontendResult
from .hybrid_curve import PiecewiseFlatForwardCurve, HybridForwardCurve
from .initialization import constant_forward_initial_z
from .market_data import MarketSnapshot
from .penalty_matrices import (roughness_matrix, logistic_weight, psd_square_root, forward_difference_matrix, terminal_slope_matrix)
from .residuals import quote_scale, normalized_residual
from .sofr_basis import SofrFrontendCurve, FundingEvent, basis_regularization_residuals
from .sofr_futures import (
    decompose_sofr_future,
    projected_remaining_sofr_rate,
    pure_forward_compounded_rate,
)
from .swap_pricer import SofrSwapPricer


@dataclass(frozen=True)
class SofrBasisCalibrationResult:
    basis_levels: np.ndarray
    event_amplitudes: np.ndarray
    frontend_curve: SofrFrontendCurve
    short_curve: PiecewiseFlatForwardCurve
    residuals: np.ndarray
    success: bool
    message: str
    cost: float


@dataclass(frozen=True)
class SplineCalibrationResult:
    curve: HybridForwardCurve
    free_parameters: np.ndarray
    coefficients: np.ndarray
    residuals: np.ndarray
    jacobian: np.ndarray
    success: bool
    message: str
    cost: float
    condition_number: float
    r2_value: float
    r3_value: float
    tail_r2_value: float
    tail_slope_value: float
    temporal_value: float


@dataclass(frozen=True)
class CalibrationResult:
    curve: HybridForwardCurve
    effr: EffrFrontendResult
    sofr_basis: SofrBasisCalibrationResult
    convexity: ConvexityCalibrationResult
    spline: SplineCalibrationResult
    diagnostics: dict


class HybridCurveCalibrator:
    """Staged implementation of the appendix methodology.

    Version 1 sequence:
        1) EFFR FOMC steps from Fed Funds futures.
        2) Front SOFR/EFFR basis for a trial convexity sigma.
        3) Convexity sigma from the futures/swap overlap.
        4) Refit front basis with sigma fixed.
        5) Final regularized spline fit beyond 2Y.
    """

    def __init__(
        self,
        config: CurveConfig | None = None,
        sofr_calendar: BusinessCalendar | None = None,
    ):
        self.config = config or CurveConfig()
        self.sofr_calendar = sofr_calendar or BusinessCalendar()

    def frontend_end_date(self, valuation_date: date) -> date:
        # model_time is ACT/365F, so construct a date whose model time matches
        # the configured spline join exactly, including across leap years.
        days = int(round(365.0 * self.config.frontend_end_years))
        return valuation_date + timedelta(days=days)

    def calibrate_effr(self, snapshot: MarketSnapshot) -> EffrFrontendResult:
        horizon = self.frontend_end_date(snapshot.valuation_date)
        cal = FedFundsFrontendCalibrator(snapshot.valuation_date, self.config.lambda_effr_weak)
        futures = tuple(f for f in snapshot.fed_funds_futures if f.end_date <= horizon and f.end_date > snapshot.valuation_date)
        return cal.calibrate(
            futures,
            snapshot.fomc_effective_dates,
            horizon,
            dict(snapshot.realized_effr),
        )

    def _funding_events(self, snapshot: MarketSnapshot, amplitudes: np.ndarray) -> tuple[FundingEvent, ...]:
        return tuple(
            FundingEvent(w.start, w.end, float(a), w.name)
            for w, a in zip(snapshot.funding_event_windows, amplitudes)
        )

    def _build_short_curve(
        self,
        snapshot: MarketSnapshot,
        effr: EffrFrontendResult,
        basis_levels: np.ndarray,
        event_amplitudes: np.ndarray,
    ) -> tuple[SofrFrontendCurve, PiecewiseFlatForwardCurve]:
        events = self._funding_events(snapshot, event_amplitudes)
        front = SofrFrontendCurve(effr.curve, np.asarray(basis_levels, dtype=float), events)
        start = snapshot.valuation_date
        end = self.frontend_end_date(start)
        dates = {d for d in effr.curve.edges if start <= d <= end}
        for ev in events:
            if start < ev.start < end:
                dates.add(ev.start)
            if start < ev.end < end:
                dates.add(ev.end)
        ordered = sorted(dates)
        if ordered[0] != start:
            ordered.insert(0, start)
        if ordered[-1] != end:
            ordered.append(end)
        times = np.array([model_time(start, d) for d in ordered], dtype=float)
        rates = np.array([front.rate(d) for d in ordered[:-1]], dtype=float)
        return front, PiecewiseFlatForwardCurve(times, rates)

    def calibrate_front_basis(
        self,
        snapshot: MarketSnapshot,
        effr: EffrFrontendResult,
        convexity_sigma: float,
        initial_basis: np.ndarray | None = None,
    ) -> SofrBasisCalibrationResult:
        n_basis = len(effr.curve.levels)
        n_events = len(snapshot.funding_event_windows)
        front_end = self.frontend_end_date(snapshot.valuation_date)
        futures = [f for f in snapshot.sofr_futures if f.reference_end <= front_end]
        if not futures:
            # No front SOFR futures: use regularization/prior only.
            basis = np.full(n_basis, self.config.long_run_sofr_effr_basis)
            if snapshot.overnight_sofr is not None:
                basis[0] = snapshot.overnight_sofr - effr.curve.rate(snapshot.valuation_date)
            amps = np.zeros(n_events)
            front, short = self._build_short_curve(snapshot, effr, basis, amps)
            return SofrBasisCalibrationResult(
                basis, amps, front, short, np.zeros(0), True,
                "No SOFR futures inside 2Y; used basis prior", 0.0,
            )

        x0 = np.concatenate([
            np.asarray(initial_basis if initial_basis is not None else np.full(n_basis, self.config.long_run_sofr_effr_basis), dtype=float),
            np.zeros(n_events),
        ])

        conv = QuadraticHullConvexity(convexity_sigma)

        def residual(x):
            basis = x[:n_basis]
            amps = x[n_basis:]
            _, short = self._build_short_curve(snapshot, effr, basis, amps)
            r = []
            if snapshot.overnight_sofr is not None:
                spot_model = front_rate = effr.curve.rate(snapshot.valuation_date) + basis[0]
                if n_events:
                    spot_model = front_rate + sum(
                        amp for amp, window in zip(amps, snapshot.funding_event_windows)
                        if window.start <= snapshot.valuation_date < window.end
                    )
                r.append((spot_model - snapshot.overnight_sofr) / self.config.quote_scale_overnight)
            for fut in futures:
                split = decompose_sofr_future(
                    fut, snapshot.valuation_date, self.sofr_calendar, dict(snapshot.realized_sofr)
                )
                if split.remaining_days <= 0:
                    continue
                t1 = max(0.0, model_time(snapshot.valuation_date, split.projected_start))
                t2 = max(0.0, model_time(snapshot.valuation_date, split.reference_end))
                target = float(conv.forward_from_futures(split.implied_remaining_futures_rate, t1, t2))
                model = projected_remaining_sofr_rate(split, snapshot.valuation_date, short)
                scale = quote_scale(fut.bid, fut.ask, self.config.quote_scale_sofr_futures)
                r.append(normalized_residual(model, target, scale, fut.liquidity_weight))
            r.extend(basis_regularization_residuals(
                basis,
                self.config.long_run_sofr_effr_basis,
                self.config.lambda_basis_smooth,
                self.config.lambda_basis_terminal,
            ))
            if n_events:
                r.extend(np.sqrt(self.config.lambda_funding_events) * amps)
            return np.asarray(r, dtype=float)

        sol = least_squares(
            residual, x0,
            xtol=self.config.solver.xtol,
            ftol=self.config.solver.ftol,
            gtol=self.config.solver.gtol,
            max_nfev=self.config.solver.max_nfev,
            x_scale=self.config.solver.x_scale,
            verbose=self.config.solver.verbose,
        )
        basis = sol.x[:n_basis]
        amps = sol.x[n_basis:]
        front, short = self._build_short_curve(snapshot, effr, basis, amps)
        return SofrBasisCalibrationResult(
            basis_levels=basis,
            event_amplitudes=amps,
            frontend_curve=front,
            short_curve=short,
            residuals=residual(sol.x),
            success=bool(sol.success),
            message=str(sol.message),
            cost=float(sol.cost),
        )

    def _make_spline_components(self):
        basis = CubicBSplineBasis(
            self.config.frontend_end_years,
            self.config.spline_end_years,
            self.config.spline_knot_spacing_years,
        )
        param = LevelConstrainedSpline(basis)
        w2 = lambda x: 1.0 - logistic_weight(x, self.config.parabolic_ramp_center, self.config.parabolic_ramp_steepness)
        w3 = lambda x: logistic_weight(x, self.config.parabolic_ramp_center, self.config.parabolic_ramp_steepness)
        wt = lambda x: logistic_weight(x, self.config.tail_ramp_center, self.config.tail_ramp_steepness)
        R2 = roughness_matrix(basis, 2, basis.start, basis.end, w2)
        R3 = roughness_matrix(basis, 3, basis.start, basis.end, w3)
        # Legacy tail-curvature matrix.  V2 uses RTailSlope below.
        RT = roughness_matrix(basis, 2, basis.start, basis.end, wt)

        time_start = max(basis.start, self.config.time_penalty_start_years)
        time_w = lambda x: logistic_weight(
            x, self.config.time_penalty_ramp_center, self.config.time_penalty_ramp_steepness
        )
        RTime = forward_difference_matrix(basis, time_start, basis.end, time_w)

        tail_start = min(max(self.config.tail_slope_start_years, basis.start), basis.end)
        if tail_start < basis.end - 1e-12:
            RTailSlope = terminal_slope_matrix(
                basis, tail_start, basis.end, power=self.config.tail_slope_power
            )
        else:
            RTailSlope = np.zeros((basis.n_basis, basis.n_basis), dtype=float)
        return basis, param, R2, R3, RT, RTime, RTailSlope

    def _fit_spline(
        self,
        snapshot: MarketSnapshot,
        short_curve: PiecewiseFlatForwardCurve,
        convexity_sigma: float,
        futures,
        swaps,
        initial_z: np.ndarray | None = None,
        previous_coefficients: np.ndarray | None = None,
    ) -> SplineCalibrationResult:
        basis, param, R2, R3, RT, RTime, RTailSlope = self._make_spline_components()
        join = short_curve.join_rate
        z0 = constant_forward_initial_z(param, join) if initial_z is None else np.asarray(initial_z, dtype=float)
        conv = QuadraticHullConvexity(convexity_sigma)
        pricer = SofrSwapPricer(snapshot.valuation_date)

        L2 = psd_square_root(R2)
        L3 = psd_square_root(R3)
        LT = psd_square_root(RT)
        LTime = psd_square_root(RTime)
        LTailSlope = psd_square_root(RTailSlope)
        N = param.N
        p = param.p
        b1_join = np.asarray(basis.derivative(basis.start, 1), dtype=float).reshape(-1)

        futures = list(futures)
        swaps = list(swaps)
        prev_c = None
        if previous_coefficients is not None:
            candidate = np.asarray(previous_coefficients, dtype=float).reshape(-1)
            if candidate.shape == (basis.n_basis,):
                prev_c = candidate

        def make_curve(z):
            c = param.coefficients(join, z)
            return HybridForwardCurve(short_curve, basis, c), c

        def residual(z):
            curve, c = make_curve(z)
            rr = []
            for fut in futures:
                t1 = model_time(snapshot.valuation_date, fut.reference_start)
                t2 = model_time(snapshot.valuation_date, fut.reference_end)
                if t2 <= self.config.frontend_end_years + 1e-12:
                    continue
                target = float(conv.forward_from_futures(fut.futures_rate, max(t1, 0.0), max(t2, 0.0)))
                model = pure_forward_compounded_rate(fut, snapshot.valuation_date, curve)
                scale = quote_scale(fut.bid, fut.ask, self.config.quote_scale_sofr_futures)
                rr.append(normalized_residual(model, target, scale, fut.liquidity_weight))
            for swap in swaps:
                model = pricer.par_rate(curve, swap)
                scale = quote_scale(swap.bid, swap.ask, self.config.quote_scale_swaps)
                rr.append(normalized_residual(model, swap.fixed_rate, scale, swap.weight))

            if self.config.lambda_fpp_2_10 > 0:
                rr.extend(np.sqrt(self.config.lambda_fpp_2_10) * (L2 @ c))
            if self.config.lambda_fppp_10_plus > 0:
                rr.extend(np.sqrt(self.config.lambda_fppp_10_plus) * (L3 @ c))
            if self.config.lambda_tail_fpp > 0:
                rr.extend(np.sqrt(self.config.lambda_tail_fpp) * (LT @ c))
            if self.config.lambda_tail_slope > 0:
                rr.extend(np.sqrt(self.config.lambda_tail_slope) * (LTailSlope @ c))
            if prev_c is not None and self.config.lambda_time_level > 0:
                rr.extend(np.sqrt(self.config.lambda_time_level) * (LTime @ (c - prev_c)))
            if self.config.lambda_join_slope > 0:
                rr.append(np.sqrt(self.config.lambda_join_slope) * float(b1_join @ c))
            return np.asarray(rr, dtype=float)

        def jac(z):
            curve, c = make_curve(z)
            rows = []
            for fut in futures:
                t1 = model_time(snapshot.valuation_date, fut.reference_start)
                t2 = model_time(snapshot.valuation_date, fut.reference_end)
                if t2 <= self.config.frontend_end_years + 1e-12:
                    continue
                P1 = curve.discount(t1)
                P2 = curve.discount(t2)
                dP1 = curve.spline_discount_jacobian(t1)
                dP2 = curve.spline_discount_jacobian(t2)
                D = (fut.reference_end - fut.reference_start).days
                dRdc = (360.0 / D) * (dP1 / P2 - (P1 / (P2 * P2)) * dP2)
                scale = quote_scale(fut.bid, fut.ask, self.config.quote_scale_sofr_futures)
                rows.append(np.sqrt(max(fut.liquidity_weight, 0.0)) * (dRdc @ N) / scale)
            for swap in swaps:
                dSdc = pricer.par_rate_spline_jacobian(curve, swap)
                scale = quote_scale(swap.bid, swap.ask, self.config.quote_scale_swaps)
                rows.append(np.sqrt(max(swap.weight, 0.0)) * (dSdc @ N) / scale)

            if self.config.lambda_fpp_2_10 > 0:
                rows.extend(np.sqrt(self.config.lambda_fpp_2_10) * (L2 @ N))
            if self.config.lambda_fppp_10_plus > 0:
                rows.extend(np.sqrt(self.config.lambda_fppp_10_plus) * (L3 @ N))
            if self.config.lambda_tail_fpp > 0:
                rows.extend(np.sqrt(self.config.lambda_tail_fpp) * (LT @ N))
            if self.config.lambda_tail_slope > 0:
                rows.extend(np.sqrt(self.config.lambda_tail_slope) * (LTailSlope @ N))
            if prev_c is not None and self.config.lambda_time_level > 0:
                rows.extend(np.sqrt(self.config.lambda_time_level) * (LTime @ N))
            if self.config.lambda_join_slope > 0:
                rows.append(np.sqrt(self.config.lambda_join_slope) * (b1_join @ N))
            return np.asarray(rows, dtype=float)

        sol = least_squares(
            residual, z0, jac=jac,
            xtol=self.config.solver.xtol,
            ftol=self.config.solver.ftol,
            gtol=self.config.solver.gtol,
            max_nfev=self.config.solver.max_nfev,
            x_scale=self.config.solver.x_scale,
            verbose=self.config.solver.verbose,
        )
        curve, c = make_curve(sol.x)
        J = jac(sol.x)
        cond = condition_diagnostics(J)
        return SplineCalibrationResult(
            curve=curve,
            free_parameters=np.asarray(sol.x),
            coefficients=c,
            residuals=residual(sol.x),
            jacobian=J,
            success=bool(sol.success),
            message=str(sol.message),
            cost=float(sol.cost),
            condition_number=cond.condition_number,
            r2_value=roughness_value(R2, c),
            r3_value=roughness_value(R3, c),
            tail_r2_value=roughness_value(RT, c),
            tail_slope_value=roughness_value(RTailSlope, c),
            temporal_value=(
                0.0 if prev_c is None else roughness_value(RTime, c - prev_c)
            ),
        )

    def calibrate_convexity(
        self,
        snapshot: MarketSnapshot,
        effr: EffrFrontendResult,
    ) -> ConvexityCalibrationResult:
        overlap_swaps = [
            s for s in snapshot.sofr_swaps
            if self.config.convexity_overlap_min_years - 1e-8
            <= model_time(snapshot.valuation_date, s.maturity_date)
            <= self.config.convexity_overlap_max_years + 1e-8
        ]
        temp_futures = [
            f for f in snapshot.sofr_futures
            if model_time(snapshot.valuation_date, f.reference_end) > self.config.frontend_end_years
            and model_time(snapshot.valuation_date, f.reference_end) <= self.config.convexity_overlap_max_years + 0.75
            and f.liquidity_weight > 0
        ]
        if len(overlap_swaps) < 2 or len(temp_futures) < 2:
            return ConvexityCalibrationResult(
                sigma=self.config.convexity_sigma_initial,
                objective=float("nan"),
                success=False,
                message="Insufficient futures/swap overlap; used configured convexity sigma",
            )

        pricer = SofrSwapPricer(snapshot.valuation_date)
        cache: dict[float, np.ndarray] = {}

        def overlap_residuals(sigma: float) -> np.ndarray:
            # Rounded key avoids duplicate expensive fits from optimizer probes.
            key = round(float(sigma), 10)
            if key in cache:
                return cache[key]
            front = self.calibrate_front_basis(snapshot, effr, sigma)
            temp_curve = bootstrap_futures_pillar_curve(
                front.short_curve, temp_futures, snapshot.valuation_date, sigma, model_time
            )
            r = np.array([pricer.par_rate(temp_curve, s) - s.fixed_rate for s in overlap_swaps])
            cache[key] = r
            return r

        weights = np.array([s.weight for s in overlap_swaps], dtype=float)
        cal = ConvexityCalibrator(self.config.convexity_sigma_min, self.config.convexity_sigma_max)
        return cal.calibrate(overlap_residuals, weights)

    def calibrate(self, snapshot: MarketSnapshot, previous_state=None) -> CalibrationResult:
        effr = self.calibrate_effr(snapshot)
        convexity = self.calibrate_convexity(snapshot, effr)
        prev_basis = None
        if previous_state is not None:
            try:
                prev_basis = np.asarray(previous_state.sofr_effr_basis_levels, dtype=float)
                if len(prev_basis) != len(effr.curve.levels):
                    prev_basis = None
            except Exception:
                prev_basis = None
        basis = self.calibrate_front_basis(snapshot, effr, convexity.sigma, initial_basis=prev_basis)

        futures = [
            f for f in snapshot.sofr_futures
            if model_time(snapshot.valuation_date, f.reference_end) > self.config.frontend_end_years
            and model_time(snapshot.valuation_date, f.reference_end) <= self.config.spline_end_years
            and f.liquidity_weight > 0
        ]
        swaps = [s for s in snapshot.sofr_swaps if model_time(snapshot.valuation_date, s.maturity_date) <= self.config.spline_end_years]
        if self.config.exclude_overlap_swaps_final and convexity.success:
            swaps = [
                s for s in swaps
                if not (
                    self.config.convexity_overlap_min_years - 1e-8
                    <= model_time(snapshot.valuation_date, s.maturity_date)
                    <= self.config.convexity_overlap_max_years + 1e-8
                )
            ]
        initial_z = None
        if previous_state is not None:
            try:
                prev_c = np.asarray(previous_state.spline_coefficients, dtype=float)
                _, tmp_param, _, _, _, _, _ = self._make_spline_components()
                if len(prev_c) == tmp_param.basis.n_basis:
                    initial_z = tmp_param.N.T @ (prev_c - tmp_param.p * basis.short_curve.join_rate)
            except Exception:
                initial_z = None
        previous_coefficients = None
        if previous_state is not None:
            try:
                previous_coefficients = np.asarray(previous_state.spline_coefficients, dtype=float)
            except Exception:
                previous_coefficients = None
        spline = self._fit_spline(
            snapshot, basis.short_curve, convexity.sigma, futures, swaps,
            initial_z=initial_z, previous_coefficients=previous_coefficients,
        )

        diagnostics = {
            "effr_rank": effr.rank,
            "effr_condition_number": effr.condition_number,
            "convexity_sigma": convexity.sigma,
            "basis_cost": basis.cost,
            "spline_cost": spline.cost,
            "spline_condition_number": spline.condition_number,
            "r2_roughness": spline.r2_value,
            "r3_roughness": spline.r3_value,
            "tail_r2_roughness": spline.tail_r2_value,
            "tail_slope_penalty_unscaled": spline.tail_slope_value,
            "temporal_penalty_unscaled": spline.temporal_value,
            "join_level_error": float(spline.curve.forward(self.config.frontend_end_years) - basis.short_curve.join_rate),
            "join_right_slope": float(spline.curve.spline_basis.derivative(self.config.frontend_end_years, 1) @ spline.coefficients),
        }
        return CalibrationResult(
            curve=spline.curve,
            effr=effr,
            sofr_basis=basis,
            convexity=convexity,
            spline=spline,
            diagnostics=diagnostics,
        )
