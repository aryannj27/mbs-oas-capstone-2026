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
from .penalty_matrices import (
    u_shaped_convexity_penalties, build_step_roughness_matrix,
    build_step_third_derivative_roughness_matrix, terminal_slope_matrix,
    movement_factor_projection, psd_square_root,
)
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
    factor_coherence_value: float
    movement_factor_coefficients: np.ndarray | None
    solver_name: str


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
        # Exact Treasury-production long-end basis and penalty construction.
        basis = CubicBSplineBasis(
            self.config.frontend_end_years,
            self.config.spline_end_years,
            self.config.spline_knot_spacing_years,
        )
        param = LevelConstrainedSpline(basis)
        lambda2, lambda3 = u_shaped_convexity_penalties(
            lambda2_floor=self.config.lambda2_floor,
            lambda2_belly=self.config.lambda2_belly,
            lambda2_front_midpoint=self.config.lambda2_front_midpoint,
            lambda2_front_steepness=self.config.lambda2_front_steepness,
            lambda2_release_midpoint=self.config.lambda2_release_midpoint,
            lambda2_release_steepness=self.config.lambda2_release_steepness,
            lambda2_tail=self.config.lambda2_tail,
            lambda2_tail_midpoint=self.config.lambda2_tail_midpoint,
            lambda2_tail_steepness=self.config.lambda2_tail_steepness,
            lambda3_short=self.config.lambda3_short,
            lambda3_long=self.config.lambda3_long,
            lambda3_midpoint=self.config.lambda3_midpoint,
            lambda3_steepness=self.config.lambda3_steepness,
            t_min=basis.start, t_max=basis.end, spacing=basis.knot_spacing,
        )
        R2 = build_step_roughness_matrix(basis, lambda2)
        R3 = build_step_third_derivative_roughness_matrix(basis, lambda3)
        RTail = terminal_slope_matrix(
            basis,
            start=self.config.tail_slope_start_years,
            end=self.config.tail_slope_end_years,
            power=self.config.tail_slope_power,
            strength=self.config.tail_slope_strength,
        )
        R = R2 + R3 + RTail
        K, score = movement_factor_projection(
            basis, tau=self.config.movement_factor_tau,
            strength=self.config.movement_factor_strength,
        )
        return basis, param, lambda2, lambda3, R2, R3, RTail, R, K, score

    @staticmethod
    def _fnz_solve(residual, jacobian, z0, *, max_iter=80, step_tol=1e-11,
                   objective_tol=1e-11, gradient_tol=1e-11,
                   backtracking_factor=0.5, min_step_scale=1e-6):
        """Treasury-style penalized Gauss-Newton/FNZ recursion in z-space.

        The SOFR join is a linear coefficient constraint, so the same FNZ logic
        applies after transforming the full coefficient vector to free z
        parameters.  Residual and Jacobian include market and all penalty rows.
        """
        z=np.asarray(z0,dtype=float).copy(); history=[]; nfev=0; njev=0
        r=np.asarray(residual(z),dtype=float); J=np.asarray(jacobian(z),dtype=float); nfev+=1; njev+=1
        obj=float(r@r); success=False; message='Maximum FNZ iterations reached.'
        eps=np.finfo(float).eps
        for it in range(1,max_iter+1):
            g=J.T@r; ginf=float(np.linalg.norm(g,np.inf))
            if ginf <= gradient_tol:
                success=True; message='FNZ converged: gradient tolerance satisfied.'; break
            A=J.T@J
            try:
                dz=np.linalg.solve(A,-g); linear='solve'
            except np.linalg.LinAlgError:
                dz=np.linalg.lstsq(A,-g,rcond=None)[0]; linear='lstsq'
            raw=float(np.linalg.norm(dz,np.inf)); zscale=max(1.0,float(np.linalg.norm(z,np.inf))); oscale=max(1.0,abs(obj))
            pred=max(0.0,float(-g@dz))
            if raw <= step_tol*zscale:
                success=True; message='FNZ converged: coefficient fixed-point tolerance satisfied.'; break
            if pred <= objective_tol*oscale:
                success=True; message='FNZ converged: Gauss-Newton model decrement tolerance satisfied.'; break
            scale=1.0; accept_tol=max(objective_tol*oscale,100.0*eps*oscale)
            zc=z+dz; rc=np.asarray(residual(zc),dtype=float); nfev+=1; objc=float(rc@rc)
            while objc > obj+accept_tol and scale*backtracking_factor >= min_step_scale:
                scale*=backtracking_factor; zc=z+scale*dz; rc=np.asarray(residual(zc),dtype=float); nfev+=1; objc=float(rc@rc)
            history.append({'iteration':it,'objective':obj,'gradient_inf':ginf,'raw_step_inf':raw,'step_scale':scale,'predicted_decrease':pred,'linear_solver':linear})
            if objc > obj+accept_tol:
                message='FNZ line search failed.'; break
            z=zc; r=rc; J=np.asarray(jacobian(z),dtype=float); njev+=1; obj=objc
        return z,success,message,obj,history,nfev,njev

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
        basis, param, lambda2, lambda3, R2, R3, RTail, R, K, score_matrix = self._make_spline_components()
        join = short_curve.join_rate
        z0 = constant_forward_initial_z(param, join) if initial_z is None else np.asarray(initial_z, dtype=float)
        conv = QuadraticHullConvexity(convexity_sigma)
        pricer = SofrSwapPricer(snapshot.valuation_date)

        L = psd_square_root(R)
        L2 = psd_square_root(R2)
        L3 = psd_square_root(R3)
        LTail = psd_square_root(RTail)
        LFactor = psd_square_root(K)
        N = param.N
        b1_join = np.asarray(basis.derivative(basis.start, 1), dtype=float).reshape(-1)

        futures=list(futures); swaps=list(swaps)
        prev_c=None
        if previous_coefficients is not None:
            candidate=np.asarray(previous_coefficients,dtype=float).reshape(-1)
            if candidate.shape==(basis.n_basis,): prev_c=candidate

        def make_curve(z):
            c=param.coefficients(join,z)
            return HybridForwardCurve(short_curve,basis,c),c

        def residual(z):
            curve,c=make_curve(z); rr=[]
            for fut in futures:
                t1=model_time(snapshot.valuation_date,fut.reference_start); t2=model_time(snapshot.valuation_date,fut.reference_end)
                if t2 <= self.config.frontend_end_years+1e-12: continue
                target=float(conv.forward_from_futures(fut.futures_rate,max(t1,0.0),max(t2,0.0)))
                model=pure_forward_compounded_rate(fut,snapshot.valuation_date,curve)
                scale=quote_scale(fut.bid,fut.ask,self.config.quote_scale_sofr_futures)
                rr.append(normalized_residual(model,target,scale,fut.liquidity_weight))
            for swap in swaps:
                model=pricer.par_rate(curve,swap); scale=quote_scale(swap.bid,swap.ask,self.config.quote_scale_swaps)
                rr.append(normalized_residual(model,swap.fixed_rate,scale,swap.weight))
            # Treasury static roughness: beta'R beta.
            rr.extend(L@c)
            # Treasury temporal roughness uses the SAME R on beta-beta_prev.
            if prev_c is not None:
                d=c-prev_c; rr.extend(L@d)
                # Treasury three-factor economic movement-coherence penalty.
                if self.config.movement_factor_strength>0: rr.extend(LFactor@d)
            if self.config.lambda_join_slope>0:
                rr.append(np.sqrt(self.config.lambda_join_slope)*float(b1_join@c))
            return np.asarray(rr,dtype=float)

        def jac(z):
            curve,c=make_curve(z); rows=[]
            for fut in futures:
                t1=model_time(snapshot.valuation_date,fut.reference_start); t2=model_time(snapshot.valuation_date,fut.reference_end)
                if t2 <= self.config.frontend_end_years+1e-12: continue
                P1=curve.discount(t1); P2=curve.discount(t2); dP1=curve.spline_discount_jacobian(t1); dP2=curve.spline_discount_jacobian(t2)
                D=(fut.reference_end-fut.reference_start).days
                dRdc=(360.0/D)*(dP1/P2-(P1/(P2*P2))*dP2)
                scale=quote_scale(fut.bid,fut.ask,self.config.quote_scale_sofr_futures)
                rows.append(np.sqrt(max(fut.liquidity_weight,0.0))*(dRdc@N)/scale)
            for swap in swaps:
                dSdc=pricer.par_rate_spline_jacobian(curve,swap); scale=quote_scale(swap.bid,swap.ask,self.config.quote_scale_swaps)
                rows.append(np.sqrt(max(swap.weight,0.0))*(dSdc@N)/scale)
            rows.extend(L@N)
            if prev_c is not None:
                rows.extend(L@N)
                if self.config.movement_factor_strength>0: rows.extend(LFactor@N)
            if self.config.lambda_join_slope>0:
                rows.append(np.sqrt(self.config.lambda_join_slope)*(b1_join@N))
            return np.asarray(rows,dtype=float)

        z,ok,msg,obj,history,_,_=self._fnz_solve(residual,jac,z0)
        solver_name='fnz'
        if not ok:
            sol=least_squares(residual,z,jac=jac,xtol=self.config.solver.xtol,ftol=self.config.solver.ftol,gtol=self.config.solver.gtol,max_nfev=self.config.solver.max_nfev,x_scale=self.config.solver.x_scale,verbose=self.config.solver.verbose)
            z=np.asarray(sol.x); ok=bool(sol.success); msg='FNZ fallback -> '+str(sol.message); obj=2.0*float(sol.cost); solver_name='trust-region'
        curve,c=make_curve(z); J=jac(z); cond=condition_diagnostics(J)
        d=None if prev_c is None else c-prev_c
        temporal=0.0 if d is None else float((L@d)@(L@d))
        factor=0.0 if d is None else float((LFactor@d)@(LFactor@d))
        movement=None if d is None else score_matrix@d
        return SplineCalibrationResult(
            curve=curve,free_parameters=np.asarray(z),coefficients=c,residuals=residual(z),jacobian=J,
            success=ok,message=msg,cost=0.5*obj,condition_number=cond.condition_number,
            r2_value=float((L2@c)@(L2@c)),r3_value=float((L3@c)@(L3@c)),
            tail_r2_value=0.0,tail_slope_value=float((LTail@c)@(LTail@c)),
            temporal_value=temporal,factor_coherence_value=factor,
            movement_factor_coefficients=None if movement is None else np.asarray(movement,dtype=float),
            solver_name=solver_name,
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
            and model_time(snapshot.valuation_date, f.reference_end) <= self.config.spline_end_years + self.config.pricing_extension_years
            and f.liquidity_weight > 0
        ]
        swaps = [s for s in snapshot.sofr_swaps if model_time(snapshot.valuation_date, s.maturity_date) <= self.config.spline_end_years + self.config.pricing_extension_years]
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
                _, tmp_param, *_ = self._make_spline_components()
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
            "temporal_penalty": spline.temporal_value,
            "factor_coherence_penalty": spline.factor_coherence_value,
            "movement_factor_level": (None if spline.movement_factor_coefficients is None else float(spline.movement_factor_coefficients[0])),
            "movement_factor_exp": (None if spline.movement_factor_coefficients is None else float(spline.movement_factor_coefficients[1])),
            "movement_factor_slope_exp": (None if spline.movement_factor_coefficients is None else float(spline.movement_factor_coefficients[2])),
            "spline_solver": spline.solver_name,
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
