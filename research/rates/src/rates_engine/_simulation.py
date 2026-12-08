"""Private compiled pricing inputs shared by calibration and validation."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _kernels
from .config import FACTORS, STEPS_PER_YEAR, TERMINAL
from .curve import AnnualCurve
from .model import LMM, LMM_GRID, SMM, SMM_GRID, state_volatility


def _indices(grid, dates):
    dates = np.asarray(dates)
    indices = np.searchsorted(grid, dates - 1e-10)
    if np.any(indices == len(grid)) or not np.allclose(grid[indices], dates, atol=1e-10, rtol=0):
        raise ValueError("Observation or bond maturity must lie on the corresponding grid")
    return indices.astype(np.intp)


class PricingRun:
    """One discounted payoff per swaption and bond observations per pair."""

    rolling_plan = None

    def __init__(self, model, steps_per_year, checks=()):
        self.model = model
        self.instruments = model.fit.instruments
        grid = model.maturity_grid
        self.dt = 1 / steps_per_year
        self.expiries = np.unique([item.expiry for item in self.instruments] + [t for t, _ in checks])
        # Each observation already includes the maturity and 50Y bond checks.
        checks = tuple((t, maturity) for t, maturity in checks if maturity not in (t, TERMINAL))
        self.steps = round(self.expiries[-1] * steps_per_year)
        times = np.arange(self.steps + 1) * self.dt
        self.expiry_steps = np.full(self.steps, -1, dtype=np.intp)
        self.expiry_steps[_indices(times, self.expiries) - 1] = np.arange(len(self.expiries))
        self.expiry_nodes = _indices(grid, self.expiries)
        self.quote_expiries = _indices(self.expiries, [item.expiry for item in self.instruments])
        starts = grid[:-1]
        self.first = np.searchsorted(starts, times[:-1] + 1e-10, side="right")
        self.bond_checks = tuple((t, maturity) for t in self.expiries
                                 for maturity in (t, TERMINAL)) + tuple(checks)
        self.check_expiries = _indices(self.expiries, [t for t, _ in checks])
        self.check_nodes = _indices(grid, [maturity for _, maturity in checks])
        self.strikes = np.array([item.strike for item in self.instruments])
        self.coupon_dates = np.concatenate([item.dates for item in self.instruments])
        self.accruals = np.concatenate([item.accruals for item in self.instruments])
        self.offsets = np.array(np.r_[0, np.cumsum([len(item.dates) for item in self.instruments])], dtype=np.intp)
        self.ends = np.array([item.end for item in self.instruments])
        if isinstance(model, SMM):
            self.annual = AnnualCurve(model.curve, starts)
            self._prepare_smm(times[:-1])
        else:
            self.periods = self.first - 1
            self.coupon_nodes = _indices(grid, self.coupon_dates)
            self.end_nodes = _indices(grid, self.ends)
        self.times = times[:-1]

    def _prepare_smm(self, times):
        grid = self.model.maturity_grid
        lower = np.maximum(self.first - 1, 0)
        self.resets = ((self.first > 0) & np.isclose(times, grid[lower], atol=1e-10, rtol=0)).astype(np.intp)
        self.spans = np.diff(grid)[lower]
        self.coupon_map = self.annual.mapping(self.coupon_dates)
        self.end_map = self.annual.mapping(self.ends)
        distinct, offsets, lookup = [], [0], {}
        for expiry in self.expiries:
            dates = {float(date) for item in self.instruments if item.expiry == expiry
                     for date in item.dates}
            for maturity in sorted(dates):
                lookup[(expiry, maturity)] = len(distinct)
                distinct.append(maturity)
            offsets.append(len(distinct))
        coupon_ids = [lookup[(item.expiry, date)] for item in self.instruments for date in item.dates]
        end_ids = [lookup[(item.expiry, item.end)] for item in self.instruments]
        self.bond_plan = (np.array(offsets, dtype=np.intp), *self.annual.mapping(distinct),
                          np.array(coupon_ids, dtype=np.intp), np.array(end_ids, dtype=np.intp))
        self.initial_short = -np.log(self.model.curve(grid[0])) / grid[0]

    def _kernel(self, normals, sigma, variances, record_discounts, record_swap_rates, antithetic):
        observations = {} if self.rolling_plan is None else {"rolling_plan": self.rolling_plan}
        if not antithetic:
            observations["antithetic"] = False
        if isinstance(self.model, SMM):
            return _kernels.simulate_native(
                self.model.initial_rates, sigma, normals, self.first, self.resets, self.spans,
                self.expiry_steps, self.expiry_nodes, self.quote_expiries, self.offsets,
                *self.coupon_map, self.accruals, *self.end_map, self.strikes,
                *self.annual.stub_map, self.annual.stub_accruals, self.initial_short, self.dt,
                len(self.expiries), self.check_expiries, self.check_nodes, self.bond_plan, variances,
                record_discounts=record_discounts, record_swap_rates=record_swap_rates,
                **observations,
            )
        return _kernels.simulate_lmm_three(
            self.model.initial_rates, sigma, variances, normals, self.first, self.periods,
            self.expiry_steps, self.expiry_nodes, self.quote_expiries, self.offsets,
            self.coupon_nodes, self.accruals, self.end_nodes, self.strikes, 0.25, self.dt,
            len(self.expiries), self.check_expiries, self.check_nodes,
            record_discounts=record_discounts, record_swap_rates=record_swap_rates,
            **observations,
        )

    def run(self, parameters, normals, config, *, record_discounts=False, record_swap_rates=False, antithetic=True):
        """Optionally append swap rates and expiry discounts for each simulated path."""
        sigma = state_volatility(self.model.maturity_grid[:-1], self.model.historical_loadings,
                                 parameters, self.times)
        variances = np.ascontiguousarray(np.sum(sigma * sigma, axis=2))
        normals = np.asarray(normals)
        if (normals.ndim != 3 or normals.shape[0] < 2 or normals.shape[1] < self.steps
                or normals.shape[2] != FACTORS or min(config.workers, config.batch_pairs) < 1):
            raise ValueError("Expected at least two full innovation draws and positive worker settings")

        def evaluate(begin):
            draws = np.ascontiguousarray(normals[begin:begin + config.batch_pairs, :self.steps])
            if not np.all(np.isfinite(draws)):
                raise ValueError("Nonfinite Gaussian innovations")
            return self._kernel(draws, sigma, variances, record_discounts, record_swap_rates, antithetic)

        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            columns = zip(*pool.map(evaluate, range(0, len(normals), config.batch_pairs)))
        return tuple(np.concatenate(parts) for parts in columns)


class RollingSwapRun(PricingRun):
    """Observe pathwise monthly spot accounts and rolling annual-pay swaps."""

    def __init__(self, model, months, *, tenor_years=10):
        grid = np.asarray(model.maturity_grid)
        if isinstance(model, LMM):
            expected_grid = LMM_GRID
        elif isinstance(model, SMM):
            expected_grid = SMM_GRID
        else:
            raise TypeError("A capstone LMM or SMM model is required")
        if not np.array_equal(grid, expected_grid):
            raise ValueError("The compiled observer requires the model's native tenor grid")
        if not isinstance(tenor_years, (int, np.integer)) or tenor_years < 1:
            raise ValueError("The rolling swap tenor must be a positive whole number of years")
        if not isinstance(months, (int, np.integer)) or not 1 <= months <= (grid[-1] - tenor_years) * STEPS_PER_YEAR:
            raise ValueError("The final rolling swap maturity must fit within the model grid")
        starts = grid[:-1]
        if (model.initial_rates.shape != starts.shape or model.historical_loadings.shape != (len(starts), FACTORS)
                or np.shape(model.parameters) != (14,)):
            raise ValueError("Model rates, loadings and parameters must match the native tenor grid")

        self.model = model
        self.dt = 1 / STEPS_PER_YEAR
        self.steps = months
        self.times = np.arange(months) / STEPS_PER_YEAR
        self.expiries = np.arange(1, months + 1) / STEPS_PER_YEAR
        self.expiry_steps = np.arange(months, dtype=np.intp)
        self.expiry_nodes = np.searchsorted(grid, self.expiries - 1e-10)
        self.first = np.searchsorted(starts, self.times + 1e-10, side="right")
        coupon_dates = self.expiries[:, None] + np.arange(1, tenor_years + 1)
        highs = np.searchsorted(grid, coupon_dates - 1e-10)
        lows = np.where(np.abs(grid[highs] - coupon_dates) <= 1e-10, highs, highs - 1)
        spans = grid[highs] - grid[lows]
        weights = np.divide(coupon_dates - grid[lows], spans, out=np.zeros_like(coupon_dates), where=spans > 0)
        log_bonds = np.log(model.curve(grid))
        corrections = np.log(model.curve(coupon_dates)) - ((1 - weights) * log_bonds[lows] + weights * log_bonds[highs])
        roll_dates = np.unique(np.r_[0, grid])
        log_roll_bonds = np.log(model.curve(roll_dates))
        # Match the initial curve between rolls with the deterministic correction
        # used by the annuity validation. It is one at all roll dates.
        log_discount_corrections = np.log(model.curve(self.expiries)) - np.interp(
            self.expiries, roll_dates, log_roll_bonds,
        )
        self.discount_corrections = np.exp(log_discount_corrections)
        stub_times = np.maximum(0.0, grid[self.expiry_nodes] - self.expiries)
        self.rolling_plan = (lows, highs, weights, corrections, stub_times, -log_discount_corrections)

        empty = np.empty(0, dtype=np.intp)
        empty_float = np.empty(0)
        self.check_expiries = self.check_nodes = self.quote_expiries = empty
        self.coupon_nodes = self.end_nodes = empty
        self.strikes = self.accruals = empty_float
        self.offsets = np.zeros(1, dtype=np.intp)
        self.periods = self.first - 1
        if isinstance(model, SMM):
            self.annual = AnnualCurve(model.curve, starts)
            lower = np.maximum(self.first - 1, 0)
            self.resets = ((self.first > 0) & np.isclose(self.times, grid[lower], atol=1e-10, rtol=0)).astype(np.intp)
            self.spans = np.diff(grid)[lower]
            self.initial_short = -log_bonds[0] / grid[0]
            self.coupon_map = self.end_map = (empty, empty, empty_float, empty_float)
            self.bond_plan = None

    def observe(self, normals, config):
        _, _, swap_rates, discounts = self.run(self.model.parameters, normals, config, record_swap_rates=True)
        discounts *= self.discount_corrections
        np.reciprocal(discounts, out=discounts)
        if not np.all(np.isfinite(discounts) & (discounts > 0)):
            raise FloatingPointError("The simulation produced invalid spot accounts")
        return discounts, swap_rates
