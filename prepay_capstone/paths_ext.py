"""Rates-path layer: one container for every rates model the prepayment code is run on.

Two sampling schemes, one statistic:
  * HW3 LMM, antithetic pairs   -> group = pair index   (K groups of 2 paths)
  * Sobol scrambles (team LMM / co-terminal SMM, A. Chatterjee)
                                -> group = scramble index (R groups of N paths)
Every estimate is the mean of the group means; its standard error is sd(group means)/sqrt(G).  For antithetic pairs
this is exactly HW3's pair_stats; for scrambled Sobol it is the across-scramble error of the rates paper (RQMC).
Differences (DV01, vega, prepayment bumps) are formed path by path and then grouped, so common random numbers carry
through both schemes.

Team path handoff (A. Chatterjee): CSV folders <model>/<scenario>/{Dp,Dm,Sp,Sm,s10_0}.csv in HW3 PathSet layout, one
handoff per Sobol scramble (several scrambles as scramble_<k>/ subfolders); loaded by HandoffBank.
Alternative .npz format (report/chatterjee_interface.pdf; one file per model x scenario, e.g. SMM_base.npz):
  D (R, N, 361)  deflator 1/B(t_m) on the spot numeraire, t_m = m/12      S10 (R, N, 360)  rolling 10Y par rate, m = 1..360
  s10_0 ()       10Y par rate at t = 0                                    meta  JSON string: model, scenario,
  P0 (361,)      optional: P(0, t_m) of the model's curve                       scramble_seeds, N, R, s10 convention
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.stats import norm, qmc

from . import HW3  # noqa: F401
from src import lmm_spot, mbs                          # HW3, unchanged

SCENARIOS = ("base", "curve_up", "curve_dn", "vol_up", "vol_dn")


@dataclass
class Paths:
    D: np.ndarray            # (P, M+1) deflator D(0, t_m), m = 0..M
    S: np.ndarray            # (P, M)   10Y par rate at t_1..t_M
    group: np.ndarray        # (P,)     int group id (pair or scramble)
    s10_0: float
    s_mort: float            # mortgage spread: R_mort = S10 + s_mort (+ sweep offset)
    label: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n_groups(self) -> int:
        return int(self.group.max()) + 1

    @property
    def n_paths(self) -> int:
        return self.D.shape[0]

    @classmethod
    def from_pathset(cls, ps: mbs.PathSet, s_mort: float, label="HW3 LMM (antithetic)") -> "Paths":
        K = ps.Dp.shape[0]
        return cls(np.concatenate([ps.Dp, ps.Dm]), np.concatenate([ps.Sp, ps.Sm]), np.r_[np.arange(K), np.arange(K)],
                   float(ps.s10_0), s_mort, label, dict(scheme="antithetic", n_pairs=K, checksums=list(ps.checksums)))

    @classmethod
    def from_arrays(cls, D, S, s10_0, s_mort, label, meta) -> "Paths":
        """D (R, N, M+1), S (R, N, M): R scrambles of N paths."""
        R, N = D.shape[:2]
        return cls(D.reshape(R * N, -1), S.reshape(R * N, -1), np.repeat(np.arange(R), N), float(s10_0), s_mort, label,
                   dict(meta, scheme="sobol_scrambles", R=R, N=N))

    def translated(self, shift: float) -> "Paths":
        """HW3 final_sweep frozen-path parallel translation: D x exp(-shift t); S10 moved by `shift` through the
        valuation's rate_offset (S itself is left unchanged, as in HW3)."""
        f = np.exp(-shift * np.arange(self.D.shape[1]) / 12.0)[None, :]
        return replace(self, D=self.D * f, s10_0=self.s10_0 + shift)


def group_stats(x: np.ndarray, group: np.ndarray, G: int):
    """(mean of group means, SE across groups); SE = NaN when there is only one group (a single Sobol scramble)."""
    cnt = np.bincount(group, minlength=G)
    gm = np.bincount(group, weights=x, minlength=G) / cnt
    return float(gm.mean()), (float(gm.std(ddof=1) / np.sqrt(G)) if G > 1 else float("nan"))


def s_mort_matching(s10_0: float, r_mort0: float) -> float:
    """Mortgage spread that gives every rates model the same initial mortgage rate (spec section 3)."""
    return float(r_mort0 - s10_0)


# ------------------------------------------------------------------------------------------- external (Chatterjee)
def load_npz(path: Path, r_mort0: float) -> Paths:
    z = np.load(path, allow_pickle=False)
    for k in ("D", "S10", "s10_0"):
        if k not in z:
            raise KeyError(f"{path.name}: missing array '{k}'")
    D, S = np.asarray(z["D"], float), np.asarray(z["S10"], float)
    if D.ndim != 3 or S.ndim != 3 or D.shape[:2] != S.shape[:2] or D.shape[2] != S.shape[2] + 1:
        raise ValueError(f"{path.name}: expected D (R,N,M+1) and S10 (R,N,M), got {D.shape} and {S.shape}")
    meta = json.loads(str(z["meta"])) if "meta" in z else {}
    if "P0" in z:
        meta["P0"] = np.asarray(z["P0"], float)
    s0 = float(z["s10_0"])
    return Paths.from_arrays(D, S, s0, s_mort_matching(s0, r_mort0), meta.get("model", path.stem), meta)


class Bank:
    """The five path sets of one rates model (base, synthetic-par curve +/-1bp, parallel vol +/-1bp)."""
    label: str
    base: Paths
    par_up: Paths
    par_dn: Paths
    vol_up: Paths
    vol_dn: Paths
    bump: float = 1e-4
    vega_definition: str = ""

    def translated(self, shift):
        return self.base.translated(shift)

    def describe(self) -> dict:
        b = self.base
        return dict(rates_model=self.label, scheme=b.meta.get("scheme"), groups=b.n_groups, paths=b.n_paths,
                    s10_0_pct=100 * b.s10_0, s_mort_pct=100 * b.s_mort, r_mort0_pct=100 * (b.s10_0 + b.s_mort),
                    vega_definition=self.vega_definition)


class HW3Bank(Bank):
    """HW3 LMM, antithetic pairs, simulated by the unchanged HW3 engine (seed 20261116)."""

    def __init__(self, ctx, n_pairs=None, seed=None, bump=1e-4):
        from src.risk_curve import RiskSystem
        from .valuation import load_vega_model
        cfg = ctx.cfg
        self.cfg, self.bump = cfg, bump
        self.n_pairs = n_pairs or cfg.n_pairs_final
        self.seed = cfg.seed if seed is None else seed
        self.label = "HW3 LMM (antithetic)"
        self.vega_definition = "HW3: recalibration to parallel-shifted ATM normal-vol quotes (+/-1bp)"
        rsys = RiskSystem(ctx.ext)
        sim = lambda **kw: mbs.simulate_set(ctx, n_pairs=self.n_pairs, seed=self.seed, **kw)
        self.base_pathset = sim()
        wrap = lambda ps: Paths.from_pathset(ps, cfg.s_mort, self.label)
        self.base = wrap(self.base_pathset)
        self.par_up = wrap(sim(curve=rsys.parallel(bump)))
        self.par_dn = wrap(sim(curve=rsys.parallel(-bump)))
        self.vol_up = wrap(sim(model=load_vega_model(ctx, "parallel_p_1bp")))
        self.vol_dn = wrap(sim(model=load_vega_model(ctx, "parallel_m_1bp")))


class NpzBank(Bank):
    """One rates model delivered as five .npz files <model>_<scenario>.npz (Sobol scrambles)."""

    def __init__(self, folder: Path, model: str, cfg, r_mort0: float, bump=1e-4):
        self.cfg, self.bump, self.label = cfg, bump, model
        sets = {sc: load_npz(Path(folder) / f"{model}_{sc}.npz", r_mort0) for sc in SCENARIOS}
        s_mort = sets["base"].s_mort                           # one spread per rates model, fixed by its base curve
        for sc in SCENARIOS:
            sets[sc] = replace(sets[sc], s_mort=s_mort, label=f"{model} {sc}")
        self.base, self.par_up, self.par_dn = sets["base"], sets["curve_up"], sets["curve_dn"]
        self.vol_up, self.vol_dn = sets["vol_up"], sets["vol_dn"]
        self.vega_definition = sets["base"].meta.get("vega_definition", "team: theta +/- h J^+ 1 (rates paper eq. 8.1)")


# ------------------------------------------------------------------------------------------- Sobol paths (self-test)
def bridge_order(n_steps: int):
    """Appendix D midpoint recursion on t_0..t_n: terminal first, then interval midpoints (lower middle), level by level."""
    order, levels = [(n_steps, 0, None)], [(0, n_steps)]
    while levels:
        nxt = []
        for l, r in levels:
            if r - l < 2:
                continue
            j = l + (r - l) // 2                                    # lower middle when r - l is odd
            order.append((j, l, r))
            nxt += [(l, j), (j, r)]
        levels = nxt
    assert len(order) == n_steps
    return order


def sobol_monthly_shocks(n_paths: int, n_steps: int, n_factors: int, scramble_seed: int) -> np.ndarray:
    """Scrambled Sobol + Brownian bridge (rates paper, Appendix D): standardized monthly shocks (n_paths, n_steps, F)."""
    u = qmc.Sobol(d=n_steps * n_factors, scramble=True, seed=scramble_seed).random(n_paths)
    Z = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12)).reshape(n_paths, n_steps, n_factors)     # coordinate k = bridge step k
    t = np.arange(n_steps + 1) / 12.0
    W = np.zeros((n_paths, n_steps + 1, n_factors))
    for k, (j, l, r) in enumerate(bridge_order(n_steps)):
        if l == 0 and r is None:                                                      # terminal point
            W[:, j] = np.sqrt(t[j]) * Z[:, k]
        else:
            w = (t[j] - t[l]) / (t[r] - t[l])
            W[:, j] = (1 - w) * W[:, l] + w * W[:, r] + np.sqrt((t[j] - t[l]) * (t[r] - t[j]) / (t[r] - t[l])) * Z[:, k]
    return np.diff(W, axis=1) * np.sqrt(12.0)


def simulate_sobol(ctx, R: int, N: int, seeds=None, curve=None, model=None, label="HW3 LMM (Sobol)") -> Paths:
    """HW3 LMM driven by scrambled-Sobol Brownian-bridge shocks instead of antithetic pseudo-random pairs.
    The monthly shock eps enters HW3's simulator as two equal half-month normals eps/sqrt(2) (sub = 1 sums them back)."""
    cfg = ctx.cfg
    seeds = list(seeds or range(1, R + 1))
    st = lmm_spot.make_setup((curve or ctx.ext).df, ctx.grid, cfg.accrual_scale, model or ctx.model)
    Ds, Ss, s0 = [], [], None
    for sd in seeds:
        eps = sobol_monthly_shocks(N, cfg.n_months, 3, sd)
        Zh = np.repeat(eps / np.sqrt(2.0), 2, axis=1)
        d, s = [], []
        for b in range(0, N, cfg.batch_pairs):
            r = lmm_spot.simulate(st, Zh[b:b + cfg.batch_pairs], cfg.n_months, 1, want_s10=True, accrual_scale=cfg.accrual_scale)
            d.append(r.D), s.append(r.S10)
            s0 = float(r.S10_0[0])
        Ds.append(np.concatenate(d)), Ss.append(np.concatenate(s))
    return Paths.from_arrays(np.stack(Ds), np.stack(Ss), s0, cfg.s_mort, label, dict(scramble_seeds=seeds))


class SobolHW3Bank(Bank):
    """HW3 LMM on scrambled Sobol paths: exercises the external-file code path end to end before the team's files
    arrive, and checks that the prepayment results do not depend on the sampling scheme."""

    def __init__(self, ctx, R=10, N=2048, bump=1e-4):
        from src.risk_curve import RiskSystem
        from .valuation import load_vega_model
        cfg = ctx.cfg
        self.cfg, self.bump, self.label = cfg, bump, "HW3 LMM (Sobol)"
        self.vega_definition = "HW3: recalibration to parallel-shifted ATM normal-vol quotes (+/-1bp)"
        rsys = RiskSystem(ctx.ext)
        sim = lambda **kw: simulate_sobol(ctx, R, N, **kw, label=self.label)
        self.base = sim()
        self.par_up = sim(curve=rsys.parallel(bump))
        self.par_dn = sim(curve=rsys.parallel(-bump))
        self.vol_up = sim(model=load_vega_model(ctx, "parallel_p_1bp"))
        self.vol_dn = sim(model=load_vega_model(ctx, "parallel_m_1bp"))


def save_npz(paths: Paths, path: Path, model: str, scenario: str, P0=None):
    """Write a Paths object in the external format (reference files for the rates engine, and the self-test)."""
    R, N = paths.meta["R"], paths.meta["N"]
    meta = dict(model=model, scenario=scenario, scramble_seeds=paths.meta.get("scramble_seeds"), R=R, N=N,
                s10_convention="HW3: quarterly legs on LMM nodes, accrual 0.25 x 365/360",
                vega_definition="HW3: recalibration to parallel-shifted ATM normal-vol quotes (+/-1bp)")
    arrays = dict(D=paths.D.reshape(R, N, -1), S10=paths.S.reshape(R, N, -1), s10_0=paths.s10_0, meta=json.dumps(meta))
    if P0 is not None:
        arrays["P0"] = np.asarray(P0, float)
    np.savez(path, **arrays)


def write_reference_files(ctx, folder: Path, R: int, N: int, model="HW3LMM"):
    """HW3 LMM on Sobol paths written in exactly the format the rates engine delivers (format example + self-test)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    bank = SobolHW3Bank(ctx, R=R, N=N)
    t = np.arange(ctx.cfg.n_months + 1) / 12.0
    P0 = np.exp(np.interp(t, ctx.grid, np.log(ctx.ext.df(ctx.grid))))
    for sc, ps in zip(SCENARIOS, (bank.base, bank.par_up, bank.par_dn, bank.vol_up, bank.vol_dn)):
        save_npz(ps, folder / f"{model}_{sc}.npz", model, sc, P0 if sc == "base" else None)
    return folder


# ------------------------------------------------------------------------------------------- team handoff (CSV)
HANDOFF_DIRS = dict(base="base", curve_up="curve_plus_1bp", curve_dn="curve_minus_1bp", vol_up="vol_plus_1bp", vol_dn="vol_minus_1bp")


def _read_csv(p: Path) -> np.ndarray:
    import pandas as pd
    return pd.read_csv(p, float_precision="round_trip").to_numpy(float)


def is_handoff(folder) -> bool:
    folder = Path(folder)
    return (folder / "settings.json").exists() or any((d / "settings.json").exists() for d in folder.glob("scramble_*"))


def scramble_roots(folder) -> list[Path]:
    """One handoff = one scramble.  Several independent scrambles are delivered as <folder>/scramble_<k>/ (each a
    complete handoff with its own settings.json); a plain handoff folder is a single scramble."""
    folder = Path(folder)
    subs = sorted(d for d in folder.glob("scramble_*") if (d / "settings.json").exists())
    return subs or [folder]


def load_handoff(root: Path, model: str, scenario: str, cache: Path | None = None) -> mbs.PathSet:
    """<root>/<model>/<scenario dir>/{Dp,Dm,Sp,Sm,s10_0}.csv in HW3 PathSet layout: Dp holds the scrambled Sobol
    points, Dm their antithetic partners (settings.json: 'antithetic_pairs').  Parsed at full precision, cached."""
    root = Path(root)
    c = Path(cache) / f"{root.name}_{model}_{scenario}.npz" if cache else None
    if c is not None and c.exists():
        z = np.load(c)
        return mbs.PathSet(z["Dp"], z["Dm"], z["Sp"], z["Sm"], [], float(z["s10_0"]))
    d = root / model / HANDOFF_DIRS[scenario]
    Dp, Dm, Sp, Sm = (_read_csv(d / f"{k}.csv") for k in ("Dp", "Dm", "Sp", "Sm"))
    s0 = float(_read_csv(d / "s10_0.csv").ravel()[0])
    if Dp.shape != Dm.shape or Sp.shape != Sm.shape or Dp.shape[1] != Sp.shape[1] + 1 or Dp.shape[0] != Sp.shape[0]:
        raise ValueError(f"{model}/{scenario}: inconsistent shapes {Dp.shape} {Dm.shape} {Sp.shape} {Sm.shape}")
    if not np.allclose(Dp[:, 0], 1.0) or not np.allclose(Dm[:, 0], 1.0):
        raise ValueError(f"{model}/{scenario}: D(0,0) != 1")
    if c is not None:
        c.parent.mkdir(parents=True, exist_ok=True)
        np.savez(c, Dp=Dp, Dm=Dm, Sp=Sp, Sm=Sm, s10_0=s0)
    return mbs.PathSet(Dp, Dm, Sp, Sm, [], s0)


class HandoffBank(Bank):
    """One team rates model (LMM or co-terminal SMM) from A. Chatterjee's CSV handoff.

    Statistics.  Sobol points are not independent, so the paths of one scramble cannot be used to estimate the
    error: every path of scramble k is in group k, the estimate is the mean over scrambles and the SE is the
    across-scramble SE (randomized QMC).  With a single scramble the estimate is exact for that point set and the
    SE is reported as NaN; significance statements then need independent scrambles (scramble_<k> folders)."""

    def __init__(self, folder, model: str, cfg, r_mort0: float, cache: Path | None = None, bump=1e-4):
        roots = scramble_roots(folder)
        self.cfg, self.bump, self.label = cfg, bump, f"team {model}"
        self.settings = json.loads((roots[0] / "settings.json").read_text())
        self.vega_definition = "team: " + self.settings.get("vol_shock", "")
        seeds = [json.loads((r / "settings.json").read_text()).get("path_seed") for r in roots]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"scrambles must have distinct seeds, got {seeds}")
        sets = {}
        for key in HANDOFF_DIRS:
            pss = [load_handoff(r, model, key, cache) for r in roots]
            D = np.concatenate([np.concatenate([p.Dp, p.Dm]) for p in pss])
            S = np.concatenate([np.concatenate([p.Sp, p.Sm]) for p in pss])
            grp = np.concatenate([np.full(2 * p.Dp.shape[0], k) for k, p in enumerate(pss)])
            s0 = pss[0].s10_0
            if any(abs(p.s10_0 - s0) > 1e-14 for p in pss):
                raise ValueError(f"{model}/{key}: s10_0 differs across scrambles")
            sets[key] = Paths(D, S, grp, s0, 0.0, f"{self.label} {key}",
                              dict(scheme="sobol_scrambles", R=len(roots), N=D.shape[0] // len(roots),
                                   scramble_seeds=seeds, sampling=self.settings.get("sampling"),
                                   s10_convention=f"{self.settings.get('swap_tenor_years')}Y, fixed leg {self.settings.get('swap_fixed_payment_frequency')}"))
        s_mort = s_mort_matching(sets["base"].s10_0, r_mort0)        # one spread per rates model, from its base curve
        for k in sets:
            sets[k] = replace(sets[k], s_mort=s_mort)
        self.base, self.par_up, self.par_dn = sets["base"], sets["curve_up"], sets["curve_dn"]
        self.vol_up, self.vol_dn = sets["vol_up"], sets["vol_dn"]
        self.n_scrambles = len(roots)
        self.n_paths_per_scramble = self.base.n_paths // self.n_scrambles

    def describe_paths(self) -> str:
        return f"the team {self.label.split()[-1]}'s {self.n_scrambles} scramble(s) x {self.n_paths_per_scramble} Sobol paths"
