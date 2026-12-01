"""HW1 empirical prepayment data (Recursion Agency Analytics, Cohort Analyzer, extracted Oct 2026).

Source queries (HW1 report, Appendix A).  All: factor-date window 2020-01-01 .. 2026-10-01, FNM30 (Fannie Mae
30-year), New Issue = N.  "Aggregate Dates" pools all factor months, so each row is a loan-month-weighted cell
and Item Count is loan-months.

  Q66409  5C_ltv   LLL module; incentive buckets -200..+200bp (50bp) x current LTV x product (FNM30, GNMII30M)
                   -> FIT SET: FNM30 S-curve (LTV cells summed, balance-weighted CPR).
  Q66377  1C_base  FNM module; incentive buckets <=25, 25bp steps to 150, >150bp
                   -> HOLDOUT: 5 interior 25bp buckets at incentives not in the fit set.
  Q66386  2B       incentive < -100bp; purpose Purchase + No-cash-out; loan age 0..120
                   -> turnover seasoning (refinancing essentially off).
  Q66375  1B       incentive 25..150bp; loan age 0..60 -> refinance seasoning.
  Q66374  1A       incentive 25..150bp; monthly time series (not used in the fit; burnout diagnostic only).

Metric definitions (Recursion glossary, HW1 report):
  refi incentive  = loan note rate - previous month's Freddie Mac PMMS 30Y rate (tenths of a bp in the files)
                    -> identical in form to the HW3 model's I = WAC - R_mort;
  CPR 1M          = 100 [1 - (1 - SMM)^12], SMM = one-month share of scheduled balance prepaid (incl. curtailments
                    and involuntary buyouts; CDR is a small component in agency data).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import ROOT

DATA = ROOT / "data" / "hw1_recursion"


def load(q: int) -> pd.DataFrame:
    d = pd.read_csv(DATA / f"Q{q}.csv")
    d.columns = [c.strip() for c in d.columns]
    return d


def _bucket_incentive(upper_tenth_bp, lower_tenth_bp):
    """Representative incentive (decimal) of a Recursion bucket (lower, upper]; open tails get +/-50bp beyond."""
    u, l = upper_tenth_bp / 1e5, None if lower_tenth_bp is None else lower_tenth_bp / 1e5
    if upper_tenth_bp >= 29999:
        return l + 0.005
    if l is None:
        return u - 0.005
    return 0.5 * (u + l)


@dataclass
class Points:
    """One target data set: incentive (decimal), WA loan age (months), observed CPR (decimal), loan-months."""
    name: str
    incentive: np.ndarray
    age: np.ndarray
    cpr: np.ndarray
    n: np.ndarray
    label: list

    def frame(self):
        return pd.DataFrame(dict(set=self.name, label=self.label, incentive_bp=1e4 * self.incentive, wala=self.age,
                                 cpr_obs=self.cpr, loan_months=self.n))


def scurve_fit_set() -> Points:
    d = load(66409)
    d = d[d["Product Type"] == "FNM30"].copy()
    w = d["Current Remaining Principal Balance"]
    g = d.assign(wc=w * d["CPR 1M"], wa=w * d["Weighted Average Loan Age"]).groupby("Refi Incentive (1/10th bp)")
    agg = pd.DataFrame(dict(bal=g["Current Remaining Principal Balance"].sum(), wc=g["wc"].sum(), wa=g["wa"].sum(),
                            n=g["Item Count"].sum(), lab=g["Refi Incentive (1/10th bp) Description"].first())).sort_index()
    ups = agg.index.to_numpy(float)
    inc = [_bucket_incentive(u, None if i == 0 else ups[i - 1]) for i, u in enumerate(ups)]
    return Points("fit: Q66409 FNM30 S-curve", np.array(inc), (agg.wa / agg.bal).to_numpy(),
                  (agg.wc / agg.bal).to_numpy() / 100, agg.n.to_numpy(float), list(agg.lab))


def scurve_holdout_set() -> Points:
    d = load(66377).sort_values("Refi Incentive (1/10th bp)")
    ups = d["Refi Incentive (1/10th bp)"].to_numpy(float)
    keep = (ups > 250) & (ups < 29999)                          # interior 25bp buckets (25,50] .. (125,150]
    lows = np.r_[np.nan, ups[:-1]]
    inc = np.array([_bucket_incentive(u, l) for u, l in zip(ups[keep], lows[keep])])
    dd = d[keep]
    return Points("holdout: Q66377 FNM30 25bp buckets", inc, dd["Weighted Average Loan Age"].to_numpy(),
                  dd["CPR 1M"].to_numpy() / 100, dd["Item Count"].to_numpy(float),
                  list(dd["Refi Incentive (1/10th bp) Description"]))


def age_curve(q: int, incentive: float, max_age: int, name: str) -> Points:
    d = load(q)
    d = d[(d["Loan Age"] <= max_age) & d["CPR 1M"].notna()].sort_values("Loan Age")
    a = d["Loan Age"].to_numpy(float)
    return Points(name, np.full(len(a), incentive), a, d["CPR 1M"].to_numpy() / 100, d["Item Count"].to_numpy(float),
                  [f"age {int(x)}" for x in a])


def itm_incentive() -> float:
    """Loan-month-weighted incentive of the 25-150bp cohort (Q66377 interior buckets + (0.25] excluded)."""
    h = scurve_holdout_set()
    return float(np.sum(h.incentive * h.n) / np.sum(h.n))


OTM_INCENTIVE = -0.02      # Q66386 is incentive < -100bp; representative -200bp (refinancing term ~0 there)


def turnover_seasoning(max_age=36) -> Points:
    return age_curve(66386, OTM_INCENTIVE, max_age, f"seasoning: Q66386 out-of-money (I<-100bp), ages 0-{max_age}")


def refi_seasoning(max_age=36) -> Points:
    return age_curve(66375, itm_incentive(), max_age, f"seasoning: Q66375 in-the-money (25-150bp), ages 0-{max_age}")
