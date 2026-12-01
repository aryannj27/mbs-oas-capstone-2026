"""Stage D0 / E: fixed-cash-flow annuity schedule and the mortgage pass-through cash-flow adapter.

Variable names: `bal` = mortgage/annuity principal balance B_m (NOT the money-market account, which is
`mma` / D = 1/mma in the simulator).
Payment dates t_m = m/12 (model years ACT/365F from valuation; monthly payment clock = LMM step clock).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Schedule:
    t: np.ndarray          # t_m, m = 1..M
    bal_begin: np.ndarray  # B_{m-1}
    sched_prin: np.ndarray # SP_m
    prepay_prin: np.ndarray
    interest: np.ndarray   # investor interest c/12 * B_{m-1}
    bal_end: np.ndarray    # B_m
    cf: np.ndarray         # investor cash flow = SP + PP + interest

    @property
    def principal(self):
        return self.sched_prin + self.prepay_prin

    def wal(self, face=100.0):
        return np.sum(self.t * self.principal, axis=-1) / face


def level_payment(face, note_rate, n):
    u = note_rate / 12.0
    return face * u / (1.0 - (1.0 + u) ** (-n))


def annuity_schedule(face=100.0, note_rate=0.0725, coupon=0.06, n=360) -> Schedule:
    """D0: deterministic, prepayment-free schedule (identical on every path)."""
    u = note_rate / 12.0
    A = level_payment(face, note_rate, n)
    bal = np.empty(n + 1)
    bal[0] = face
    sp = np.empty(n)
    for m in range(1, n + 1):
        sp[m - 1] = A - u * bal[m - 1]
        bal[m] = bal[m - 1] - sp[m - 1]
    intr = coupon / 12.0 * bal[:-1]
    t = np.arange(1, n + 1) / 12.0
    return Schedule(t, bal[:-1].copy(), sp, np.zeros(n), intr, bal[1:].copy(), sp + intr)


def mortgage_cashflows(smm, face=100.0, note_rate=0.0725, coupon=0.06, n=360) -> Schedule:
    """Stage E adapter. smm: (n,) or (P, n) monthly SMM applied to the balance remaining AFTER scheduled
    principal. Scheduled principal is the level-payment amortisation of the SURVIVING balance at the note rate
    over the remaining term (equivalently, the zero-prepay schedule scaled by the pool factor), so principal is
    never created: B_{m-1} = SP_m + PP_m + B_m."""
    smm = np.atleast_2d(np.asarray(smm, float))
    P = smm.shape[0]
    base = annuity_schedule(face, note_rate, coupon, n)
    # scheduled-principal fraction of the beginning balance under zero prepayment
    frac = np.divide(base.sched_prin, base.bal_begin, out=np.ones(n), where=base.bal_begin > 0)
    bal = np.full(P, float(face))
    bb, sp, pp, be = (np.empty((P, n)) for _ in range(4))
    for m in range(n):
        bb[:, m] = bal
        sp[:, m] = frac[m] * bal
        rem = bal - sp[:, m]
        pp[:, m] = smm[:, m] * rem
        bal = rem - pp[:, m]
        be[:, m] = bal
    intr = coupon / 12.0 * bb
    return Schedule(base.t, bb, sp, pp, intr, be, sp + pp + intr)
