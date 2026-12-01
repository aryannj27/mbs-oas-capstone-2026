"""Minimal IO/PO example on the shared prepayment model (for N. Pathak).

Run from the capstone folder:  python examples/io_po_example.py [--rates <handoff folder> --model SMM]
Prices the 6% pass-through and its IO/PO strips under C and E2 at the pass-through's OAS, and checks IO + PO = PT.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import prepay_capstone  # noqa: F401  (puts hw3_baseline on sys.path)
from prepay_capstone import paths_ext as PX
from prepay_capstone.model import ExtParams
from prepay_capstone.valuation import ExtValuation, pass_through_schedule
from src import context

ap = argparse.ArgumentParser()
ap.add_argument("--rates", default=None, help="team handoff folder (capstone_mbs_path_handoff)")
ap.add_argument("--model", default="SMM")
ap.add_argument("--pairs", type=int, default=256, help="HW3 LMM pairs when --rates is not given")
a = ap.parse_args()

ctx = context.get()
cfg = ctx.cfg
r_mort0 = 0.04336568043896 + cfg.s_mort                               # HW3 R_mort(0) = 6.8366%
if a.rates:
    paths = PX.HandoffBank(Path(a.rates), a.model, cfg, r_mort0).base
else:
    from src import mbs                                                # HW3 LMM base paths only, no bumps
    paths = PX.Paths.from_pathset(mbs.simulate_set(ctx, n_pairs=a.pairs), cfg.s_mort)

P = pd.read_csv(Path(prepay_capstone.ROOT) / "config" / "prepay_params_capstone.csv", index_col=0)
t = np.arange(1, cfg.n_months + 1) / 12.0
for name in ("C", "E2"):
    p = ExtParams(**P[name].to_dict())
    s = ExtValuation(paths, cfg, p).oas(cfg.market_price)[0]           # pass-through OAS at price 100
    sch, cpr = pass_through_schedule(paths, cfg, p)
    disc = paths.D[:, 1:] * np.exp(-s * t)[None, :]
    io, po, pt = (np.mean(np.sum(x * disc, axis=1)) for x in (sch.interest, sch.principal, sch.cf))
    print(f"{name}: OAS {1e4 * s:6.1f}bp  PT {pt:8.4f}  IO {io:8.4f}  PO {po:8.4f}  IO+PO-PT {io + po - pt:+.1e}")
