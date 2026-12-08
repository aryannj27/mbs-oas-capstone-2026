"""MBS OAS Capstone: single entry point for the final package.

Team: Aryan Chatterjee (rates engine), Aryan Jha (prepayment model), Nav Pathak (IO/PO strips).

Runs every component in order on the same rate paths and the same prepayment models:

  1. prepayment   calibration (C, E1, E2), validation V1-V5, rates-path acceptance R1-R5, pass-through valuation and risk,
                  incentive and WAC sweeps, rates x prepayment comparison            prepay_capstone.main
  2. strip risk   prepayment-parameter risk of the IO, PO and pass-through          prepay_capstone.strip_prepay_risk
  3. IO/PO        IO and PO WAC sweep (price, DV01, Vega01) and checks               io_po.wac_sweep
  4. hedges       swaption vega-hedge notionals and the LMM - SMM discrepancy        io_po.hedge
  5. (optional)   scramble test of the largest hedge gap, HW3-LMM stand-in           prepay_capstone.scramble_check

Steps 2-4 need the team rate paths (capstone_mbs_path_handoff/, 573 MB, not in the repository). Without them, step 1 runs
on the HW3 LMM only and steps 2-4 are skipped.

Usage (from the repository root):
  python main.py                                   full run; uses ./capstone_mbs_path_handoff if present (~20 min)
  python main.py --rates /path/to/handoff          team paths from another folder
  python main.py --quick                           fast plumbing test (small HW3 path count; steps 2-4 unchanged)
  python main.py --scramble-check                  also run the 10-scramble stand-in test (~12 min more)
Outputs go to outputs/; a summary of every step is written to outputs/run_summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_RATES = ROOT / "capstone_mbs_path_handoff"


def _step(name, fn, summary):
    print(f"\n{'=' * 100}\n[{name}]\n{'=' * 100}", flush=True)
    t0 = time.time()
    try:
        fn()
        summary.append(dict(step=name, status="ok", seconds=round(time.time() - t0, 1)))
    except Exception as e:                                             # report and continue with the other components
        traceback.print_exc()
        summary.append(dict(step=name, status=f"failed: {type(e).__name__}: {e}", seconds=round(time.time() - t0, 1)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MBS OAS Capstone: run every component")
    ap.add_argument("--rates", default=None, help="team path handoff folder (default: ./capstone_mbs_path_handoff if present)")
    ap.add_argument("--models", default="LMM,SMM", help="team rates models to load (comma separated)")
    ap.add_argument("--quick", action="store_true", help="fast test: 128 HW3 path pairs, 20 recovery replications")
    ap.add_argument("--scramble-check", action="store_true", help="also run the HW3-LMM stand-in scramble test")
    a = ap.parse_args(argv)

    rates = Path(a.rates) if a.rates else (DEFAULT_RATES if DEFAULT_RATES.exists() else None)
    if rates is not None and not rates.exists():
        ap.error(f"--rates folder not found: {rates}")
    models = tuple(m for m in a.models.split(",") if m)

    from prepay_capstone import main as prepay_main             # sets up the HW3 import path
    from prepay_capstone import strip_prepay_risk, scramble_check
    from io_po import wac_sweep as io_po_sweep, hedge as io_po_hedge

    print(f"MBS OAS Capstone | rates paths: {rates if rates else 'none (HW3 LMM only)'} | quick: {a.quick}")
    t0, summary = time.time(), []

    sob = (4, 256) if a.quick else None
    _step("1 prepayment model, validation, pass-through risk",
          lambda: prepay_main.main(n_pairs=128 if a.quick else None, n_rep=20 if a.quick else 200,
                                   rates_dir=str(rates) if rates else None, rates_models=models, sobol=sob), summary)
    if rates:
        _step("2 IO/PO/PT prepayment-parameter risk", lambda: strip_prepay_risk.main(str(rates)), summary)
        _step("3 IO/PO WAC sweep", lambda: io_po_sweep.main(str(rates)), summary)
        _step("4 IO/PO vega hedges, LMM - SMM", io_po_hedge.main, summary)
    else:
        print("\nno team rate paths: skipping steps 2-4 (IO/PO and strip risk need capstone_mbs_path_handoff/)")
    if a.scramble_check:
        def _sc():
            per, summ = scramble_check.run(scramble_check.hw3_simulator(1024), models=("HW3LMM",), seeds=range(1, 11),
                                           tag="hw3_standin")
            print(summ.round(4).to_string(index=False))
        _step("5 scramble test (HW3-LMM stand-in)", _sc, summary)

    out = ROOT / "outputs" / "run_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rates=str(rates) if rates else None, quick=a.quick, steps=summary,
                                   total_seconds=round(time.time() - t0, 1)), indent=2))
    print(f"\n{'=' * 100}\nsummary ({time.time() - t0:.0f}s) -> {out}")
    for s in summary:
        print(f"  {s['status']:<10} {s['seconds']:>7.1f}s  {s['step']}")
    return 0 if all(s["status"] == "ok" for s in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
