"""MBS OAS machine -- run every stage in order (VS Code: open this file and Run; no command line needed).

    python -m src.main          (from the project root)

Order follows the handout: A-B quarterly LMM -> C LMM tests -> D annuity lab -> E cash flows ->
F prepayment fit -> G OAS -> H rates risk / vega -> two final figures. Stop flags are printed, not hidden.
All outputs go to outputs/<stage>/, run settings and fitted parameters to config/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from src import context, diagnostics, stage_ab, stage_c, stage_d, stage_e, stage_f, stage_g, stage_h  # noqa: E402
from src.config import OASConfig  # noqa: E402


def _report(name, df, col="status"):
    if df is None or col not in df:
        return
    bad = df[~df[col].isin(["PASS", "INFO", "REF"])]
    print(f"[{name}] {len(df) - len(bad)}/{len(df)} PASS/INFO" + (f"; flagged: {list(bad.iloc[:, 0])}" if len(bad) else ""))


def main(cfg: OASConfig | None = None, stages: str = "ABCDEFGH", n_final: int | None = None):
    t0 = time.time()
    cfg = cfg or OASConfig()
    ctx = context.get(cfg)
    context.CFG_DIR.mkdir(exist_ok=True)
    cfg.save(context.CFG_DIR / "run_config.json", dict(
        production_curve="lmm_6m_baseline/instructor_curve (unchanged)", previous_state=ctx.prod.previous_state_file,
        calibration=ctx.cal_result.stats, swaption_grid_note="USDNvols.xlsx expiries 0.5,1,2,5,7,10,20,30 x tenors 2,5,10,30"))
    print(f"context ready ({time.time()-t0:.1f}s): base swaption RMSE {ctx.cal_result.stats['swaption_rmse_all_bp']:.2f}bp")
    if "A" in stages:
        print("A", stage_ab.run_stage_a(ctx))
    if "B" in stages:
        stage_ab.run_stage_b(ctx)
        print("B done")
    if "C" in stages:
        _report("C", stage_c.run_stage_c(ctx, n_final))
    if "D" in stages:
        _report("D", stage_d.run_stage_d(ctx, n_final))
    if "E" in stages:
        _report("E", stage_e.run_stage_e(ctx))
    p, _, ft = stage_f.run_stage_f(ctx)
    _report("F", ft)
    if any(s in stages for s in "GH"):
        s_oas, g1, five, sc = stage_g.run_stage_g(ctx, p, n_final)
        print(f"G base OAS {1e4*s_oas:.2f}bp")
        print(diagnostics.path_tail_diagnostics(ctx, p, s_oas, n_final).to_string())
    if "H" in stages:
        rr, hc, _ = stage_h.run_stage_h(ctx, p, s_oas, n_final)
        _report("H", hc)
        stage_h.final_sweep(ctx, p, s_oas, n_final)
        diagnostics.vega_node_changes(ctx)
    print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
