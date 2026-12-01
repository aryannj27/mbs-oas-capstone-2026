"""Extra diagnostics added after independent review:
  * path-tail diagnostics of the lognormal spot-measure LMM (how extreme the long-horizon rate paths get and how
    much of the pass-through value they carry);
  * H9 achieved 32-node model-vol changes for each of the 12 recalibrated models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lmm_6m_baseline.src.vol import QSpline

from . import mbs, qmodel
from .context import OUT, CFG_DIR, Context
from .stage_h import TEMPLATE_FILE, load_templates


def path_tail_diagnostics(ctx: Context, p, s_oas, n_pairs=None):
    cfg = ctx.cfg
    n_pairs = n_pairs or cfg.n_pairs_final
    ps = mbs.simulate_set(ctx, n_pairs=n_pairs, seed=cfg.seed)
    v = mbs.Valuation(ps, cfg, p)
    S = np.vstack([ps.Sp, ps.Sm])                       # S10 at t_1..t_360
    D = np.vstack([ps.Dp, ps.Dm])[:, 1:]
    cf = np.vstack([v.cfp, v.cfm])
    t = np.arange(1, cfg.n_months + 1) / 12.0
    pv = cf * D * np.exp(-s_oas * t)[None, :]
    rows = []
    for m in (60, 120, 240, 360):
        q = np.percentile(S[:, m - 1], [5, 50, 95, 99.5])
        rows.append(dict(item=f"S10 at month {m}: 5/50/95/99.5th pct (%)", value=" / ".join(f"{100*x:.2f}" for x in q)))
    for thr in (0.10, 0.15):
        hi = S > thr
        rows.append(dict(item=f"share of path-months with S10 > {100*thr:.0f}%", value=f"{hi.mean():.4f}"))
        rows.append(dict(item=f"share of paths with S10 > {100*thr:.0f}% at some month", value=f"{hi.any(axis=1).mean():.4f}"))
        rows.append(dict(item=f"share of pass-through PV (at OAS) paid in path-months with S10 > {100*thr:.0f}%",
                         value=f"{pv[hi].sum() / pv.sum():.5f}"))
        rows.append(dict(item=f"share of remaining balance-weighted months with S10 > {100*thr:.0f}% (weights in lifetime CPR)",
                         value=f"{(np.vstack([v.sch_p.bal_begin, v.sch_m.bal_begin]) * hi).sum() / np.vstack([v.sch_p.bal_begin, v.sch_m.bal_begin]).sum():.4f}"))
    rows.append(dict(item="D(0,30): min / median / max over paths", value=" / ".join(f"{x:.3g}" for x in (D[:, -1].min(), np.median(D[:, -1]), D[:, -1].max()))))
    rows.append(dict(item="max S10 over all path-months (%)", value=f"{100*S.max():.3g}"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "C" / "C_path_tail_diagnostics.csv", index=False)
    return out


def vega_node_changes(ctx: Context):
    """Achieved 32-node model normal-vol change (bp) for every recalibrated model vs the base model, next to the
    targeted quote shift +/- eta u_m."""
    cfg = ctx.cfg
    sw = ctx.sw
    base = qmodel.model_swaption_vols_bp(ctx.model, sw)
    U, _, _ = load_templates(ctx, CFG_DIR.parent / "data" / TEMPLATE_FILE)
    out = pd.DataFrame(dict(label=[s.label for s in sw.items], expiry=[s.Te for s in sw.items], tenor=[s.tenor for s in sw.items],
                            market_bp=sw.mkt_bp, base_model_bp=base))
    names = ["parallel", "shape_PC1", "shape_PC2"]
    for eta, tag in ((1.0, "1bp"), (0.5, "0.5bp")):
        for m, nm in enumerate(names):
            for sg, s in ((1, "p"), (-1, "m")):
                par = pd.read_csv(CFG_DIR / "vega_models" / f"{nm}_{s}_{tag}.csv", index_col=0)["value"]
                g = par[["a", "b", "c", "d"]].to_numpy(float)
                q = QSpline(cfg.q_knots, norm_T=cfg.q_norm_T)
                lq = np.array([par[f"logq({k:g})"] for k in cfg.q_knots], float)
                q.set(np.delete(lq, q.norm_idx))
                eta_v = par[["eta0", "eta1", "eta2", "eta3"]].to_numpy(float)
                model = qmodel.VolModel(g, q, eta_v, ctx.spec)
                col = f"{nm}_{s}_{tag}"
                out[f"target_{col}"] = sg * eta * U[:, m]
                out[f"achieved_{col}"] = qmodel.model_swaption_vols_bp(model, sw) - base
    out.to_csv(OUT / "H" / "H_vega_node_changes.csv", index=False)
    return out
