"""All figures (matplotlib, Agg). Every figure states units in its axis labels."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#2a5d9f", "#d9822b", "#3c9a5f", "#a23b72", "#6b6b6b"]


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def forward_curve(T, L, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(T, 100 * L, marker="o", ms=3, color=COLORS[0])
    ax.set(xlabel="Forward start $T_i$ (years)", ylabel="$L_i(0)$ (%)",
           title="Initial six-month SOFR forwards $L(0;T_i,T_i+0.5)$")
    _save(fig, path)


def futures_fit(fut, curves: dict, path):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.scatter(fut.T_exp, fut.atm_vol_bp, color="k", zorder=5, label="Market ATM normal vol")
    for (name, (x, y)), c in zip(curves.items(), COLORS):
        ax.plot(x, y, color=c, label=name)
    ax.set(xlabel="Option expiry (years)", ylabel="ATM normal vol (bp/√yr)",
           title="SOFR futures options: market vs fitted ATM normal vol")
    ax.legend(fontsize=8)
    _save(fig, path)


def residual_bars(fut, resid: dict, path):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.8 / len(resid)
    x = np.arange(len(fut))
    for k, ((n, r), c) in enumerate(zip(resid.items(), COLORS)):
        ax.bar(x + k * w, r, w, label=n, color=c)
    ax.set_xticks(x + 0.4 - w / 2, fut.contract, rotation=45)
    ax.axhline(0, color="k", lw=0.6)
    ax.set(ylabel="Model − market (bp/√yr)", title="Futures-option residuals")
    ax.legend(fontsize=8)
    _save(fig, path)


def heat(M, T, title, path, vmin=None, vmax=None, cmap="viridis", label="correlation"):
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(M, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[T[0], T[-1] + 0.5, T[0], T[-1] + 0.5])
    ax.set(xlabel="Forward start (years)", ylabel="Forward start (years)", title=title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=label)
    _save(fig, path)


def heat_grid(mats: dict, T, path, vmin, vmax, suptitle):
    n = len(mats)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 3.9))
    axs = np.atleast_1d(axs)
    for ax, (name, M) in zip(axs, mats.items()):
        im = ax.imshow(M, origin="lower", vmin=vmin, vmax=vmax, cmap="viridis",
                       extent=[T[0], T[-1] + 0.5, T[0], T[-1] + 0.5])
        ax.set(title=name, xlabel="Forward start (y)", ylabel="Forward start (y)")
        ax.grid(False)
    fig.colorbar(im, ax=axs.tolist(), label="correlation", shrink=0.85)
    fig.suptitle(suptitle)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def pc_loadings(T, Q, lam, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    share = lam / lam.sum()
    for k, n in enumerate(["PC1 level", "PC2 slope", "PC3 curvature"]):
        ax.plot(T, Q[:, k], color=COLORS[k], label=f"{n} ({100 * share[k]:.1f}%)")
    ax.axhline(0, color="k", lw=0.6)
    ax.set(xlabel="Forward start (years)", ylabel="Eigenvector loading (unitless)",
           title="Historical forward-correlation PCs (daily absolute changes)")
    ax.legend(fontsize=8)
    _save(fig, path)


def scree(lam, path):
    s = 100 * lam[:10] / lam.sum()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(np.arange(1, 11), s, color=COLORS[0])
    ax.plot(np.arange(1, 11), np.cumsum(s), color=COLORS[1], marker="o", label="cumulative")
    ax.set(xlabel="Principal component", ylabel="Variance explained (%)", title="Scree: PCs 1–10")
    ax.legend(fontsize=8)
    _save(fig, path)


def vol_extrap(curves: dict, last_reset, path, ylabel, title):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for (n, (x, y)), c in zip(curves.items(), COLORS):
        ax.plot(x, y, color=c, label=n)
    ax.axvline(last_reset, ls="--", color="grey", lw=1, label=f"last futures reset ({last_reset:.2f}Y)")
    ax.set(xlabel="Years", ylabel=ylabel, title=title)
    ax.legend(fontsize=8)
    _save(fig, path)


def d_profile(prof, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(prof.d, prof.rmse_bp, marker="o", color=COLORS[0])
    ax[0].set(xlabel="Fixed asymptote d", ylabel="Futures RMSE (bp)", title="Profile fit over d")
    for col, c in zip(["g_0", "g_2", "g_10", "g_30"], COLORS):
        ax[1].plot(prof.d, prof[col], marker=".", color=c, label=col.replace("_", "(") + ")")
    ax[1].set(xlabel="Fixed asymptote d", ylabel="g(τ) (lognormal vol, decimal)",
              title="What moves when d moves")
    ax[1].legend(fontsize=8)
    _save(fig, path)


def swaption_heat(df_long, value_col, title, path, cmap="viridis", center=False, label="bp/√yr"):
    piv = df_long.pivot(index="Te", columns="tenor", values=value_col).sort_index().sort_index(axis=1)
    ins = df_long.pivot(index="Te", columns="tenor", values="inside").sort_index().sort_index(axis=1)
    M = piv.values
    fig, ax = plt.subplots(figsize=(6, 4.4))
    vmax = np.nanmax(np.abs(M)) if center else None
    im = ax.imshow(M, cmap=cmap, aspect="auto", vmin=-vmax if center else None, vmax=vmax)
    ax.set_xticks(range(M.shape[1]), [f"{t:g}Y" for t in piv.columns])
    ax.set_yticks(range(M.shape[0]), [f"{t:g}Y" for t in piv.index])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                outside = not bool(ins.values[i, j])
                ax.text(j, i, f"{M[i, j]:.1f}" + ("*" if outside else ""), ha="center", va="center", fontsize=7,
                        color="w" if not center else "k")
    ax.set(xlabel="Swap tenor", ylabel="Option expiry", title=title + "\n(* = expiry+tenor > 30Y, extrapolated)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=label)
    _save(fig, path)


def q_plot(results: dict, path):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    T = np.linspace(0, 30, 301)
    for (n, r), c in zip(results.items(), COLORS):
        ax.plot(T, r.q(T), color=c, label=n)
        ax.scatter(r.q.knots, np.exp(r.q.logq), color=c, s=12)
    ax.axhline(1, color="k", lw=0.5)
    ax.set(xlabel="Forward start T (years)", ylabel="q(T) (unitless, q(5Y)=1)", title="Calibrated maturity multiplier q(T)")
    ax.legend(fontsize=8)
    _save(fig, path)


def mc_compare(df, models, path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(df))
    ax.plot(x, df["Market"], "ko", label="Market")
    for k, m in enumerate(models):
        ax.plot(x, df[f"Rebonato {m}"], marker="s", ls="none", color=COLORS[k], mfc="none", label=f"Rebonato {m}")
        ax.errorbar(x, df[f"MC {m}"], yerr=df[f"MC {m} 2se"], fmt="^", color=COLORS[k], label=f"MC {m} (±2se)")
    ax.set_xticks(x, df.Swaption, rotation=60)
    ax.set(ylabel="ATM normal vol (bp/√yr)", title="Rebonato vs full Monte Carlo (cells with expiry+tenor ≤ 30Y)")
    ax.legend(fontsize=7, ncol=2)
    _save(fig, path)


def mc_convergence(conv, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, (m, g) in enumerate(conv[conv.test == "paths"].groupby("model")):
        ax[0].plot(g.n_paths, g.rmse_vs_market_bp, marker="o", color=COLORS[k], label=m)
    ax[0].set(xscale="log", xlabel="Paths", ylabel="MC RMSE vs market (bp)", title="Path-count convergence")
    for k, (m, g) in enumerate(conv[conv.test == "dt"].groupby("model")):
        ax[1].plot(g.dt, g.rmse_vs_market_bp, marker="o", color=COLORS[k], label=m)
    ax[1].set(xlabel="Time step (years)", ylabel="MC RMSE vs market (bp)", title="Time-step convergence")
    ax[1].invert_xaxis()
    for a in ax:
        a.legend(fontsize=8)
    _save(fig, path)


def eigen_shares(shares, path):
    s = shares[shares.model.str.endswith("(corr)")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(s))
    for k, col in enumerate(["PC1_%", "PC2_%", "PC3_%"]):
        ax.bar(x + 0.27 * k, s[col], 0.27, color=COLORS[k], label=col.replace("_%", ""))
    ax.set_xticks(x + 0.27, s.model.str.replace(" (corr)", ""))
    ax.set_yscale("log")
    ax.set(ylabel="Share of variance (%, log scale)", title="10Y–29.5Y block: eigenvalue shares of correlation")
    ax.legend(fontsize=8)
    _save(fig, path)


def longend_vol(vol, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for k, c in enumerate([c for c in vol.columns if c != "T" and "(inst.)" not in c]):
        ax.plot(vol["T"], vol[c], marker=".", color=COLORS[k % 5], label=c)
    ax.set(xlabel="Forward start (years)", ylabel="Absolute vol (bp/√yr)",
           title="10Y–30Y forwards: physical realized vs risk-neutral implied")
    ax.legend(fontsize=8)
    _save(fig, path)
