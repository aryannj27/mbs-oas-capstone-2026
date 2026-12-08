"""Plot the historical PCA loadings used to construct the market-model directions."""

import matplotlib.pyplot as plt

from rates_engine.config import Config
from rates_engine.initialize import curve_history
from rates_engine.model import LMM_GRID, SMM_GRID, historical_pca

from .frozen_weight_accuracy import FIGURES


def run(figures):
    grid, history = curve_history(Config())
    panels = [
        ("Quarterly forwards", historical_pca(grid, history, LMM_GRID, smm=False)),
        ("Co-terminal swap rates", historical_pca(grid, history, SMM_GRID, smm=True)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), sharey=True, layout="constrained")
    colors = ("#285c83", "#c86735", "#4c7867")
    for ax, (title, (starts, loadings, _)) in zip(axes, panels, strict=True):
        ax.axhline(0, color="#808080", linewidth=0.7)
        for pc, (values, color) in enumerate(zip(loadings.T, colors, strict=True), start=1):
            ax.plot(starts, values, color=color, label=f"PC{pc}", linewidth=1.7)
        ax.set(title=title, xlabel="Reset maturity (years)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Historical PCA loading")
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "historical_pca_loadings.pdf", bbox_inches="tight")
    plt.close(fig)

    return panels, history


def main():
    panels, history = run(FIGURES)
    print(f"{len(history)} curves from {min(history)} through {max(history)}")
    print("PC,forwards_variance_pct,swap_rates_variance_pct")
    for pc, (forwards_share, swaps_share) in enumerate(zip(panels[0][1][2], panels[1][1][2], strict=True), start=1):
        print(f"{pc},{100 * forwards_share:.6f},{100 * swaps_share:.6f}")


if __name__ == "__main__":
    main()
