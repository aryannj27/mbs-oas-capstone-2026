"""Shared matplotlib style (Agg backend). Every figure states units in its axis labels."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
C = ["#2a5d9f", "#d9822b", "#3c9a5f", "#a23b72", "#6b6b6b", "#b8a02a"]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
