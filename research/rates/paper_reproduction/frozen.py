"""Frozen-weight fits, independent Monte Carlo validation, and 100 matched starts."""

from rates_engine.config import Config
from rates_research import frozen_weight_accuracy, frozen_weight_start_sensitivity


def run(output):
    frozen_weight_accuracy.run_experiment(
        output / "frozen_weight_accuracy", output / "figures",
        seed=frozen_weight_accuracy.SEED, workers=Config.workers,
    )
    frozen_weight_start_sensitivity.run(output=output / "frozen_weight_start_sensitivity")
