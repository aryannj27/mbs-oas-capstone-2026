"""Sobol and plain Monte Carlo variance, convergence, and timing experiments."""

from rates_engine.config import Config
from rates_research import efficient_simulation, simulation_speedup


def run(output):
    experiment = output / "efficient_simulation"
    settings = dict(seed=efficient_simulation.SEED, workers=Config.workers)
    efficient_simulation.run_experiment(experiment, output / "figures", **settings)
    simulation_speedup.run_experiment(experiment / "price_estimates.npz", experiment / "speedup_100k", **settings)
