"""Compare independent Monte Carlo Jacobians at the saved dense V3 fits."""

import argparse
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

from rates_engine._calibration import empty_fit, market_inputs
from rates_engine._simulation import PricingRun
from rates_engine.config import Config, ROOT, STEPS_PER_YEAR
from rates_engine.curve import AnnualCurve, forwards
from rates_engine.initialize import shock_cache
from rates_engine.model import LMM, LMM_GRID, SMM, SMM_GRID, pc1_only_directions

if __package__:
    from .dense_surface_calibration import HOLDOUT_LABELS, load_dense_quotes
    from .rates_engine_calibration import PARAMETERS, mc_normal_jacobian, plot_singular_values, write_csv
else:
    from dense_surface_calibration import HOLDOUT_LABELS, load_dense_quotes
    from rates_engine_calibration import PARAMETERS, mc_normal_jacobian, plot_singular_values, write_csv

MODEL_TYPES = {"LMM": (LMM, LMM_GRID), "SMM": (SMM, SMM_GRID)}


def top_parameter_loadings(family, version, parameters, singular_values, directions):
    rows = []
    for rank, (singular_value, direction) in enumerate(zip(singular_values[:5], directions[:5], strict=True), 1):
        order = np.argsort(-np.abs(direction), kind="stable")[:5]
        orientation = np.sign(direction[order[0]])
        for loading_rank, index in enumerate(order, 1):
            rows.append(dict(model=family, version=version, singular_value_rank=rank,
                             singular_value=singular_value, loading_rank=loading_rank,
                             parameter=parameters[index], loading=orientation * direction[index],
                             absolute_loading=abs(direction[index])))
    return rows


def restore_model(family, entry, config, training):
    cls, grid = MODEL_TYPES[family]
    smm = cls is SMM
    curve, contracts, excluded, historical = market_inputs(config, training, grid, smm=smm)
    if entry.get("factor_count") == 1:
        historical = pc1_only_directions(historical)
    labels = [item.quote.label for item in contracts]
    if excluded or labels != entry["quotes"]:
        raise ValueError(f"{family} reconstructed instruments differ from the saved dense fit")
    parameters = entry["parameters"]
    if parameters.keys() != set(PARAMETERS):
        raise ValueError(f"Unexpected parameter names in the {family} dense fit")
    values = np.array([parameters[name] for name in PARAMETERS])
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite parameters in the {family} dense fit")
    initial = AnnualCurve(curve, grid[:-1]).initial_rates if smm else forwards(curve, grid)
    return cls(grid, curve, initial, historical, values, empty_fit(contracts, excluded))


def run_experiment(surface, cache, output, config=Config()):
    training, _ = load_dense_quotes(surface)
    labels = [quote.label for quote in training]
    entries = {}
    for family in MODEL_TYPES:
        path = cache / f"{family.lower()}_v3_dense_S0.json"
        entry = json.loads(path.read_text(encoding="utf-8"))
        if ((entry["model"], entry["version"], entry["scenario"]) != (family, "V3", "S0")
                or entry["market_surface"] != surface.name or not entry["converged"]
                or entry["quotes"] != labels or entry["holdouts"] != list(HOLDOUT_LABELS)):
            raise ValueError(f"Cache is inconsistent with the dense experiment: {path}")
        entries[family] = entry

    settings = {(e["valuation_date"], e["history_start"], e["calibration_seed"],
                 e["calibration_pairs"], e["first_validation_pair"], e["last_validation_pair"])
                for e in entries.values()}
    if len(settings) != 1:
        raise ValueError("The V3 fits must share the valuation date and Monte Carlo split")
    valuation_date, history_start, seed, calibration_pairs, first, last = settings.pop()
    if not 0 < calibration_pairs < first < last <= config.shock_pairs:
        raise ValueError("Expected a disjoint validation range within the shock cache")
    config = replace(config, valuation_date=date.fromisoformat(valuation_date),
                     history_start=date.fromisoformat(history_start), shock_seed=seed)
    normals, pair_ids = shock_cache(config)
    draws = normals[first - 1:last]
    if int(pair_ids[first - 1]) != first or int(pair_ids[last - 1]) != last:
        raise ValueError("Shock cache pair IDs differ from the dense validation run")

    output.mkdir(parents=True, exist_ok=True)
    spectra, loadings, timings = {}, [], []
    for family, entry in entries.items():
        name = f"{family} V3"
        print(f"{name} | MC Jacobian for {len(labels)} quotes on {len(draws):,} antithetic pairs", flush=True)
        model = restore_model(family, entry, config, training)
        run = PricingRun(model, STEPS_PER_YEAR)
        jacobian, evaluations, elapsed = mc_normal_jacobian(model, run, draws, config, name)
        write_csv(output / f"{family.lower()}_v3_normal_vol_jacobian.csv", [
            dict(quote=label, **dict(zip(PARAMETERS, row, strict=True)))
            for label, row in zip(labels, jacobian, strict=True)
        ])
        _, singular_values, directions = np.linalg.svd(jacobian, full_matrices=False)
        spectra[name] = singular_values
        loadings.extend(top_parameter_loadings(family, "V3", PARAMETERS, singular_values, directions))
        timings.append(dict(model=family, version="V3", quotes=len(labels), parameter_columns=len(PARAMETERS),
                            mc_repricings=evaluations, seconds=elapsed, pricing_pairs=len(draws),
                            first_pair_id=first, last_pair_id=last))
        print(f"  {name} | saved full Jacobian in {elapsed:.1f}s", flush=True)

    write_csv(output / "singular_values.csv", [
        {"rank": row + 1, **{name: values[row] for name, values in spectra.items()}}
        for row in range(len(PARAMETERS))
    ])
    write_csv(output / "top_parameter_loadings.csv", loadings)
    write_csv(output / "run_diagnostics.csv", timings)
    plot_singular_values(spectra, output / "top_10_singular_values.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", type=Path, default=ROOT / "data" / "USD_SOFR_ATM_Normal_Vol_2026-08-31.csv")
    parser.add_argument("--cache", type=Path, default=ROOT / "outputs" / "rates_model_caches")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "dense_surface_jacobians")
    args = parser.parse_args()
    run_experiment(args.surface, args.cache, args.output)


if __name__ == "__main__":
    main()
