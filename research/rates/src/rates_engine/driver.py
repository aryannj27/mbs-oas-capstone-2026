"""Command-line calibration and validation using the library API."""
import argparse
from dataclasses import asdict, replace
from datetime import date
import json
from math import sqrt
from pathlib import Path

from .config import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lmm", "smm", "both"), default="both")
    parser.add_argument("--date", type=date.fromisoformat, default=Config.valuation_date)
    parser.add_argument("--calibration-pairs", type=int, default=Config.calibration_pairs)
    parser.add_argument("--validation-pairs", type=int, default=Config.validation_pairs)
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--max-mc-evaluations", type=int, default=100)
    parser.add_argument("--early-stop", action="store_true",
                        help="Stop when normal-vol RMSE is below 1 bp and max absolute error is below 3 bp.")
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = replace(Config(), valuation_date=args.date, calibration_pairs=args.calibration_pairs,
                     validation_pairs=args.validation_pairs, workers=args.workers)
    reports = {}
    for model_name in (("lmm", "smm") if args.model == "both" else (args.model,)):
        if model_name == "lmm":
            from .lmm.calibrate import calibrate
            from .lmm.validation import validate

            model = calibrate(config, early_stop=args.early_stop)
        else:
            from .smm.calibrate import calibrate
            from .smm.validation import validate

            model = calibrate(config, max_mc_evaluations=args.max_mc_evaluations, early_stop=args.early_stop)
        validation = validate(model, config, refine=args.refine)
        errors = [float(vol) - item.quote.normal_vol
                  for vol, item in zip(model.fit.normal_volatilities, model.fit.instruments)]
        reports[model_name] = dict(parameters=model.parameters.tolist(), jacobian=model.jacobian.tolist(),
                                   fit_success=model.fit.success, fit_message=model.fit.message,
                                   fit_normal_vol_rmse_bp=10_000 * sqrt(sum(x*x for x in errors) / len(errors)),
                                   fit_max_abs_normal_vol_error_bp=10_000 * max(map(abs, errors)),
                                   early_stopped=model.fit.early_stopped,
                                   evaluations=model.fit.evaluations, excluded=model.fit.excluded,
                                   validation=asdict(validation))
        flags = sum(row["flagged"] for row in validation.bond_checks)
        print(f"{model_name.upper()}  validation RMSE {validation.normal_vol_rmse_bp:.3f} bp"
              f"  {flags}/{len(validation.bond_checks)} bond checks flagged"
              f"  fit success={model.fit.success}  early stop={model.fit.early_stopped}", flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
