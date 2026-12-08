"""Run the numerical experiments in the LMM and SMM working paper."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=("all", "frozen", "sobol", "calibration", "identification", "cms-spread"))
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper_reproduction",
                        help="Directory for generated tables, figures and intermediate results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    sys.path.insert(0, str(ROOT / "src"))

    from . import calibration, cms_spread, frozen, identification, sobol

    stages = {
        "frozen": frozen.run,
        "sobol": sobol.run,
        "calibration": calibration.run,
        "identification": identification.run,
        "cms-spread": cms_spread.run,
    }
    prerequisites = {
        "identification": ("calibration", output / calibration.DIRECTORY / "settings.json"),
        "cms-spread": ("identification", output / identification.FULL_FITS / "summary.csv"),
    }
    if args.stage in prerequisites:
        stage, prerequisite = prerequisites[args.stage]
        if not prerequisite.is_file():
            parser.error(f"Run the {stage} stage first with the same --output directory")
    selected = stages if args.stage == "all" else {args.stage: stages[args.stage]}
    for name, run in selected.items():
        print(f"Running {name} → {output}", flush=True)
        run(output)


if __name__ == "__main__":
    main()
