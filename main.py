import argparse
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent

ANALYSIS_MODULES = [
    "analysis",
    "consistency",
    "human_reliability",
    "error_analysis",
    "visualization"
]


def run_module(module, *args):

    command = [
        sys.executable,
        "-m",
        f"src.{module}",
        *args
    ]

    print("\n" + "=" * 70)
    print(f"Running: {' '.join(command[1:])}", flush=True)
    print("=" * 70, flush=True)

    try:
        subprocess.run(
            command,
            cwd=ROOT,
            check=True
        )

    except subprocess.CalledProcessError as error:
        raise SystemExit(
            f"Pipeline stopped at {module}. "
            f"Exit code: {error.returncode}"
        )


def require_files(paths):

    missing = [
        str(path)
        for path in paths
        if not path.is_file()
    ]

    if missing:
        raise SystemExit(
            "Missing required files:\n"
            + "\n".join(missing)
        )


def load_config():

    config_path = ROOT / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def main():

    parser = argparse.ArgumentParser(
        description="ELLIPSE Essay Scoring Pipeline"
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument(
        "--full",
        action="store_true",
        help="Run the complete experiment and analysis."
    )

    mode.add_argument(
        "--analysis-only",
        action="store_true",
        help="Regenerate results using saved predictions."
    )

    args = parser.parse_args()

    config = load_config()

    data = config["data"]

    development_path = ROOT / data["development_path"]
    test_path = ROOT / data["test_path"]

    predictions = (
        ROOT
        / config["results"]["predictions"]
        / "held_out"
    )

    ratings_path = (
        ROOT
        / "data"
        / "human_ratings"
        / "ellipsis_raw_rater_scores_anon_all_essay.csv"
    )

    repeated_runs = config["experiment"]["repeated_runs"]

    print("=" * 70)
    print("ELLIPSE RUBRIC-AWARE ESSAY SCORING PIPELINE")
    print("=" * 70)

    if args.analysis_only:
        print("Mode: Analysis only")
        print("Using saved predictions.")
        print("Model inference disabled.")

    else:
        print("Mode: Full reproduction")

    print(f"Random seed: {config['project']['seed']}")
    print(f"Conditions: {config['experiment']['conditions']}")
    print(f"Number of runs: {repeated_runs}")

    # Check analysis modules and human ratings.
    required_files = [
        ROOT / "src" / f"{module}.py"
        for module in ANALYSIS_MODULES
    ]

    required_files.append(ratings_path)

    require_files(required_files)

    # Prepare data and run model inference only in full mode.
    if args.full:

        splits = [development_path, test_path]

        if (
            not any(path.exists() for path in splits)
            and not any(predictions.glob("*"))
        ):
            print("\nPreparing dataset...")

            require_files([
                ROOT / data["original_path"]
            ])

            run_module("data_loader")

        else:
            print("\nChecking existing dataset splits...")

        require_files(splits)

        for run_number in range(1, repeated_runs + 1):

            print(
                f"\nStarting experiment run "
                f"{run_number}/{repeated_runs}"
            )

            run_module(
                "experiment",
                "--run",
                str(run_number)
            )

    # Verify saved predictions before running analysis.
    analysis_inputs = [
        development_path,
        test_path,
        predictions / "final_sample.json"
    ]

    for run_number in range(1, repeated_runs + 1):

        run_dir = predictions / f"run_{run_number}"

        analysis_inputs.append(
            run_dir / "predictions.jsonl"
        )

        if run_number >= 2:
            analysis_inputs.append(
                run_dir / "manifest.json"
            )

    require_files(analysis_inputs)

    print("\nAll required input files are available.")

    # Regenerate statistical results and figures.
    for index, module in enumerate(ANALYSIS_MODULES, start=1):

        print(
            f"\nAnalysis stage "
            f"{index}/{len(ANALYSIS_MODULES)}"
        )

        run_module(module)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print(
        f"Evaluation results: "
        f"{ROOT / config['results']['evaluation'] / 'held_out'}"
    )

    print(
        f"Figures: "
        f"{ROOT / config['results']['figures']}"
    )


if __name__ == "__main__":
    main()