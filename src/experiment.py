import argparse
import json
import random
import hashlib
from pathlib import Path

import yaml
import pandas as pd
from tqdm import tqdm

from src.data_loader import (
    load_dataset,
    ID_COL,
    TEXT_COL
)

from src.scorer import Scorer

from src.evaluation import (
    evaluate_predictions,
    evaluate_baseline
)


ROOT = Path(__file__).resolve().parents[1]


def load_config():

    path = ROOT / "config.yaml"

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load_predictions(path):

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def save_prediction(path, result):

    with open(path, "a", encoding="utf-8") as file:

        file.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )

        file.flush()


def prepare_manifest(config, scorer, sample, output_dir, seed):

    models = scorer.model_client.client.list().models

    model_name = scorer.model_client.model_name

    model_digest = next(
        (
            model.digest
            for model in models
            if model.model == model_name
        ),
        None
    )

    if model_digest is None:
        raise RuntimeError(
            "Could not identify model digest."
        )

    manifest = {
        "model": model_name,
        "model_digest": model_digest,
        "seed": seed,
        "conditions": config["experiment"]["conditions"],
        "sample_size": len(sample),
        "essay_ids": sample[ID_COL].astype(str).tolist(),

        "config_hash": file_hash(
            ROOT / "config.yaml"
        ),

        "rubric_hash": file_hash(
            ROOT / config["rubric"]["path"]
        ),

        "prompt_hash": file_hash(
            ROOT / config["prompts"]["system_prompt_path"]
        ),

        "development_data_hash": file_hash(
            ROOT / config["data"]["development_path"]
        ),

        "test_data_hash": file_hash(
            ROOT / config["data"]["test_path"]
        )
    }

    manifest_path = output_dir / "manifest.json"

    if manifest_path.exists():

        previous = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if previous != manifest:

            raise RuntimeError(
                "Experiment settings have changed. "
                "Use a new output directory."
            )

    else:

        manifest_path.write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8"
        )


def run_experiment(sample, scorer, conditions, seed, output_dir):

    prediction_path = output_dir / "predictions.jsonl"

    sample_ids = set(
        sample[ID_COL].astype(str)
    )

    # Only use predictions belonging to the selected sample.
    results = [
        result
        for result in load_predictions(prediction_path)
        if str(result["essay_id"]) in sample_ids
        and result["condition"] in conditions
    ]

    completed = {
        (str(result["essay_id"]), result["condition"])
        for result in results
    }

    if len(completed) != len(results):

        raise RuntimeError(
            "Duplicate prediction records were found."
        )

    rng = random.Random(seed)

    total_requests = len(sample) * len(conditions)

    print(f"\nTotal requests: {total_requests}")
    print(f"Already recorded: {len(completed)}")
    print(f"Remaining requests: {total_requests - len(completed)}")

    try:

        with tqdm(
            total=total_requests,
            initial=len(completed),
            desc="Scoring essays",
            unit="request"
        ) as progress:

            for _, row in sample.iterrows():

                essay_id = str(row[ID_COL])
                essay = row[TEXT_COL]

                # Randomize the condition order for each essay.
                order = list(conditions)
                rng.shuffle(order)

                for condition in order:

                    key = (essay_id, condition)

                    if key in completed:
                        continue

                    progress.set_postfix(
                        essay=essay_id,
                        condition=condition
                    )

                    try:

                        result = scorer.score_essay(
                            essay=essay,
                            condition=condition,
                            essay_id=essay_id,
                            seed=seed
                        )

                    except Exception as error:

                        result = {
                            "essay_id": essay_id,
                            "condition": condition,
                            "status": "error",
                            "scores": None,
                            "seed": seed,
                            "validation_errors": [
                                str(error)
                            ]
                        }

                        tqdm.write(
                            f"Failed: {essay_id} - "
                            f"{condition}: {error}"
                        )

                    save_prediction(
                        prediction_path,
                        result
                    )

                    results.append(result)
                    completed.add(key)

                    progress.update(1)

    except KeyboardInterrupt:

        print("\n")
        print("=" * 65)
        print("EXPERIMENT INTERRUPTED")
        print("=" * 65)

        print(f"Recorded requests: {len(completed)}")
        print(f"Total requests: {total_requests}")
        print(f"Predictions saved to: {prediction_path}")
        print("Run the experiment again to resume.")

        raise SystemExit(130)

    return results


def evaluate_experiment(
    sample,
    development,
    results,
    conditions,
    output_dir
):

    all_metrics = []
    summary = []

    # Compare conditions using essays scored successfully by all.
    successful_ids = {}

    for condition in conditions:

        successful_ids[condition] = {
            str(result["essay_id"])
            for result in results
            if result["condition"] == condition
            and result["status"] == "success"
        }

    common_ids = set.intersection(
        *successful_ids.values()
    )

    matched_sample = sample[
        sample[ID_COL].astype(str).isin(common_ids)
    ].copy()

    print(
        f"\nMatched essays: "
        f"{len(matched_sample)}/{len(sample)}"
    )

    if matched_sample.empty:

        raise RuntimeError(
            "No essays were successfully scored "
            "by every condition."
        )

    for condition in conditions:

        condition_results = [
            result
            for result in results
            if result["condition"] == condition
            and result["status"] == "success"
        ]

        matched_results = [
            result
            for result in condition_results
            if str(result["essay_id"]) in common_ids
        ]

        metrics, _ = evaluate_predictions(
            matched_sample,
            matched_results
        )

        metrics.insert(
            0,
            "condition",
            condition
        )

        all_metrics.append(metrics)

        evidence_rate = sum(
            result["evidence_validity_rate"]
            for result in matched_results
        ) / len(matched_results)

        average_latency = sum(
            result["latency_seconds"]
            for result in matched_results
        ) / len(matched_results)

        summary.append({
            "condition": condition,

            "macro_qwk": metrics["qwk"].mean(
                skipna=False
            ),

            "macro_mae": metrics["mae"].mean(),

            "coverage": (
                len(condition_results) / len(sample)
            ),

            "evidence_rate": evidence_rate,

            "mean_latency_seconds": average_latency,

            "evaluated_essays": len(matched_sample)
        })

    # Calculate baseline using development-set human scores.
    baseline_metrics, baseline_scores = evaluate_baseline(
        development,
        matched_sample
    )

    baseline_metrics.insert(
        0,
        "condition",
        "Baseline"
    )

    all_metrics.append(baseline_metrics)

    summary.append({
        "condition": "Baseline",

        "macro_qwk": baseline_metrics["qwk"].mean(
            skipna=False
        ),

        "macro_mae": baseline_metrics["mae"].mean(),

        "coverage": 1.0,

        "evidence_rate": None,

        "mean_latency_seconds": None,

        "evaluated_essays": len(matched_sample)
    })

    metrics_df = pd.concat(
        all_metrics,
        ignore_index=True
    )

    summary_df = pd.DataFrame(summary)

    metrics_df.to_csv(
        output_dir / "criterion_metrics.csv",
        index=False
    )

    summary_df.to_csv(
        output_dir / "summary.csv",
        index=False
    )

    print("\nBaseline scores:")
    print(baseline_scores)

    print("\nPer-criterion results:")
    print(metrics_df.round(4).to_string(index=False))

    print("\nExperiment summary:")
    print(summary_df.round(4).to_string(index=False))

    print(f"\nResults saved to: {output_dir}")

    return summary_df


def main():

    parser = argparse.ArgumentParser(
        description="ELLIPSE held-out experiment"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of held-out essays."
    )

    parser.add_argument(
        "--run",
        type=int,
        default=1,
        help="Experiment run number."
    )

    args = parser.parse_args()

    config = load_config()

    experiment = config["experiment"]

    base_seed = config["project"]["seed"]

    if not 1 <= args.run <= experiment["repeated_runs"]:
        parser.error("Invalid experiment run number.")

    seed = base_seed + args.run - 1

    development = load_dataset(
        ROOT / config["data"]["development_path"]
    )

    held_out = load_dataset(
        ROOT / config["data"]["test_path"]
    )

    # Check for possible data leakage between the two sets.
    development_ids = set(
        development[ID_COL].astype(str)
    )

    test_ids = set(
        held_out[ID_COL].astype(str)
    )

    if development_ids.intersection(test_ids):

        raise RuntimeError(
            "Development and held-out datasets overlap."
        )

    if held_out[ID_COL].duplicated().any():

        raise RuntimeError(
            "Duplicate essay IDs found in the held-out dataset."
        )

    # Keep the same randomized essay order across all runs.
    ordered_test = held_out.sample(
        frac=1,
        random_state=base_seed
    ).reset_index(drop=True)

    configured_size = experiment["test_sample_size"]

    if configured_size is not None:

        if not 1 <= configured_size <= len(ordered_test):

            raise ValueError(
                "Invalid configured test sample size."
            )

        ordered_test = ordered_test.iloc[
            :configured_size
        ].copy()

    conditions = experiment["conditions"]

    results_dir = (
        ROOT
        / config["results"]["predictions"]
        / "held_out"
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    final_sample_path = (
        results_dir / "final_sample.json"
    )

    # First run: evaluate the main held-out sample.
    if args.run == 1:

        manifest_sample = ordered_test

        if final_sample_path.exists():

            final_ids = json.loads(
                final_sample_path.read_text(
                    encoding="utf-8"
                )
            )

            sample_size = len(final_ids)

            if (
                args.limit is not None
                and args.limit != sample_size
            ):

                raise RuntimeError(
                    "The final evaluation sample "
                    "is already fixed."
                )

            sample = ordered_test.iloc[
                :sample_size
            ].copy()

            if (
                sample[ID_COL].astype(str).tolist()
                != final_ids
            ):

                raise RuntimeError(
                    "The final sample has changed."
                )

        else:

            sample_size = (
                args.limit
                if args.limit is not None
                else len(ordered_test)
            )

            if not 1 <= sample_size <= len(ordered_test):

                parser.error(
                    "Invalid test sample size."
                )

            sample = ordered_test.iloc[
                :sample_size
            ].copy()

    # Additional runs: use the same fixed subset.
    else:

        if args.limit is not None:

            parser.error(
                "--limit can only be used for run 1."
            )

        if not final_sample_path.exists():

            raise RuntimeError(
                "Complete the first experiment "
                "before starting repeated runs."
            )

        final_ids = json.loads(
            final_sample_path.read_text(
                encoding="utf-8"
            )
        )

        final_sample = ordered_test.iloc[
            :len(final_ids)
        ].copy()

        if (
            final_sample[ID_COL].astype(str).tolist()
            != final_ids
        ):

            raise RuntimeError(
                "The final sample has changed."
            )

        repeated_size = min(
            experiment["repeated_sample_size"],
            len(final_sample)
        )

        sample = final_sample.iloc[
            :repeated_size
        ].copy()

        manifest_sample = sample

    output_dir = (
        results_dir / f"run_{args.run}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    scorer = Scorer()

    scorer.model_client.check_connection()

    # Verify that repeated runs use the original configuration.
    if args.run > 1:

        first_run_dir = results_dir / "run_1"

        if not (first_run_dir / "manifest.json").exists():

            raise RuntimeError(
                "First run manifest is missing."
            )

        prepare_manifest(
            config,
            scorer,
            ordered_test,
            first_run_dir,
            base_seed
        )

    prepare_manifest(
        config,
        scorer,
        manifest_sample,
        output_dir,
        seed
    )

    print("=" * 65)
    print("ELLIPSE HELD-OUT EXPERIMENT")
    print("=" * 65)

    print(f"Model: {scorer.model_client.model_name}")
    print(f"Development essays: {len(development)}")
    print(f"Available held-out essays: {len(held_out)}")
    print(f"Evaluation sample: {len(sample)}")
    print(f"Conditions: {conditions}")
    print(f"Experiment run: {args.run}")
    print(f"Model seed: {seed}")
    print(f"Output directory: {output_dir}")

    results = run_experiment(
        sample,
        scorer,
        conditions,
        seed,
        output_dir
    )

    # Record the final sample before examining the results.
    if args.run == 1 and not final_sample_path.exists():

        final_sample_path.write_text(
            json.dumps(
                sample[ID_COL].astype(str).tolist(),
                indent=2
            ),
            encoding="utf-8"
        )

    evaluate_experiment(
        sample,
        development,
        results,
        conditions,
        output_dir
    )


if __name__ == "__main__":
    main()