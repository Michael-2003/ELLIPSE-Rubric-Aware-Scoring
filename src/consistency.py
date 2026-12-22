import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import (
    load_dataset,
    CRITERIA,
    ID_COL,
    VALID_SCORES
)

from src.analysis import (
    load_config,
    calculate_metrics
)


ROOT = Path(__file__).resolve().parents[1]


def load_run_predictions(run_dir, conditions):

    predictions = {
        condition: {}
        for condition in conditions
    }

    path = run_dir / "predictions.jsonl"

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            if record["status"] != "success":
                continue

            condition = record["condition"]

            if condition not in conditions:
                continue

            essay_id = str(record["essay_id"])

            if essay_id in predictions[condition]:

                raise ValueError(
                    f"Duplicate prediction: "
                    f"{essay_id}, {condition}"
                )

            scores = [
                record["scores"][criterion]["score"]
                for criterion in CRITERIA
            ]

            if not np.isin(
                scores,
                list(VALID_SCORES)
            ).all():

                raise ValueError(
                    f"Invalid score: {essay_id}"
                )

            predictions[condition][essay_id] = scores

    return predictions


def load_consistency_data(config):

    results_dir = (
        ROOT
        / config["results"]["predictions"]
        / "held_out"
    )

    conditions = config["experiment"]["conditions"]

    repeated_runs = config["experiment"]["repeated_runs"]

    predictions = {}

    for run in range(1, repeated_runs + 1):

        predictions[run] = load_run_predictions(
            results_dir / f"run_{run}",
            conditions
        )

    # Load the fixed repeated-run sample.
    manifest_path = (
        results_dir / "run_2" / "manifest.json"
    )

    with open(
        manifest_path,
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    selected_ids = [
        str(essay_id)
        for essay_id in manifest["essay_ids"]
    ]

    # Verify that the repeated runs used the same essays.
    for run in range(3, repeated_runs + 1):

        path = (
            results_dir
            / f"run_{run}"
            / "manifest.json"
        )

        with open(path, "r", encoding="utf-8") as file:
            manifest = json.load(file)

        run_ids = [
            str(essay_id)
            for essay_id in manifest["essay_ids"]
        ]

        if selected_ids != run_ids:

            raise ValueError(
                f"Sample mismatch in run {run}."
            )

    # Keep only essays scored under every condition
    # in every repeated run.
    matched_ids = [
        essay_id
        for essay_id in selected_ids
        if all(
            essay_id in predictions[run][condition]
            for run in predictions
            for condition in conditions
        )
    ]

    if not matched_ids:
        raise ValueError("No common essays found.")

    scores = {}

    for run in predictions:

        scores[run] = {}

        for condition in conditions:

            scores[run][condition] = np.asarray(
                [
                    predictions[run][condition][essay_id]
                    for essay_id in matched_ids
                ],
                dtype=float
            )

    held_out = load_dataset(
        ROOT / config["data"]["test_path"]
    )

    held_out[ID_COL] = held_out[ID_COL].astype(str)

    human = (
        held_out
        .set_index(ID_COL)
        .loc[matched_ids, CRITERIA]
        .to_numpy(dtype=float)
    )

    return human, scores, matched_ids, selected_ids


def compare_runs(scores, conditions):

    rows = []

    criteria = list(CRITERIA) + ["Macro"]

    run_pairs = list(
        combinations(scores.keys(), 2)
    )

    for condition in conditions:

        for first_run, second_run in run_pairs:

            first = scores[first_run][condition]
            second = scores[second_run][condition]

            metrics = calculate_metrics(
                first,
                second
            )

            absolute_difference = np.abs(
                first - second
            )

            exact = np.mean(
                first == second,
                axis=0
            )

            within_half = np.mean(
                absolute_difference <= 0.5,
                axis=0
            )

            exact = np.append(
                exact,
                exact.mean()
            )

            within_half = np.append(
                within_half,
                within_half.mean()
            )

            for index, criterion in enumerate(criteria):

                rows.append({
                    "condition": condition,
                    "first_run": first_run,
                    "second_run": second_run,
                    "criterion": criterion,
                    "qwk": metrics[0, index],
                    "mean_absolute_difference": metrics[1, index],
                    "exact_agreement": exact[index],
                    "within_half_point": within_half[index],
                    "n_essays": len(first)
                })

    return pd.DataFrame(rows)


def build_consistency_summary(
    pairwise_results,
    scores,
    conditions
):

    rows = []

    macro = pairwise_results[
        pairwise_results["criterion"] == "Macro"
    ]

    for condition in conditions:

        condition_metrics = macro[
            macro["condition"] == condition
        ]

        repeated_scores = np.stack(
            [
                scores[run][condition]
                for run in scores
            ]
        )

        # A score is fully consistent when all runs agree.
        score_range = np.ptp(
            repeated_scores,
            axis=0
        )

        rows.append({
            "condition": condition,

            "mean_pairwise_qwk": (
                condition_metrics["qwk"].mean(
                    skipna=False
                )
            ),

            "mean_absolute_difference": (
                condition_metrics[
                    "mean_absolute_difference"
                ].mean()
            ),

            "mean_exact_agreement": (
                condition_metrics[
                    "exact_agreement"
                ].mean()
            ),

            "mean_within_half_point": (
                condition_metrics[
                    "within_half_point"
                ].mean()
            ),

            "all_runs_exact_agreement": float(
                np.mean(score_range == 0)
            ),

            "mean_score_range": float(
                score_range.mean()
            ),

            "n_essays": repeated_scores.shape[1]
        })

    return pd.DataFrame(rows)


def evaluate_repeated_accuracy(
    human,
    scores,
    conditions
):

    rows = []

    criteria = list(CRITERIA) + ["Macro"]

    for run in scores:

        for condition in conditions:

            metrics = calculate_metrics(
                human,
                scores[run][condition]
            )

            for index, criterion in enumerate(criteria):

                rows.append({
                    "run": run,
                    "condition": condition,
                    "criterion": criterion,
                    "qwk": metrics[0, index],
                    "mae": metrics[1, index],
                    "n_essays": len(human)
                })

    return pd.DataFrame(rows)


def main():

    config = load_config()

    conditions = config["experiment"]["conditions"]

    human, scores, matched_ids, selected_ids = (
        load_consistency_data(config)
    )

    output_dir = (
        ROOT
        / config["results"]["evaluation"]
        / "held_out"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("ELLIPSE RUN-TO-RUN CONSISTENCY")
    print("=" * 65)

    print(f"Runs: {list(scores.keys())}")
    print(f"Conditions: {conditions}")

    print(
        f"Matched essays: "
        f"{len(matched_ids)}/{len(selected_ids)}"
    )

    pairwise = compare_runs(
        scores,
        conditions
    )

    summary = build_consistency_summary(
        pairwise,
        scores,
        conditions
    )

    accuracy = evaluate_repeated_accuracy(
        human,
        scores,
        conditions
    )

    pairwise.to_csv(
        output_dir / "consistency_pairwise.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "consistency_summary.csv",
        index=False
    )

    accuracy.to_csv(
        output_dir / "repeated_accuracy.csv",
        index=False
    )

    print("\nPairwise run comparisons:")

    print(
        pairwise[
            pairwise["criterion"] == "Macro"
        ].round(4).to_string(index=False)
    )

    print("\nConsistency summary:")

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nAccuracy on the common repeated sample:")

    print(
        accuracy[
            accuracy["criterion"] == "Macro"
        ].round(4).to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()