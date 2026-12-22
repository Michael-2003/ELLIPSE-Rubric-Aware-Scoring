import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import (
    load_dataset,
    CRITERIA,
    ID_COL,
    TEXT_COL
)

from src.analysis import (
    load_config,
    load_experiment_data
)


ROOT = Path(__file__).resolve().parents[1]


def load_error_data(config):

    human, scores, matched_ids = load_experiment_data(
        config
    )

    prediction_path = (
        ROOT
        / config["results"]["predictions"]
        / "held_out"
        / "run_1"
        / "predictions.jsonl"
    )

    with open(
        prediction_path,
        "r",
        encoding="utf-8"
    ) as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    predictions = {
        (str(record["essay_id"]), record["condition"]): record
        for record in records
        if record["status"] == "success"
    }

    conditions = config["experiment"]["conditions"]

    rows = []

    for index, essay_id in enumerate(matched_ids):

        for condition in conditions:

            record = predictions[
                (essay_id, condition)
            ]

            for column, criterion in enumerate(CRITERIA):

                actual = human[index, column]

                predicted = scores[condition][index, column]

                result = record["scores"][criterion]

                error = predicted - actual

                rows.append({
                    "essay_id": essay_id,
                    "condition": condition,
                    "criterion": criterion,
                    "human_score": actual,
                    "predicted_score": predicted,
                    "error": error,
                    "absolute_error": abs(error),
                    "exact_match": error == 0,
                    "within_half_point": abs(error) <= 0.5,
                    "under_scored": error < 0,
                    "over_scored": error > 0,
                    "confidence": result.get("confidence"),
                    "justification": result.get(
                        "justification", ""
                    ),
                    "evidence": result.get("evidence", ""),
                    "evidence_check": (
                        record["evidence_checks"][criterion]
                    )
                })

    return pd.DataFrame(rows)


def criterion_analysis(data):

    summary = (
        data.groupby(
            ["condition", "criterion"],
            as_index=False
        )
        .agg(
            human_mean=("human_score", "mean"),
            predicted_mean=("predicted_score", "mean"),
            human_std=("human_score", "std"),
            predicted_std=("predicted_score", "std"),
            mae=("absolute_error", "mean"),
            bias=("error", "mean"),
            exact_agreement=("exact_match", "mean"),
            under_scoring_rate=("under_scored", "mean"),
            over_scoring_rate=("over_scored", "mean"),
            n_essays=("essay_id", "nunique")
        )
    )

    summary["std_ratio"] = (
        summary["predicted_std"]
        / summary["human_std"]
    )

    return summary


def score_level_analysis(data):

    # Group predictions by their human reference score.
    return (
        data.groupby(
            ["condition", "human_score"],
            as_index=False
        )
        .agg(
            predicted_mean=("predicted_score", "mean"),
            mae=("absolute_error", "mean"),
            bias=("error", "mean"),
            exact_agreement=("exact_match", "mean"),
            under_scoring_rate=("under_scored", "mean"),
            over_scoring_rate=("over_scored", "mean"),
            n_predictions=("essay_id", "size"),
            n_essays=("essay_id", "nunique")
        )
        .sort_values(
            ["condition", "human_score"]
        )
    )


def essay_analysis(data):

    return (
        data.groupby(
            ["condition", "essay_id"],
            as_index=False
        )
        .agg(
            human_mean=("human_score", "mean"),
            predicted_mean=("predicted_score", "mean"),
            mae=("absolute_error", "mean"),
            bias=("error", "mean"),
            maximum_error=("absolute_error", "max"),
            exact_agreement=("exact_match", "mean")
        )
        .sort_values(
            ["condition", "mae"],
            ascending=[True, False]
        )
    )


def evidence_analysis(data):

    summary = (
        data.groupby(
            ["condition", "criterion", "evidence_check"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    categories = [
        "exact_match",
        "not_verbatim",
        "missing"
    ]

    for category in categories:

        if category not in summary.columns:
            summary[category] = 0

    summary["total"] = summary[categories].sum(axis=1)

    summary["validity_rate"] = (
        summary["exact_match"]
        / summary["total"]
    )

    return summary


def create_manual_review(data, config, output_dir):

    review_path = output_dir / "manual_evidence_review.csv"

    # Avoid overwriting previously completed annotations.
    if review_path.exists():

        print("\nExisting manual review preserved.")
        return

    seed = config["project"]["seed"]

    conditions = config["experiment"]["conditions"]

    # Select the same essay-criterion pairs for all conditions.
    sample = (
        data[data["condition"] == conditions[0]]
        .groupby("criterion", group_keys=False)
        .sample(n=3, random_state=seed)
    )

    keys = sample[
        ["essay_id", "criterion"]
    ]

    review = data.merge(
        keys,
        on=["essay_id", "criterion"],
        how="inner",
        validate="many_to_one"
    )

    held_out = load_dataset(
        ROOT / config["data"]["test_path"]
    )

    held_out[ID_COL] = held_out[ID_COL].astype(str)

    essays = held_out[
        [ID_COL, TEXT_COL]
    ].rename(
        columns={
            ID_COL: "essay_id",
            TEXT_COL: "essay_text"
        }
    )

    review = review.merge(
        essays,
        on="essay_id",
        how="left",
        validate="many_to_one"
    )

    review = review[
        [
            "essay_id",
            "condition",
            "criterion",
            "predicted_score",
            "justification",
            "evidence",
            "evidence_check",
            "essay_text"
        ]
    ].copy()

    review = review.sample(
        frac=1,
        random_state=seed
    ).reset_index(drop=True)

    review["supports_justification"] = ""
    review["supports_score"] = ""
    review["review_notes"] = ""

    review.to_csv(
        review_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nManual review records: {len(review)}")


def main():

    config = load_config()

    output_dir = (
        ROOT
        / config["results"]["evaluation"]
        / "held_out"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("ELLIPSE ERROR ANALYSIS")
    print("=" * 70)

    data = load_error_data(config)

    print(f"Matched essays: {data['essay_id'].nunique()}")
    print(f"Criterion predictions: {len(data)}")

    criterion = criterion_analysis(data)

    score_level = score_level_analysis(data)

    essays = essay_analysis(data)

    evidence = evidence_analysis(data)

    worst_essays = (
        essays.groupby("condition")
        .head(10)
    )

    criterion.to_csv(
        output_dir / "criterion_errors.csv",
        index=False
    )

    score_level.to_csv(
        output_dir / "score_level_errors.csv",
        index=False
    )

    essays.to_csv(
        output_dir / "essay_errors.csv",
        index=False
    )

    worst_essays.to_csv(
        output_dir / "worst_essays.csv",
        index=False
    )

    evidence.to_csv(
        output_dir / "evidence_analysis.csv",
        index=False
    )

    print("\nCriterion-level errors:")

    print(
        criterion.round(4).to_string(index=False)
    )

    print("\nScore-level errors:")

    print(
        score_level.round(4).to_string(index=False)
    )

    print("\nFive largest essay errors per condition:")

    print(
        essays.groupby("condition")
        .head(5)
        .round(4)
        .to_string(index=False)
    )

    print("\nEvidence validation:")

    print(
        evidence.round(4).to_string(index=False)
    )

    print("\nOverall scoring bias:")

    overall = (
        data.groupby("condition")
        .agg(
            mae=("absolute_error", "mean"),
            bias=("error", "mean"),
            exact_agreement=("exact_match", "mean"),
            under_scoring_rate=("under_scored", "mean"),
            over_scoring_rate=("over_scored", "mean")
        )
    )

    print(
        overall.round(4).to_string()
    )

    create_manual_review(
        data,
        config,
        output_dir
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()