from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import (
    CRITERIA,
    ID_COL,
    VALID_SCORES
)

from src.analysis import (
    load_config,
    load_experiment_data,
    calculate_metrics,
    verify_metrics,
    bootstrap_analysis,
    build_confidence_intervals
)


ROOT = Path(__file__).resolve().parents[1]

RATINGS_PATH = (
    ROOT
    / "data"
    / "human_ratings"
    / "ellipsis_raw_rater_scores_anon_all_essay.csv"
)


def load_human_ratings(matched_ids):

    columns = [
        ID_COL,
        "Rater_1",
        "Rater_2"
    ]

    for criterion in CRITERIA:

        columns.extend([
            f"{criterion}_1",
            f"{criterion}_2"
        ])

    ratings = pd.read_csv(
        RATINGS_PATH,
        usecols=columns,
        dtype={ID_COL: str}
    )

    print(f"Raw rating records: {len(ratings)}")

    ratings[ID_COL] = (
        ratings[ID_COL].astype("string").str.strip()
    )

    # Retain only essays used in the main evaluation.
    ratings = ratings[
        ratings[ID_COL].isin(matched_ids)
    ].copy()

    if ratings[ID_COL].duplicated().any():

        raise ValueError(
            "Duplicate essay IDs in human ratings."
        )

    ratings = ratings.set_index(ID_COL)

    available_ids = [
        essay_id
        for essay_id in matched_ids
        if essay_id in ratings.index
    ]

    if not available_ids:
        raise ValueError(
            "No matching human ratings found."
        )

    ratings = ratings.loc[available_ids]

    first_columns = [
        f"{criterion}_1"
        for criterion in CRITERIA
    ]

    second_columns = [
        f"{criterion}_2"
        for criterion in CRITERIA
    ]

    first = (
        ratings[first_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )

    second = (
        ratings[second_columns]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=float)
    )

    # Require complete, valid ratings from both raters.
    valid = (
        np.isin(first, list(VALID_SCORES)).all(axis=1)
        & np.isin(second, list(VALID_SCORES)).all(axis=1)
    )

    distinct_raters = (
        ratings["Rater_1"].notna()
        & ratings["Rater_2"].notna()
        & (ratings["Rater_1"] != ratings["Rater_2"])
    ).to_numpy()

    valid = valid & distinct_raters

    valid_ids = [
        essay_id
        for essay_id, keep in zip(available_ids, valid)
        if keep
    ]

    print(f"Requested essays: {len(matched_ids)}")
    print(f"Matched rating IDs: {len(available_ids)}")
    print(f"Valid rating pairs: {len(valid_ids)}")

    print(
        f"Missing rating IDs: "
        f"{len(matched_ids) - len(available_ids)}"
    )

    print(
        f"Invalid rating pairs: "
        f"{len(available_ids) - len(valid_ids)}"
    )

    if not valid_ids:

        raise ValueError(
            "No valid human rating pairs."
        )

    return first[valid], second[valid], valid_ids


def check_reference_scores(first, second, reference):

    averages = (first + second) / 2

    rows = []

    for index, criterion in enumerate(CRITERIA):

        difference = np.abs(
            averages[:, index] - reference[:, index]
        )

        matches = np.isclose(difference, 0)

        rows.append({
            "criterion": criterion,
            "matching_scores": int(matches.sum()),
            "different_scores": int((~matches).sum()),
            "agreement_rate": float(matches.mean()),
            "mean_absolute_difference": float(
                difference.mean()
            ),
            "n_essays": len(first)
        })

    return pd.DataFrame(rows)


def calculate_human_agreement(first, second):

    metrics = calculate_metrics(
        first,
        second
    )

    difference = np.abs(first - second)

    rows = []

    for index, criterion in enumerate(CRITERIA):

        rows.append({
            "criterion": criterion,

            "qwk": metrics[0, index],

            "mae": metrics[1, index],

            "rater_1_mean": float(
                first[:, index].mean()
            ),

            "rater_2_mean": float(
                second[:, index].mean()
            ),

            "exact_agreement": float(
                np.mean(difference[:, index] == 0)
            ),

            "within_one_point": float(
                np.mean(difference[:, index] <= 1)
            ),

            "n_essays": len(first)
        })

    rows.append({
        "criterion": "Macro",

        "qwk": metrics[0, -1],

        "mae": metrics[1, -1],

        "rater_1_mean": float(first.mean()),

        "rater_2_mean": float(second.mean()),

        "exact_agreement": float(
            np.mean(difference == 0)
        ),

        "within_one_point": float(
            np.mean(difference <= 1)
        ),

        "n_essays": len(first)
    })

    return pd.DataFrame(rows)


def compare_with_model(
    reference,
    predictions,
    first,
    second
):

    criteria = list(CRITERIA) + ["Macro"]

    human_metrics = calculate_metrics(
        first,
        second
    )

    model_metrics = {
        condition: calculate_metrics(
            reference,
            predicted
        )
        for condition, predicted in predictions.items()
    }

    rows = []

    for index, criterion in enumerate(criteria):

        row = {
            "criterion": criterion,
            "human_qwk": human_metrics[0, index],
            "human_mae": human_metrics[1, index]
        }

        for condition, metrics in model_metrics.items():

            row[f"{condition}_qwk"] = (
                metrics[0, index]
            )

            row[f"{condition}_mae"] = (
                metrics[1, index]
            )

        row["n_essays"] = len(reference)

        rows.append(row)

    return pd.DataFrame(rows)


def main():

    config = load_config()

    evaluation = config["evaluation"]

    iterations = evaluation["bootstrap_iterations"]

    confidence = evaluation["confidence_level"]

    seed = config["project"]["seed"]

    print("=" * 70)
    print("ELLIPSE HUMAN INTER-RATER RELIABILITY")
    print("=" * 70)

    human, scores, matched_ids = (
        load_experiment_data(config)
    )

    first, second, valid_ids = (
        load_human_ratings(matched_ids)
    )

    # Align human and model predictions by essay ID.
    positions = {
        essay_id: index
        for index, essay_id in enumerate(matched_ids)
    }

    indices = [
        positions[essay_id]
        for essay_id in valid_ids
    ]

    reference = human[indices]

    predictions = {
        condition: values[indices]
        for condition, values in scores.items()
    }

    output_dir = (
        ROOT
        / config["results"]["evaluation"]
        / "held_out"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nChecking raw ratings against reference scores:")

    reference_check = check_reference_scores(
        first,
        second,
        reference
    )

    print(
        reference_check.round(4).to_string(index=False)
    )

    if reference_check["different_scores"].sum() > 0:

        print(
            "\nNote: Some raw rating averages differ "
            "from the released reference scores."
        )

    human_scores = {
        "Human": second
    }

    verify_metrics(
        first,
        human_scores
    )

    agreement = calculate_human_agreement(
        first,
        second
    )

    print("\nHuman inter-rater agreement:")

    print(
        agreement.round(4).to_string(index=False)
    )

    bootstrap = bootstrap_analysis(
        first,
        human_scores,
        iterations,
        seed
    )

    intervals = build_confidence_intervals(
        first,
        human_scores,
        bootstrap,
        confidence
    )

    print("\nHuman reliability confidence intervals:")

    print(
        intervals.round(4).to_string(index=False)
    )

    comparison = compare_with_model(
        reference,
        predictions,
        first,
        second
    )

    print("\nHuman and model agreement comparison:")

    print(
        comparison.round(4).to_string(index=False)
    )

    agreement.to_csv(
        output_dir / "human_reliability.csv",
        index=False
    )

    intervals.to_csv(
        output_dir / "human_confidence_intervals.csv",
        index=False
    )

    comparison.to_csv(
        output_dir / "human_model_comparison.csv",
        index=False
    )

    reference_check.to_csv(
        output_dir / "human_reference_check.csv",
        index=False
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()