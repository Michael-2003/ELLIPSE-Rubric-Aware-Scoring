import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from src.data_loader import (
    load_dataset,
    CRITERIA,
    ID_COL,
    VALID_SCORES
)

from src.evaluation import (
    calculate_qwk,
    calculate_mae,
    build_mean_baseline
)


ROOT = Path(__file__).resolve().parents[1]


def load_config():

    with open(
        ROOT / "config.yaml",
        "r",
        encoding="utf-8"
    ) as file:

        return yaml.safe_load(file)


def load_experiment_data(config):

    development = load_dataset(
        ROOT / config["data"]["development_path"]
    )

    held_out = load_dataset(
        ROOT / config["data"]["test_path"]
    )

    held_out[ID_COL] = held_out[ID_COL].astype(str)

    if held_out[ID_COL].duplicated().any():
        raise ValueError("Duplicate held-out essay IDs.")

    results_dir = (
        ROOT
        / config["results"]["predictions"]
        / "held_out"
    )

    with open(
        results_dir / "final_sample.json",
        "r",
        encoding="utf-8"
    ) as file:

        final_ids = [str(value) for value in json.load(file)]

    prediction_path = (
        results_dir / "run_1" / "predictions.jsonl"
    )

    with open(prediction_path, "r", encoding="utf-8") as file:

        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    conditions = config["experiment"]["conditions"]

    predictions = {}

    for condition in conditions:

        rows = []

        for record in records:

            if record["condition"] != condition:
                continue

            if record["status"] != "success":
                continue

            row = {
                ID_COL: str(record["essay_id"])
            }

            for criterion in CRITERIA:

                row[criterion] = (
                    record["scores"][criterion]["score"]
                )

            rows.append(row)

        if not rows:
            raise ValueError(
                f"No valid predictions for {condition}."
            )

        frame = pd.DataFrame(rows)

        if frame[ID_COL].duplicated().any():
            raise ValueError(
                f"Duplicate predictions for {condition}."
            )

        predictions[condition] = frame.set_index(ID_COL)

    # Use the same essays for all condition comparisons.
    common_ids = set(final_ids)

    for condition in conditions:

        common_ids &= set(
            predictions[condition].index
        )

    matched_ids = [
        essay_id
        for essay_id in final_ids
        if essay_id in common_ids
    ]

    if not matched_ids:
        raise ValueError("No matched essays found.")

    human = (
        held_out
        .set_index(ID_COL)
        .loc[matched_ids, CRITERIA]
        .to_numpy(dtype=float)
    )

    scores = {}

    for condition in conditions:

        scores[condition] = (
            predictions[condition]
            .loc[matched_ids, CRITERIA]
            .to_numpy(dtype=float)
        )

    baseline = build_mean_baseline(development)

    scores["Baseline"] = np.tile(
        [baseline[criterion] for criterion in CRITERIA],
        (len(matched_ids), 1)
    )

    for values in [human, *scores.values()]:

        if not np.isin(values, list(VALID_SCORES)).all():
            raise ValueError("Invalid score values found.")

    return human, scores, matched_ids


def calculate_metrics(human, predicted):

    # The quadratic weights cancel when calculating
    # the ratio of observed and expected squared errors.
    observed = np.mean(
        (human - predicted) ** 2,
        axis=0
    )

    expected = (
        np.var(human, axis=0)
        + np.var(predicted, axis=0)
        + (
            human.mean(axis=0)
            - predicted.mean(axis=0)
        ) ** 2
    )

    qwk = 1 - np.divide(
        observed,
        expected,
        out=np.full_like(observed, np.nan),
        where=expected > 0
    )

    mae = np.mean(
        np.abs(human - predicted),
        axis=0
    )

    # Append the macro-average after the six criteria.
    qwk = np.append(qwk, qwk.mean())
    mae = np.append(mae, mae.mean())

    return np.array([qwk, mae])


def verify_metrics(human, scores):

    # Check the faster implementation against evaluation.py.
    for condition, predicted in scores.items():

        calculated = calculate_metrics(
            human,
            predicted
        )

        for index, criterion in enumerate(CRITERIA):

            reference_qwk = calculate_qwk(
                human[:, index],
                predicted[:, index]
            )

            reference_mae = calculate_mae(
                human[:, index],
                predicted[:, index]
            )

            if not np.isclose(
                calculated[0, index],
                reference_qwk
            ):

                raise ValueError(
                    f"QWK mismatch: {condition}, {criterion}"
                )

            if not np.isclose(
                calculated[1, index],
                reference_mae
            ):

                raise ValueError(
                    f"MAE mismatch: {condition}, {criterion}"
                )

    print("Metric verification successful.")


def bootstrap_analysis(
    human,
    scores,
    iterations,
    seed
):

    rng = np.random.default_rng(seed)

    n = len(human)

    conditions = list(scores.keys())

    bootstrap = np.empty(
        (
            iterations,
            len(conditions),
            2,
            len(CRITERIA) + 1
        )
    )

    for iteration in tqdm(
        range(iterations),
        desc="Bootstrap resampling"
    ):

        # Resample whole essays to preserve paired predictions.
        indices = rng.integers(0, n, size=n)

        actual = human[indices]

        for index, condition in enumerate(conditions):

            predicted = scores[condition][indices]

            bootstrap[iteration, index] = (
                calculate_metrics(actual, predicted)
            )

    if not np.isfinite(bootstrap).all():

        raise ValueError(
            "Undefined metric in bootstrap samples."
        )

    return bootstrap


def confidence_interval(values, confidence_level):

    alpha = 1 - confidence_level

    return np.percentile(
        values,
        [
            100 * alpha / 2,
            100 * (1 - alpha / 2)
        ]
    )


def build_confidence_intervals(
    human,
    scores,
    bootstrap,
    confidence_level
):

    rows = []

    criteria = list(CRITERIA) + ["Macro"]

    for index, (condition, predicted) in enumerate(
        scores.items()
    ):

        observed = calculate_metrics(
            human,
            predicted
        )

        for metric_index, metric in enumerate(
            ["qwk", "mae"]
        ):

            for criterion_index, criterion in enumerate(
                criteria
            ):

                values = bootstrap[
                    :,
                    index,
                    metric_index,
                    criterion_index
                ]

                lower, upper = confidence_interval(
                    values,
                    confidence_level
                )

                rows.append({
                    "condition": condition,
                    "criterion": criterion,
                    "metric": metric,
                    "estimate": observed[
                        metric_index,
                        criterion_index
                    ],
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "n_essays": len(human)
                })

    return pd.DataFrame(rows)


def paired_permutation_test(
    human,
    first,
    second,
    iterations,
    rng
):

    first_metrics = calculate_metrics(
        human,
        first
    )[:, -1]

    second_metrics = calculate_metrics(
        human,
        second
    )[:, -1]

    observed_difference = (
        first_metrics - second_metrics
    )

    extreme_counts = np.zeros(2, dtype=int)

    for _ in range(iterations):

        # Swap the entire six-score prediction vector
        # between conditions for randomly selected essays.
        swap = rng.random(len(human)) < 0.5
        swap = swap[:, None]

        permuted_first = np.where(
            swap,
            second,
            first
        )

        permuted_second = np.where(
            swap,
            first,
            second
        )

        difference = (
            calculate_metrics(
                human,
                permuted_first
            )[:, -1]
            -
            calculate_metrics(
                human,
                permuted_second
            )[:, -1]
        )

        extreme_counts += (
            np.abs(difference)
            >= np.abs(observed_difference) - 1e-12
        )

    # Two-sided Monte Carlo permutation p-values.
    p_values = (
        extreme_counts + 1
    ) / (iterations + 1)

    return observed_difference, p_values


def holm_correction(p_values):

    p_values = np.asarray(
        p_values,
        dtype=float
    )

    order = np.argsort(p_values)

    adjusted = np.empty(len(p_values))

    running_max = 0.0

    for rank, index in enumerate(order):

        corrected = (
            len(p_values) - rank
        ) * p_values[index]

        running_max = max(
            running_max,
            corrected
        )

        adjusted[index] = min(
            running_max,
            1.0
        )

    return adjusted


def compare_conditions(
    human,
    scores,
    bootstrap,
    iterations,
    confidence_level,
    significance_level,
    seed
):

    rng = np.random.default_rng(seed)

    rows = []

    conditions = list(scores.keys())

    pairs = list(
        combinations(
            enumerate(conditions),
            2
        )
    )

    for (i, first), (j, second) in tqdm(
        pairs,
        desc="Paired significance tests"
    ):

        differences, p_values = paired_permutation_test(
            human,
            scores[first],
            scores[second],
            iterations,
            rng
        )

        for metric_index, metric in enumerate(
            ["qwk", "mae"]
        ):

            bootstrap_difference = (
                bootstrap[:, i, metric_index, -1]
                -
                bootstrap[:, j, metric_index, -1]
            )

            lower, upper = confidence_interval(
                bootstrap_difference,
                confidence_level
            )

            rows.append({
                "first_condition": first,
                "second_condition": second,
                "metric": metric,
                "effect_size": differences[metric_index],
                "ci_lower": lower,
                "ci_upper": upper,
                "p_value": p_values[metric_index]
            })

    comparisons = pd.DataFrame(rows)

    # Adjust comparisons separately for QWK and MAE.
    for metric in ["qwk", "mae"]:

        mask = comparisons["metric"] == metric

        comparisons.loc[
            mask,
            "adjusted_p_value"
        ] = holm_correction(
            comparisons.loc[mask, "p_value"]
        )

    comparisons["significant"] = (
        comparisons["adjusted_p_value"]
        < significance_level
    )

    return comparisons


def main():

    config = load_config()

    evaluation = config["evaluation"]

    iterations = evaluation["bootstrap_iterations"]

    confidence_level = evaluation["confidence_level"]

    significance_level = evaluation["significance_level"]

    seed = config["project"]["seed"]

    human, scores, matched_ids = load_experiment_data(
        config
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
    print("ELLIPSE STATISTICAL ANALYSIS")
    print("=" * 65)

    print(f"Matched essays: {len(matched_ids)}")
    print(f"Conditions: {list(scores.keys())}")
    print(f"Bootstrap iterations: {iterations}")
    print(f"Permutation iterations: {iterations}")
    print(f"Confidence level: {confidence_level}")
    print(f"Significance level: {significance_level}")

    verify_metrics(human, scores)

    bootstrap = bootstrap_analysis(
        human,
        scores,
        iterations,
        seed
    )

    intervals = build_confidence_intervals(
        human,
        scores,
        bootstrap,
        confidence_level
    )

    comparisons = compare_conditions(
        human,
        scores,
        bootstrap,
        iterations,
        confidence_level,
        significance_level,
        seed + 1
    )

    # Each row is one paired resample, shared across all conditions.
    # The last array position holds the average across the six criteria.
    samples = pd.DataFrame({"iteration": np.arange(1, len(bootstrap) + 1)})
    for i, condition in enumerate(scores):
        samples[f"{condition}_qwk"] = bootstrap[:, i, 0, -1]
        samples[f"{condition}_mae"] = bootstrap[:, i, 1, -1]
    samples.to_csv(output_dir / "bootstrap_samples.csv", index=False)

    intervals.to_csv(
        output_dir / "confidence_intervals.csv",
        index=False
    )

    comparisons.to_csv(
        output_dir / "pairwise_comparisons.csv",
        index=False
    )

    print("\nMacro-average confidence intervals:")

    macro = intervals[
        intervals["criterion"] == "Macro"
    ]

    print(
        macro.round(4).to_string(index=False)
    )

    print("\nPairwise statistical comparisons:")

    print(
        comparisons.round(4).to_string(index=False)
    )

    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()