
import numpy as np
import pandas as pd

from sklearn.metrics import (
    cohen_kappa_score,
    mean_absolute_error
)

from src.data_loader import CRITERIA, ID_COL, VALID_SCORES


def calculate_qwk(human_scores, predicted_scores):

    human = np.asarray(human_scores, dtype=float)
    predicted = np.asarray(predicted_scores, dtype=float)

    if not np.isin(human, VALID_SCORES).all():
        raise ValueError("Invalid human scores.")

    if not np.isin(predicted, VALID_SCORES).all():
        raise ValueError("Invalid predicted scores.")

    # Convert half-point scores into integer categories.
    human = ((human - 1) * 2).astype(int)
    predicted = ((predicted - 1) * 2).astype(int)

    return float(
        cohen_kappa_score(
            human,
            predicted,
            labels=list(range(9)),
            weights="quadratic"
        )
    )


def calculate_mae(human_scores, predicted_scores):

    return float(
        mean_absolute_error(
            human_scores,
            predicted_scores
        )
    )


def evaluate_scores(human, predicted):

    if len(human) != len(predicted):
        raise ValueError("Human and predicted scores must have equal length.")

    if len(human) == 0:
        raise ValueError("No predictions to evaluate.")

    rows = []

    for criterion in CRITERIA:

        actual = human[criterion].to_numpy()
        prediction = predicted[criterion].to_numpy()

        errors = prediction - actual

        rows.append({
            "criterion": criterion,
            "qwk": calculate_qwk(actual, prediction),
            "mae": calculate_mae(actual, prediction),
            "human_mean": float(actual.mean()),
            "predicted_mean": float(prediction.mean()),
            "bias": float(errors.mean()),
            "exact_agreement": float(
                np.mean(actual == prediction)
            ),
            "within_half_point": float(
                np.mean(np.abs(errors) <= 0.5)
            ),
            "n_essays": len(actual)
        })

    return pd.DataFrame(rows)


def evaluate_predictions(human_scores, results):

    if human_scores[ID_COL].duplicated().any():
        raise ValueError("Duplicate human essay IDs.")

    predictions = []

    for result in results:

        if result["status"] != "success":
            continue

        row = {
            ID_COL: str(result["essay_id"])
        }

        for criterion in CRITERIA:
            row[criterion] = result["scores"][criterion]["score"]

        predictions.append(row)

    if not predictions:
        raise ValueError("No successful predictions found.")

    predicted_df = pd.DataFrame(predictions)

    if predicted_df[ID_COL].duplicated().any():
        raise ValueError(
            "Duplicate predictions. "
            "Evaluate one condition and one run at a time."
        )

    human = human_scores[[ID_COL] + CRITERIA].copy()
    human[ID_COL] = human[ID_COL].astype(str)

    unknown_ids = set(predicted_df[ID_COL]) - set(human[ID_COL])

    if unknown_ids:
        raise ValueError("Predictions contain unknown essay IDs.")

    matched = human.merge(
        predicted_df,
        on=ID_COL,
        how="inner",
        suffixes=("_human", "_predicted"),
        validate="one_to_one"
    )

    actual = pd.DataFrame({
        criterion: matched[f"{criterion}_human"]
        for criterion in CRITERIA
    })

    predicted = pd.DataFrame({
        criterion: matched[f"{criterion}_predicted"]
        for criterion in CRITERIA
    })

    metrics = evaluate_scores(actual, predicted)

    coverage = {
        "expected_essays": len(human),
        "evaluated_essays": len(matched),
        "missing_predictions": len(human) - len(matched),
        "coverage": len(matched) / len(human)
    }

    return metrics, coverage


def build_mean_baseline(development):

    baseline = {}

    for criterion in CRITERIA:

        mean_score = development[criterion].mean()

        # Round the mean to the nearest valid score.
        baseline[criterion] = min(
            VALID_SCORES,
            key=lambda score: abs(score - mean_score)
        )

    return baseline


def evaluate_baseline(development, test):

    baseline = build_mean_baseline(development)

    predictions = pd.DataFrame({
        criterion: [baseline[criterion]] * len(test)
        for criterion in CRITERIA
    })

    metrics = evaluate_scores(
        test[CRITERIA],
        predictions
    )

    return metrics, baseline


def print_metrics(metrics):

    print(metrics.round(4).to_string(index=False))

    print("\nMacro-average QWK:",
          round(metrics["qwk"].mean(skipna=False), 4))

    print("Macro-average MAE:",
          round(metrics["mae"].mean(), 4))


def main():

    human = [1.0, 2.0, 3.0, 4.0, 5.0]

    examples = {
        "Perfect predictions": [1.0, 2.0, 3.0, 4.0, 5.0],
        "Small errors": [1.5, 2.5, 3.0, 3.5, 4.5],
        "Constant predictions": [3.0, 3.0, 3.0, 3.0, 3.0],
        "Opposite predictions": [5.0, 4.0, 3.0, 2.0, 1.0]
    }

    print("=" * 60)
    print("EVALUATION METRICS TEST")
    print("=" * 60)

    for name, predicted in examples.items():

        qwk = calculate_qwk(human, predicted)
        mae = calculate_mae(human, predicted)

        print(f"\n{name}")
        print(f"Human:     {human}")
        print(f"Predicted: {predicted}")
        print(f"QWK: {qwk:.4f}")
        print(f"MAE: {mae:.4f}")


if __name__ == "__main__":
    main()
