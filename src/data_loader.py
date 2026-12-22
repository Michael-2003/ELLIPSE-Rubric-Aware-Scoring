
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "train" / "original_dataset.csv"
DEV_PATH = ROOT / "data" / "train" / "development.csv"
TEST_PATH = ROOT / "data" / "test" / "held_out.csv"

SEED = 42
TEST_SIZE = 0.20

ID_COL = "text_id_kaggle"
TEXT_COL = "full_text"

CRITERIA = [
    "Cohesion",
    "Syntax",
    "Vocabulary",
    "Phraseology",
    "Grammar",
    "Conventions",
]

VALID_SCORES = [
    1.0, 1.5, 2.0, 2.5, 3.0,
    3.5, 4.0, 4.5, 5.0
]


def clean_text(text):
    # Convert HTML line breaks without changing the student's writing.
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    return text.strip()


def load_dataset(path=DATA_PATH):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    validate_dataset(df)

    return df


def validate_dataset(df):
    required_columns = [ID_COL, TEXT_COL] + CRITERIA

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values in required columns.")

    if df[ID_COL].duplicated().any():
        raise ValueError("Duplicate essay IDs found.")

    if not df[TEXT_COL].map(lambda x: isinstance(x, str)).all():
        raise ValueError("Non-text essay values found.")

    if df[TEXT_COL].str.strip().eq("").any():
        raise ValueError("Empty essays found.")

    for criterion in CRITERIA:
        invalid = ~df[criterion].isin(VALID_SCORES)

        if invalid.any():
            raise ValueError(
                f"Invalid scores in {criterion}: "
                f"{df.loc[invalid, criterion].unique()}"
            )


def prepare_dataset(df):
    df = df.copy()

    df[TEXT_COL] = df[TEXT_COL].apply(clean_text)

    if df[TEXT_COL].eq("").any():
        raise ValueError("Empty essays found after preprocessing.")

    # Ignore whitespace differences when checking for duplicates.
    normalized = df[TEXT_COL].apply(
        lambda text: re.sub(r"\s+", " ", text).strip()
    )

    if normalized.duplicated().any():
        raise ValueError(
            "Duplicate essays found after text normalization. "
            "Review duplicates before splitting."
        )

    return df


def get_strata(df):
    # Group essays by their average score across the six criteria.
    average_score = df[CRITERIA].mean(axis=1)

    return pd.cut(
        average_score,
        bins=[0.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
        labels=False,
        include_lowest=True,
    )


def split_dataset(df, test_size=TEST_SIZE, seed=SEED):
    strata = get_strata(df)

    dev, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=strata,
    )

    dev = dev.reset_index(drop=True)
    test = test.reset_index(drop=True)

    dev["set"] = "development"
    test["set"] = "held_out"

    overlap = set(dev[ID_COL]) & set(test[ID_COL])

    if overlap:
        raise ValueError("Data leakage: overlapping essay IDs.")

    return dev, test


def select_sample(df, sample_size, seed=SEED):
    if not 1 <= sample_size <= len(df):
        raise ValueError("Invalid sample size.")

    if sample_size == len(df):
        return df.copy().reset_index(drop=True)

    strata = get_strata(df)

    if sample_size < strata.nunique():
        raise ValueError("Sample is too small for stratified sampling.")

    sample, _ = train_test_split(
        df,
        train_size=sample_size,
        random_state=seed,
        stratify=strata,
    )

    return sample.reset_index(drop=True)


def get_model_inputs(df):
    # Human scores and demographic information stay out of the prompt.
    return df[[ID_COL, TEXT_COL]].copy()


def get_human_scores(df):
    return df[[ID_COL] + CRITERIA].copy()


def save_splits(dev, test):
    DEV_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    dev.to_csv(DEV_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print(f"\nDevelopment set saved to: {DEV_PATH}")
    print(f"Held-out set saved to: {TEST_PATH}")


def print_summary(original, dev, test):
    print("\n" + "=" * 65)
    print("ELLIPSE DATASET PREPARATION")
    print("=" * 65)

    print(f"\nTotal essays:       {len(original)}")
    print(f"Development essays: {len(dev)}")
    print(f"Held-out essays:    {len(test)}")

    print(f"\nDevelopment: {len(dev) / len(original):.2%}")
    print(f"Held-out:    {len(test) / len(original):.2%}")

    print(f"\nRandom seed: {SEED}")

    score_summary = pd.DataFrame({
        "Original": original[CRITERIA].mean(),
        "Development": dev[CRITERIA].mean(),
        "Held-out": test[CRITERIA].mean(),
    })

    print("\nMean human scores:")
    print(score_summary.round(3).to_string())

    print("\nEssay quality distribution (%):")

    distribution = pd.DataFrame({
        "Original": get_strata(original).value_counts(normalize=True),
        "Development": get_strata(dev).value_counts(normalize=True),
        "Held-out": get_strata(test).value_counts(normalize=True),
    })

    distribution.index = distribution.index.map({
        0: "1.0 - 2.0",
        1: ">2.0 - 2.5",
        2: ">2.5 - 3.0",
        3: ">3.0 - 3.5",
        4: ">3.5 - 4.0",
        5: ">4.0 - 5.0",
    })

    print((distribution.sort_index() * 100).round(2).to_string())

    print("\nOverlapping essay IDs: 0")
    print("Dataset preparation completed.")
    print("=" * 65)


def main():
    df = load_dataset()
    df = prepare_dataset(df)

    dev, test = split_dataset(df)

    save_splits(dev, test)
    print_summary(df, dev, test)


if __name__ == "__main__":
    main()
