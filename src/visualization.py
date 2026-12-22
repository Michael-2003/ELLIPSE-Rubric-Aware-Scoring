"""Generate the two report figures from the saved held-out evaluation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "evaluation" / "held_out"
OUTPUT = ROOT / "results" / "figures"
COLORS = {"A": "#14649C", "B": "#BD530B", "C": "#007965",
          "Baseline": "#657383", "Human": "#493569"}


def save(fig, name):
    path = OUTPUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def overall():
    data = pd.read_csv(DATA / "confidence_intervals.csv")
    macro = data[data["criterion"] == "Macro"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for ax, metric, title in zip(axes, ["qwk", "mae"],
                                 ["QWK (higher is better)", "MAE (lower is better)"]):
        values = macro[macro["metric"].str.lower() == metric].set_index("condition")
        for i, label in enumerate(["A", "B", "C", "Baseline"]):
            row = values.loc[label]
            x = row["estimate"]
            low, high = row["ci_lower"], row["ci_upper"]
            ax.hlines(i, low, high, color=COLORS[label], linewidth=2)
            ax.plot(x, i, "o", color=COLORS[label], markersize=8)
            ax.annotate(f"{x:.3f}", (high, i), xytext=(7, 0),
                        textcoords="offset points", va="center")
        ax.set_yticks(range(4), ["A", "B", "C", "Baseline"])
        ax.set_ylim(3.5, -0.5)
        span = values.ci_upper.max() - values.ci_lower.min()
        ax.set_xlim(values.ci_lower.min() - span * .08, values.ci_upper.max() + span * .28)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.suptitle(f"Macro averages with 95% bootstrap intervals   •   {int(macro.n_essays.iloc[0])} essays")
    save(fig, "overall_results.png")


def by_criterion():
    data = pd.read_csv(DATA / "human_model_comparison.csv")
    data = data[data["criterion"] != "Macro"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for offset, label, marker in zip([-.24, -.08, .08, .24], ["A", "B", "C", "Human"], "os^D"):
        column = "human_qwk" if label == "Human" else f"{label}_qwk"
        ax.scatter(data[column], data.index + offset, color=COLORS[label],
                   marker=marker, s=50, label="Human vs human" if label == "Human" else label)
    ax.set_yticks(data.index, data["criterion"])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Quadratic weighted kappa (QWK)")
    ax.grid(axis="x", alpha=.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4, frameon=False)
    ax.set_title(f"Agreement by criterion   •   {int(data.n_essays.iloc[0])} essays with paired ratings", loc="left", pad=14)
    save(fig, "criterion_qwk.png")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    overall()
    by_criterion()
