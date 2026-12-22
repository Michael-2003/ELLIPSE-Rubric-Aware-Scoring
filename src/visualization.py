"""Generate the seven report figures from the saved held-out evaluation."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "evaluation" / "held_out"
OUTPUT = ROOT / "results" / "figures"
COLORS = {"A": "#14649C", "B": "#BD530B", "C": "#007965",
          "Baseline": "#657383", "Human": "#493569"}


NAMES = {"A": "Full rubric", "B": "Names only", "C": "Shuffled rubric"}
LABELS = [f"{key}   {name}" for key, name in NAMES.items()]


def save(fig, name):
    path = OUTPUT / name
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def overall():
    data = pd.read_csv(DATA / "confidence_intervals.csv")
    macro = data[data["criterion"] == "Macro"]
    names = {"A": "A   Full rubric", "B": "B   Names only",
             "C": "C   Shuffled rubric", "Baseline": "Baseline"}
    n = int(macro["n_essays"].iloc[0])

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.9))
    fig.subplots_adjust(left=.21, right=.69, top=.77, bottom=.08, hspace=.85)
    fig.text(.03, .935, "Essay scoring with 95% bootstrap confidence intervals",
             fontsize=17, weight="bold", color="#17334A")
    fig.text(.03, .875, f"{n} essays  •  Average across six criteria  •  "
             "Dots show estimates. Lines show 95% intervals.", fontsize=11, color="#435769")

    for ax, metric, title in zip(axes, ["qwk", "mae"],
                                 ["QWK (higher is better)", "MAE (lower is better)"]):
        values = macro[macro["metric"].str.lower() == metric].set_index("condition")
        for i, label in enumerate(names):
            row = values.loc[label]
            estimate = row["estimate"]
            low, high = row["ci_lower"], row["ci_upper"]
            color = COLORS[label]
            ax.plot([low, high], [i, i], color=color, linewidth=2.5,
                    marker="|", markersize=11, markeredgewidth=1.8)
            ax.plot(estimate, i, "o", color=color, markersize=10, markeredgecolor="white")
            # Keep the numeric columns aligned, even for the constant baseline.
            text_style = dict(transform=ax.get_yaxis_transform(), va="center",
                              ha="center", fontsize=11, color="#17334A")
            ax.text(1.16, i, f"{estimate:.4f}", weight="bold", **text_style)
            ax.text(1.46, i, f"[{low:z.4f}, {high:z.4f}]", **text_style)

        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        for x, heading in [(1.16, "Estimate"), (1.46, "95% interval")]:
            ax.text(x, 1.09, heading, transform=ax.transAxes,
                    ha="center", weight="bold", fontsize=11)
        ax.set_yticks(range(len(names)), list(names.values()), fontsize=11)
        ax.set_ylim(len(names) - .5, -.5)
        ax.margins(x=.06)
        ax.grid(axis="x", color="#DFE7EC")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
    save(fig, "overall_results.png")


def by_criterion():
    data = pd.read_csv(DATA / "human_model_comparison.csv")
    data = data[data["criterion"] != "Macro"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for offset, label, marker in zip([-.24, -.08, .08, .24], ["A", "B", "C", "Human"], "os^D"):
        column = "human_qwk" if label == "Human" else f"{label}_qwk"
        ax.scatter(data[column], data.index + offset, color=COLORS[label],
                   marker=marker, s=50, label="Human vs human" if label == "Human" else f"{label}   {NAMES[label]}")
    ax.set_yticks(data.index, data["criterion"])
    ax.invert_yaxis()
    ax.set_xlim(left=min(0, ax.get_xlim()[0]))
    ax.set_xlabel("Quadratic weighted kappa (QWK)")
    ax.grid(axis="x", alpha=.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=4, frameon=False)
    ax.set_title(f"Agreement by criterion   •   {int(data.n_essays.iloc[0])} essays with paired ratings", loc="left", pad=14)
    save(fig, "criterion_qwk.png")


def bootstrap_curves():
    # Plot saved draws only. The constant baseline has no QWK spread.
    samples = pd.read_csv(DATA / "bootstrap_samples.csv")
    intervals = pd.read_csv(DATA / "confidence_intervals.csv")
    macro = intervals[(intervals["criterion"] == "Macro") &
                      (intervals["metric"] == "qwk")].set_index("condition")
    names = NAMES
    draws = samples[[f"{key}_qwk" for key in names]].to_numpy()
    margin = max(draws.std(axis=0).max(), 0.01)
    x = np.linspace(draws.min() - margin, draws.max() + margin, 800)
    n = int(macro.loc["A", "n_essays"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.21, right=.96, top=.79, bottom=.16, hspace=.16)
    fig.text(.03, .935, "Agreement with experts across bootstrap samples",
             fontsize=18, weight="bold", color="#19344B")
    fig.text(.03, .877, f"{len(samples):,} resamples of {n} essays each. "
             "Higher peaks show where estimates cluster.", fontsize=11)
    fig.text(.03, .827, "Shading marks the 95% interval. The dashed line shows the original estimate.",
             fontsize=11, color="#415868")

    for ax, key in zip(axes, names):
        values = samples[f"{key}_qwk"].to_numpy()
        row = macro.loc[key]
        low, high = row.ci_lower, row.ci_upper
        color = COLORS[key]
        if np.ptp(values) > 1e-12:
            density = gaussian_kde(values)(x)
            ax.fill_between(x, density, color=color, alpha=.07)
            ax.fill_between(x, density, where=(x >= low) & (x <= high),
                            color=color, alpha=.32)
            ax.plot(x, density, color=color, lw=2)
        ax.axvline(row.estimate, ls="--", lw=1.5, color=color)
        ax.text(-.225, .68, f"{key}   {names[key]}", transform=ax.transAxes,
                color=color, fontsize=11, weight="bold")
        ax.text(-.225, .42, f"QWK  {row.estimate:.4f}", transform=ax.transAxes)
        ax.text(-.225, .18, f"[{low:.4f}, {high:.4f}]", transform=ax.transAxes)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(length=0)
        ax.grid(axis="x", alpha=.18)

    axes[0].set_ylim(bottom=0)
    axes[-1].set_xlim(x[0], x[-1])
    axes[-1].set_xlabel("Macro QWK across six criteria", labelpad=8)
    fig.text(.03, .025, "Curves show smoothed distributions. Interval limits come directly from the resampled scores.",
             color="#415868", fontsize=10)
    save(fig, "bootstrap_qwk.png")


def chart(title, subtitle, height=5):
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(left=.20, right=.96, top=1-1.08/height, bottom=.7/height)
    fig.text(.03, 1-.34/height, title, fontsize=16, weight="bold", color="#17334A")
    fig.text(.03, 1-.68/height, subtitle, fontsize=11, color="#435769")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.set_axisbelow(True)
    return fig, ax


def score_level_errors():
    data = pd.read_csv(DATA / "score_level_errors.csv")
    fig, ax = chart("How scores change with expert ratings",
                    "Points below the diagonal indicate under-scoring. Each point averages ratings across criteria.", 5.8)
    fig.subplots_adjust(left=.10, right=.75, bottom=.17)
    ax.plot([1, 5], [1, 5], "--", color="#687581", label="Perfect agreement")
    for key, marker in zip(NAMES, "os^"):
        rows = data[data.condition == key].sort_values("human_score")
        ax.plot(rows.human_score, rows.predicted_mean, color=COLORS[key], marker=marker,
                label=f"{key}   {NAMES[key]}", linewidth=2)
    ticks = np.arange(1, 5.1, .5)
    ax.set(xticks=ticks, yticks=ticks, xlabel="Expert score", ylabel="Mean AI score")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    ax.grid(color="#E2EAF0")
    save(fig, "score_level_errors.png")


def error_heatmap():
    data = pd.read_csv(DATA / "criterion_errors.csv")
    matrix = data.pivot(index="criterion", columns="condition", values="mae")
    matrix = matrix.loc[data.criterion.unique(), list(NAMES)]
    fig, ax = chart("Average scoring error by criterion",
                    "Mean absolute error in score points. Darker cells indicate larger errors.")
    image = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
    ax.set_xticks(range(len(NAMES)), LABELS)
    ax.set_yticks(range(len(matrix)), matrix.index)
    for (i, j), value in np.ndenumerate(matrix.to_numpy()):
        color = "white" if image.norm(value) > .61 else "#102D46"
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color=color, weight="bold")
    fig.colorbar(image, ax=ax, pad=.035, label="MAE")
    save(fig, "error_heatmap.png")


def evidence_validity():
    data = pd.read_csv(DATA / "evidence_analysis.csv")
    fields = ["exact_match", "not_verbatim", "missing"]
    # Sum counts before calculating percentages so each quotation has equal weight.
    counts = data.groupby("condition")[fields].sum().loc[list(NAMES)]
    totals = counts.sum(axis=1)
    percentages = counts.div(totals, axis=0) * 100
    fig, ax = chart("Did the model quote the essay exactly?",
                    f"{totals.sum():,} checks across six criteria. Exact wording alone cannot verify the explanation.", 4.3)
    fig.subplots_adjust(right=.74, bottom=.24)
    y = np.arange(len(NAMES))
    left = np.zeros(len(NAMES))
    for field, label, color in zip(fields, ["Exact match", "Not verbatim", "Missing"],
                                   ["#007965", "#D88B36", "#643D75"]):
        width = percentages[field].to_numpy()
        ax.barh(y, width, left=left, height=.55, color=color, label=label)
        left += width
    # Tiny missing segments are hard to see, so show their counts explicitly.
    for i, key in enumerate(NAMES):
        ax.text(103, i, f"{percentages.loc[key, 'exact_match']:.2f}% exact   •   "
                f"{counts.loc[key, 'missing']} missing", va="center", color="#17334A")
    ax.set_yticks(y, LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False)
    save(fig, "evidence_validity.png")


def consistency():
    data = pd.read_csv(DATA / "consistency_summary.csv").set_index("condition")
    n = int(data.loc["A", "n_essays"])
    fig, ax = chart("How often did all three runs give the same score?",
                    f"Same {n} essays in each run. Each essay contributes one comparison per criterion.", 4)
    fig.subplots_adjust(right=.72)
    y = np.arange(len(NAMES))
    rates = data.loc[list(NAMES), "all_runs_exact_agreement"] * 100
    ax.barh(y, [100] * len(y), color="#E6EDF2", height=.52)
    ax.barh(y, rates, color=[COLORS[key] for key in NAMES], height=.52)
    for i, key in enumerate(NAMES):
        ax.text(103, i, f"{rates[key]:.1f}%", va="center", weight="bold", color=COLORS[key])
        ax.text(125, i, f"{data.loc[key, 'mean_pairwise_qwk']:.4f}", va="center")
    ax.text(1.03, 1.03, "Identical", transform=ax.transAxes, weight="bold", fontsize=9)
    ax.text(1.25, 1.03, "Pairwise QWK", transform=ax.transAxes, weight="bold", fontsize=9)
    ax.set_yticks(y, LABELS)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
    fig.text(.03, .035, "Gray shows scores that changed. Pairwise QWK averages agreement over all three pairs of runs.",
             color="#435769", fontsize=10)
    save(fig, "consistency.png")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    overall()
    by_criterion()
    bootstrap_curves()
    score_level_errors()
    error_heatmap()
    evidence_validity()
    consistency()
