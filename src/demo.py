"""Run from the project root with python -m src.demo."""
from pathlib import Path

import yaml

from src.scorer import Scorer


def read_essay():
    print("\nPaste your essay. Type /end on a separate line to score it.")
    lines = []
    while True:
        line = input()
        if line.strip() == "/end":
            return "\n".join(lines)
        lines.append(line)


def show_result(result, essay, criteria):
    if result["status"] != "success":
        print("Scoring failed:", result.get("validation_errors") or result["status"])
        return

    exact = 0
    for name in criteria:
        item = result["scores"][name]
        quote = item.get("evidence") or ""
        if not quote.strip():
            check = "missing"
        elif quote in essay:
            check = "exact match"
            exact += 1
        else:
            check = "not verbatim"

        print(f"\n{name}  |  {item['score']:.1f}/5  |  Model confidence {item['confidence']:.0%}")
        print("Reason:", item["justification"])
        print(f"Evidence [{check}]:", quote or "(none)")

    print(f"\nVerbatim quotes: {exact}/{len(criteria)}")
    print("An exact match checks wording only. Review the reasoning separately.")


def main():
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    conditions = config["experiment"]["conditions"]
    scorer = Scorer()
    scorer.model_client.check_connection()

    print("\nELLIPSE | Live essay scoring")
    while True:
        choice = input(f"\nCondition ({'/'.join(conditions)}) or Q to quit: ").strip().upper()
        if choice == "Q":
            break
        if choice not in conditions:
            print("Choose one of the listed conditions.")
            continue

        essay = read_essay()
        if not essay.strip():
            print("The essay was empty. Please try again.")
            continue

        print(f"\nScoring all six criteria under condition {choice}...", flush=True)
        try:
            result = scorer.score_essay(
                essay=essay, condition=choice, essay_id="live_demo",
                seed=config["project"]["seed"]
            )
            show_result(result, essay, config["scoring"]["criteria"])
        except Exception as error:
            print("Could not score this essay:", error)


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nDemo closed.")
    except RuntimeError as error:
        print(error)
