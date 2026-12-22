
import json
import math
from pathlib import Path

from src.prompt_builder import PromptBuilder
from src.model_client import ModelClient


ROOT = Path(__file__).resolve().parents[1]


class Scorer:

    def __init__(self, config_path=ROOT / "config.yaml"):
        self.prompt_builder = PromptBuilder(config_path)
        self.model_client = ModelClient(config_path)

        self.criteria = self.prompt_builder.criteria

        self.valid_scores = (
            self.model_client.schema["properties"]
            [self.criteria[0]]["properties"]["score"]["enum"]
        )

    @staticmethod
    def is_number(value):
        return (
            type(value) in (int, float)
            and math.isfinite(value)
        )

    def validate_response(self, response):
        errors = []

        if not isinstance(response, dict):
            return ["Response must be a JSON object."]

        expected = set(self.criteria)
        received = set(response)

        missing = expected - received
        unexpected = received - expected

        if missing:
            errors.append(f"Missing criteria: {sorted(missing)}")

        if unexpected:
            errors.append(
                f"Unexpected criteria: {sorted(unexpected)}"
            )

        for criterion in self.criteria:

            if criterion not in response:
                continue

            result = response[criterion]

            if not isinstance(result, dict):
                errors.append(f"{criterion}: Invalid result format.")
                continue

            required_fields = {
                "score",
                "confidence",
                "justification",
                "evidence"
            }

            if set(result) != required_fields:
                errors.append(f"{criterion}: Invalid result fields.")
                continue

            score = result["score"]
            confidence = result["confidence"]
            justification = result["justification"]
            evidence = result["evidence"]

            if (
                not self.is_number(score)
                or score not in self.valid_scores
            ):
                errors.append(f"{criterion}: Invalid score {score}")

            if (
                not self.is_number(confidence)
                or not 0 <= confidence <= 1
            ):
                errors.append(
                    f"{criterion}: Invalid confidence {confidence}"
                )

            if (
                not isinstance(justification, str)
                or not justification.strip()
            ):
                errors.append(
                    f"{criterion}: Missing or invalid justification."
                )

            if not isinstance(evidence, str):
                errors.append(f"{criterion}: Invalid evidence.")

        return errors

    def check_evidence(self, essay, response):
        evidence_checks = {}

        for criterion in self.criteria:

            evidence = response[criterion]["evidence"]

            if not evidence.strip():
                status = "missing"

            elif evidence in essay:
                status = "exact_match"

            else:
                status = "not_verbatim"

            evidence_checks[criterion] = status

        return evidence_checks

    def score_essay(self, essay, condition, essay_id=None, seed=None):

        messages = self.prompt_builder.build_messages(
            essay,
            condition
        )

        result = self.model_client.generate(
            messages,
            seed=seed
        )

        result["essay_id"] = essay_id
        result["condition"] = condition
        result["scores"] = None
        result["evidence_checks"] = None
        result["validation_errors"] = []

        if result["done_reason"] == "length":
            result["status"] = "invalid"
            result["validation_errors"].append(
                "Model response reached the output token limit."
            )
            return result

        try:
            response = json.loads(result["raw_response"])

        except json.JSONDecodeError as error:
            result["status"] = "invalid"
            result["validation_errors"].append(
                f"Invalid JSON: {error}"
            )
            return result

        errors = self.validate_response(response)

        if errors:
            result["status"] = "invalid"
            result["validation_errors"] = errors
            return result

        evidence_checks = self.check_evidence(
            essay,
            response
        )

        result["status"] = "success"
        result["scores"] = response
        result["evidence_checks"] = evidence_checks

        valid_quotes = sum(
            status == "exact_match"
            for status in evidence_checks.values()
        )

        result["valid_evidence_count"] = valid_quotes
        result["evidence_validity_rate"] = (
            valid_quotes / len(self.criteria)
        )

        return result


def main():

    scorer = Scorer()
    scorer.model_client.check_connection()

    essay = (
        "Education is important for everyone. "
        "It help people to find better jobs. "
        "Students should study hard because education "
        "can improve their future."
    )

    for condition in scorer.prompt_builder.conditions:

        print("\n" + "=" * 70)
        print(f"CONDITION {condition}")
        print("=" * 70)

        result = scorer.score_essay(
            essay=essay,
            condition=condition,
            essay_id="synthetic_001"
        )

        print(f"Status: {result['status']}")
        print(f"Latency: {result['latency_seconds']} seconds")

        if result["status"] != "success":

            print("\nValidation errors:")

            for error in result["validation_errors"]:
                print(f" - {error}")

            print("\nRaw response:")
            print(result["raw_response"])

            continue

        for criterion, evaluation in result["scores"].items():

            print(f"\n{criterion}")
            print(f"  Score: {evaluation['score']}")
            print(f"  Confidence: {evaluation['confidence']}")
            print(f"  Justification: {evaluation['justification']}")
            print(f"  Evidence: {evaluation['evidence']}")
            print(
                f"  Evidence check: "
                f"{result['evidence_checks'][criterion]}"
            )

        print(
            f"\nValid evidence: "
            f"{result['valid_evidence_count']}/6"
        )

        print(
            f"Evidence validity rate: "
            f"{result['evidence_validity_rate']:.2%}"
        )


if __name__ == "__main__":
    main()
