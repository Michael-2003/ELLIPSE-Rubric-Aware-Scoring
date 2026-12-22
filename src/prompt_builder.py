
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


class PromptBuilder:

    def __init__(self, config_path=ROOT / "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

        self.criteria = self.config["scoring"]["criteria"]
        self.conditions = self.config["experiment"]["conditions"]
        self.shuffled_mapping = self.config["rubric"]["shuffled_mapping"]

        rubric_path = ROOT / self.config["rubric"]["path"]

        with open(rubric_path, "r", encoding="utf-8") as file:
            self.rubric = json.load(file)

        system_prompt_path = (
            ROOT / self.config["prompts"]["system_prompt_path"]
        )

        self.system_prompt = system_prompt_path.read_text(
            encoding="utf-8"
        ).strip()

        self.validate_rubric()

    def validate_rubric(self):
        expected_levels = {"1", "2", "3", "4", "5"}

        if set(self.rubric) != set(self.criteria):
            raise ValueError("Rubric criteria do not match configuration.")

        for criterion in self.criteria:
            levels = self.rubric[criterion]

            if set(levels) != expected_levels:
                raise ValueError(
                    f"Invalid score levels for {criterion}."
                )

            for description in levels.values():
                if not isinstance(description, str) or not description.strip():
                    raise ValueError(
                        f"Invalid rubric description for {criterion}."
                    )

        if set(self.shuffled_mapping) != set(self.criteria):
            raise ValueError("Invalid shuffled mapping keys.")

        if set(self.shuffled_mapping.values()) != set(self.criteria):
            raise ValueError("Invalid shuffled mapping values.")

        for criterion in self.criteria:
            if self.shuffled_mapping[criterion] == criterion:
                raise ValueError(
                    f"{criterion} cannot map to itself in Condition C."
                )

        if not self.system_prompt:
            raise ValueError("System prompt is empty.")

    def build_rubric(self, condition):
        if condition not in self.conditions:
            raise ValueError(f"Invalid condition: {condition}")

        sections = []

        for criterion in self.criteria:

            lines = [f"{criterion}:"]

            if condition == "A":
                source = criterion

            elif condition == "C":
                source = self.shuffled_mapping[criterion]

            elif condition == "B":
                sections.append(criterion)
                continue

            else:
                raise ValueError(f"Unsupported condition: {condition}")

            for level in range(5, 0, -1):
                description = self.rubric[source][str(level)]
                lines.append(f"Score {level}: {description}")

            sections.append("\n".join(lines))

        return "\n\n".join(sections)

    def build_user_prompt(self, essay, condition):
        if not isinstance(essay, str) or not essay.strip():
            raise ValueError("Essay must be a non-empty string.")

        rubric_text = self.build_rubric(condition)

        return (
            "Evaluate the following essay.\n\n"
            "Scoring criteria and guidance:\n\n"
            f"{rubric_text}\n\n"
            "Essay:\n"
            "<essay>\n"
            f"{essay}\n"
            "</essay>\n\n"
            "Return your evaluation in the required JSON format."
        )

    def build_messages(self, essay, condition):
        return [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": self.build_user_prompt(essay, condition)
            }
        ]


def main():
    builder = PromptBuilder()

    sample_essay = (
        "Education is important for everyone. "
        "It help people to find better jobs. "
        "Students should study hard because education "
        "can improve their future."
    )

    for condition in builder.conditions:
        messages = builder.build_messages(sample_essay, condition)

        print("=" * 70)
        print(f"CONDITION {condition}")
        print("=" * 70)

        print(messages[1]["content"])

        print(
            f"\nSystem prompt characters: "
            f"{len(messages[0]['content'])}"
        )

        print(
            f"User prompt characters: "
            f"{len(messages[1]['content'])}"
        )

        print()


if __name__ == "__main__":
    main()
