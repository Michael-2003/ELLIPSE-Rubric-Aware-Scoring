
import json
import time
from pathlib import Path

import yaml
import ollama
import httpx

from src.prompt_builder import PromptBuilder


ROOT = Path(__file__).resolve().parents[1]


class ModelClient:

    def __init__(self, config_path=ROOT / "config.yaml"):
        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        self.model_config = config["models"]["local"]
        self.generation = config["generation"]
        self.scoring = config["scoring"]

        self.model_name = self.model_config["name"]
        self.seed = config["project"]["seed"]

        self.client = ollama.Client(
            host=self.model_config["host"],
            timeout=self.generation["timeout"],
        )

        self.schema = self.build_schema()

    def build_schema(self):
        min_score = self.scoring["min_score"]
        max_score = self.scoring["max_score"]
        step = self.scoring["score_step"]

        count = round((max_score - min_score) / step)

        valid_scores = [
            round(min_score + i * step, 2)
            for i in range(count + 1)
        ]

        criterion_schema = {
            "type": "object",
            "properties": {
                "score": {
                    "type": "number",
                    "enum": valid_scores
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1
                },
                "justification": {
                    "type": "string"
                },
                "evidence": {
                    "type": "string"
                }
            },
            "required": [
                "score",
                "confidence",
                "justification",
                "evidence"
            ],
            "additionalProperties": False
        }

        return {
            "type": "object",
            "properties": {
                criterion: criterion_schema
                for criterion in self.scoring["criteria"]
            },
            "required": self.scoring["criteria"],
            "additionalProperties": False
        }

    def check_connection(self):
        try:
            response = self.client.list()

            available_models = [
                model.model for model in response.models
            ]

            if self.model_name not in available_models:
                raise RuntimeError(
                    f"Model not installed: {self.model_name}"
                )

            print("Ollama connection successful.")
            print(f"Model: {self.model_name}")

        except (ConnectionError, httpx.RequestError) as error:
            raise RuntimeError(
                "Could not connect to Ollama. "
                "Make sure the server is running."
            ) from error

    def generate(self, messages, seed=None):
        if seed is None:
            seed = self.seed

        options = {
            "temperature": self.generation["temperature"],
            "num_predict": self.generation["max_output_tokens"],
            "num_ctx": self.model_config["context_length"],
            "seed": seed
            
        }

        max_retries = self.generation["max_retries"]
        start_time = time.perf_counter()

        for attempt in range(max_retries + 1):

            try:
                response = self.client.chat(
                    model=self.model_name,
                    messages=messages,
                    format=self.schema,
                    options=options,
                    stream=False,
                    keep_alive="10m"
                )

                elapsed = time.perf_counter() - start_time

                return {
                    "model": response.model or self.model_name,
                    "provider": "ollama",
                    "raw_response": response.message.content,
                    "latency_seconds": round(elapsed, 3),
                    "input_tokens": response.prompt_eval_count,
                    "output_tokens": response.eval_count,
                    "done_reason": response.done_reason,
                    "seed": seed,
                    "attempts": attempt + 1
                }

            except ollama.ResponseError as error:

                if error.status_code not in (
                    429, 500, 502, 503, 504
                ):
                    raise

                if attempt == max_retries:
                    raise

                print(f"Ollama request failed: {error}")

            except (ConnectionError, httpx.RequestError) as error:

                if attempt == max_retries:
                    raise

                print(f"Connection error: {error}")

            print(f"Retrying request ({attempt + 1}/{max_retries})")
            time.sleep(2 ** attempt)


def main():
    builder = PromptBuilder()
    client = ModelClient()

    client.check_connection()

    essay = (
        "Education is important for everyone. "
        "It help people to find better jobs. "
        "Students should study hard because education "
        "can improve their future."
    )

    condition = "A"

    messages = builder.build_messages(essay, condition)

    print("\nScoring essay using Condition A...\n")

    result = client.generate(messages)

    print("=" * 60)
    print("MODEL RESPONSE")
    print("=" * 60)

    try:
        parsed = json.loads(result["raw_response"])
        print(json.dumps(parsed, indent=2, ensure_ascii=False))

    except json.JSONDecodeError:
        print("Invalid or incomplete JSON response:")
        print(result["raw_response"])

    print("\n" + "=" * 60)
    print("INFERENCE DETAILS")
    print("=" * 60)

    for key, value in result.items():
        if key != "raw_response":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
