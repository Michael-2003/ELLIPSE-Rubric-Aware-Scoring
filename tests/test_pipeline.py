"""Offline checks for the evaluation metrics and three prompt conditions."""
import unittest

from src.data_loader import CRITERIA
from src.evaluation import calculate_mae, calculate_qwk
from src.prompt_builder import PromptBuilder


class MetricTests(unittest.TestCase):
    def test_perfect_agreement(self):
        scores = [1, 2.5, 3, 4.5, 5]
        self.assertAlmostEqual(calculate_qwk(scores, scores), 1)
        self.assertEqual(calculate_mae(scores, scores), 0)

    def test_constant_baseline(self):
        actual = [2, 3, 4]
        baseline = [3, 3, 3]
        self.assertAlmostEqual(calculate_qwk(actual, baseline), 0)
        self.assertAlmostEqual(calculate_mae(actual, baseline), 2 / 3)

    def test_invalid_score(self):
        with self.assertRaises(ValueError):
            calculate_qwk([2, 3], [2, 3.25])


class RubricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = PromptBuilder()

    def check_descriptions(self, condition):
        sections = self.builder.build_rubric(condition).split("\n\n")
        self.assertEqual(len(sections), len(CRITERIA))
        for name, section in zip(CRITERIA, sections):
            source = name if condition == "A" else self.builder.shuffled_mapping[name]
            if condition == "C":
                self.assertNotEqual(source, name)
            self.assertTrue(section.startswith(name + ":"))
            for level, description in self.builder.rubric[source].items():
                self.assertIn(f"Score {level}: {description}", section)

    def test_full_rubric(self):
        self.check_descriptions("A")

    def test_names_only(self):
        self.assertEqual(self.builder.build_rubric("B").split(), CRITERIA)

    def test_shuffled_rubric(self):
        self.check_descriptions("C")


if __name__ == "__main__":
    unittest.main()
