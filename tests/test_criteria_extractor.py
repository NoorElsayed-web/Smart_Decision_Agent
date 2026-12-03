import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools.criteria_extractor import extract_decision_context


class CriteriaExtractorTests(unittest.TestCase):
    def mock_model(self, payload):
        response = SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(payload))
        )
        return patch("tools.criteria_extractor.ollama.chat", return_value=response)

    def test_reports_partial_weights_and_unknown_directions(self):
        payload = {
            "topic": "University comparison",
            "alternatives": ["Benha University", "Cairo University"],
            "criteria": ["tuition fees", "student support"],
            "weights": {"tuition fees": 2},
            "directions": {"tuition fees": "lower"},
            "scores": {},
            "missing_information": [],
        }

        with self.mock_model(payload):
            result = extract_decision_context("compare two universities", "test")

        self.assertIn("Criteria weights", result["missing_information"])
        self.assertIn(
            "Criterion direction: student support",
            result["missing_information"],
        )
        self.assertIn(
            "Alternative data for each criterion",
            result["missing_information"],
        )
        self.assertEqual(result["directions"]["tuition fees"], "lower")

    def test_does_not_invent_generic_alternative_names(self):
        payload = {
            "topic": "University comparison",
            "alternatives": ["University A", "University B"],
            "criteria": ["job opportunities"],
            "weights": {},
            "directions": {},
            "scores": {},
            "missing_information": [],
        }

        with self.mock_model(payload):
            result = extract_decision_context("compare two universities", "test")

        self.assertEqual(result["alternatives"], [])
        self.assertIn("Alternative names", result["missing_information"])

    def test_rejects_scores_outside_the_utility_scale(self):
        payload = {
            "topic": "Comparison",
            "alternatives": ["A", "B"],
            "criteria": ["quality"],
            "weights": {},
            "directions": {"quality": "higher"},
            "scores": {"A": {"quality": 11}},
            "missing_information": [],
        }

        with self.mock_model(payload):
            with self.assertRaisesRegex(ValueError, "from 1 to 10"):
                extract_decision_context("compare A and B", "test")


if __name__ == "__main__":
    unittest.main()
