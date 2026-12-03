import unittest

from tools.scoring import calculate_weighted_scores


class WeightedScoringTests(unittest.TestCase):
    def setUp(self):
        self.weights = {
            "Tuition fees": 2,
            "Academic reputation": 3,
            "Job opportunities": 5,
        }
        self.directions = {
            "Tuition fees": "lower",
            "Academic reputation": "higher",
            "Job opportunities": "higher",
        }
        self.scores = {
            "Benha University": {
                "Tuition fees": 9,
                "Academic reputation": 7,
                "Job opportunities": 8,
            },
            "Cairo University": {
                "Tuition fees": 6,
                "Academic reputation": 9,
                "Job opportunities": 9,
            },
        }

    def test_scores_are_utility_values_for_every_direction(self):
        ranking = calculate_weighted_scores(
            self.weights, self.scores, self.directions
        )

        self.assertEqual(ranking[0]["alternative"], "Cairo University")
        self.assertEqual(ranking[0]["total_score"], 8.4)
        self.assertEqual(ranking[1]["total_score"], 7.9)

    def test_negative_weights_are_rejected(self):
        weights = dict(self.weights)
        weights["Tuition fees"] = -2
        with self.assertRaisesRegex(ValueError, "non-negative"):
            calculate_weighted_scores(weights, self.scores, self.directions)

    def test_zero_total_weight_is_rejected(self):
        weights = {criterion: 0 for criterion in self.weights}
        with self.assertRaisesRegex(ValueError, "positive"):
            calculate_weighted_scores(weights, self.scores, self.directions)

    def test_missing_score_is_rejected(self):
        scores = {name: dict(values) for name, values in self.scores.items()}
        scores["Benha University"].pop("Tuition fees")
        with self.assertRaisesRegex(ValueError, "do not match"):
            calculate_weighted_scores(self.weights, scores, self.directions)


if __name__ == "__main__":
    unittest.main()
