
import math


def calculate_weighted_scores(
    criteria_weights,
    alternatives_scores,
    criterion_directions=None,
):
    """
    Calculate weighted scores and rank alternatives.

    criteria_weights:
        {"Ease of Learning": 40, "Job Opportunities": 35}

    alternatives_scores:
        {
            "Python": {
                "Ease of Learning": 9,
                "Job Opportunities": 7
            }
        }
    """

    if not criteria_weights:
        raise ValueError("At least one criterion is required.")

    if not alternatives_scores:
        raise ValueError("At least one alternative is required.")

    criterion_directions = criterion_directions or {}
    if set(criterion_directions) - set(criteria_weights):
        raise ValueError("Criterion directions must match the criteria.")

    directions = {
        criterion: criterion_directions.get(criterion, "higher")
        for criterion in criteria_weights
    }
    if any(direction not in ("higher", "lower") for direction in directions.values()):
        raise ValueError("Criterion directions must be 'higher' or 'lower'.")

    for criterion, weight in criteria_weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError(f"Weight for {criterion} must be a number.")
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Criterion weights must be finite and non-negative.")

    total_weight = sum(criteria_weights.values())

    if total_weight <= 0:
        raise ValueError("Total criteria weight must be positive.")

    results = []

    for alternative, scores in alternatives_scores.items():

        if (
            not isinstance(scores, dict)
            or set(scores.keys()) != set(criteria_weights.keys())
        ):
            raise ValueError(
                f"Scores for {alternative} do not match the criteria."
            )

        total_score = 0
        breakdown = {}

        for criterion, weight in criteria_weights.items():

            score = scores[criterion]

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 1 <= score <= 10
            ):
                raise ValueError("Scores must be between 1 and 10.")

            # Scores are utility ratings: 10 is always best. Directions guide
            # how the rating is chosen; applying them here would invert it twice.
            contribution = score * weight / total_weight

            breakdown[criterion] = round(contribution, 2)
            total_score += contribution

        results.append({
            "alternative": alternative,
            "total_score": round(total_score, 2),
            "breakdown": breakdown,
            "criterion_directions": directions.copy(),
        })

    results.sort(
        key=lambda item: item["total_score"],
        reverse=True
    )

    for index, item in enumerate(results, start=1):
        item["rank"] = index

    return results
