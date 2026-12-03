
from tools.scoring import calculate_weighted_scores


def build_decision_matrix(
    criteria_weights,
    alternatives_scores,
    criterion_directions=None,
):
    """
    Validate decision data, build the matrix,
    and calculate the final weighted ranking.
    """

    if not criteria_weights:
        raise ValueError("At least one criterion is required.")

    if not alternatives_scores:
        raise ValueError("At least one alternative is required.")

    criteria = list(criteria_weights.keys())

    matrix = []

    for alternative, scores in alternatives_scores.items():

        if not isinstance(scores, dict):
            raise ValueError(
                f"Scores for {alternative} must be a dictionary."
            )

        if set(scores.keys()) != set(criteria):
            raise ValueError(
                f"Scores for {alternative} do not match the criteria."
            )

        row = {
            "alternative": alternative,
            "scores": scores
        }

        matrix.append(row)

    directions = {
        criterion: (criterion_directions or {}).get(criterion, "higher")
        for criterion in criteria
    }

    # Calculate scores internally
    ranking = calculate_weighted_scores(
        criteria_weights,
        alternatives_scores,
        directions,
    )

    return {
        "decision_matrix": matrix,
        "ranking": ranking,
        "criterion_directions": directions,
    }
