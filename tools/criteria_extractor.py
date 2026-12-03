
import json
import math
import ollama


EXTRACTION_INSTRUCTIONS = """
Extract a draft decision context from the user's text.

Return one JSON object with exactly these keys:
{
  "topic": string or null,
  "alternatives": [string],
  "criteria": [string],
  "weights": {criterion: number},
  "directions": {criterion: "higher" or "lower"},
  "scores": {alternative: {criterion: number}},
  "missing_information": [string]
}

STRICT RULES:
1. Extract only information explicitly provided by the user.
2. Never invent alternative names or use placeholders.
3. Never invent numerical weights or scores.
4. If the user gives relative importance without exact numbers,
   leave weights empty.
5. Always include all seven keys.
6. If information is missing, use empty lists or objects.
7. Infer a direction only when its meaning is clear.
8. Never make a recommendation or calculate a ranking.
9. Combine follow-up messages only when they clearly refer to
   the same decision.
10. Return valid JSON only.

DIRECTION RULES:
- Tuition fees, costs, expenses, and prices: lower.
- Academic reputation, quality, job opportunities, salary,
  performance, and reliability: higher.
- If unclear, do not include a direction.

ALTERNATIVES RULE:
Only include actual named alternatives stated by the user.
Do not include counts, categories, or generic labels.

Return valid JSON only.
""".strip()


def infer_direction(criterion):
    """Infer direction using deterministic rules."""

    name = " ".join(criterion.lower().replace("_", " ").split())

    lower_keywords = (
        "tuition", "fees", "cost", "costs",
        "expenses", "price", "prices",
    )

    higher_keywords = (
        "reputation", "quality", "job opportunities",
        "employment opportunities", "salary",
        "performance", "reliability",
    )

    if any(word in name for word in lower_keywords):
        return "lower"

    if any(word in name for word in higher_keywords):
        return "higher"

    return None


def extract_decision_context(request_text, model):
    """Extract and validate decision details."""

    if not isinstance(request_text, str) or not request_text.strip():
        raise ValueError("A non-empty decision request is required.")

    response = ollama.chat(
        model=model,
        format="json",
        messages=[
            {"role": "system", "content": EXTRACTION_INSTRUCTIONS},
            {"role": "user", "content": request_text.strip()},
        ],
    )

    try:
        extracted = json.loads(response.message.content)
    except (AttributeError, json.JSONDecodeError) as error:
        raise ValueError("The model returned invalid decision data.") from error

    required_fields = {
        "topic", "alternatives", "criteria", "weights",
        "directions", "scores", "missing_information",
    }

    if not isinstance(extracted, dict):
        raise ValueError("The extracted decision data must be an object.")

    if set(extracted) - required_fields:
        raise ValueError("The model returned unexpected fields.")

    defaults = {
        "topic": None,
        "alternatives": [],
        "criteria": [],
        "weights": {},
        "directions": {},
        "scores": {},
        "missing_information": [],
    }

    for field, default_value in defaults.items():
        extracted.setdefault(field, default_value)

    for field in ("weights", "directions", "scores"):
        if extracted[field] is None:
            extracted[field] = {}

    if extracted["topic"] is not None and not isinstance(extracted["topic"], str):
        raise ValueError("The extracted topic must be text or null.")

    for field in ("alternatives", "criteria", "missing_information"):
        value = extracted[field]
        if not isinstance(value, list) or not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError(f"Extracted {field} must be a list of text values.")

    for field in ("weights", "directions", "scores"):
        if not isinstance(extracted[field], dict):
            raise ValueError(f"Extracted {field} must be an object.")

    # Clean generic alternative labels.
    generic_names = {
        "university", "universities", "two universities",
        "three universities", "college", "colleges",
        "two colleges", "laptop", "laptops",
        "company", "companies", "option", "options",
        "alternative", "alternatives", "two alternatives",
        "university a", "university b", "university 1",
        "university 2", "option a", "option b",
        "option 1", "option 2",
    }

    extracted["alternatives"] = [
        name.strip()
        for name in extracted["alternatives"]
        if name.strip().lower() not in generic_names
        and name.strip()
    ]

    # Validate weights.
    for criterion, weight in extracted["weights"].items():
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError(
                f"Weight for {criterion} must be a finite, non-negative number."
            )

    # Normalize and infer directions.
    normalized_directions = {}

    for criterion in extracted["criteria"]:
        direction_key = next(
            (
                key for key in extracted["directions"]
                if key.strip().casefold() == criterion.strip().casefold()
            ),
            None,
        )
        direction = (
            extracted["directions"].get(direction_key)
            if direction_key is not None
            else None
        )

        if isinstance(direction, str):
            direction = direction.strip().lower()

        if direction not in ("higher", "lower"):
            direction = infer_direction(criterion)

        if direction:
            normalized_directions[criterion] = direction

    extracted["directions"] = normalized_directions

    # Validate scores.
    for alternative, scores in extracted["scores"].items():
        if not isinstance(scores, dict):
            raise ValueError(f"Scores for {alternative} must be an object.")

        for criterion, score in scores.items():
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 1 <= score <= 10
            ):
                raise ValueError(
                    f"Score for {alternative} / {criterion} must be from 1 to 10."
                )

    # Rebuild missing information.
    extracted["missing_information"] = []

    if len(extracted["alternatives"]) < 2:
        extracted["missing_information"].append("Alternative names")

    if not extracted["criteria"]:
        extracted["missing_information"].append("Criteria")

    weight_keys = {key.strip().casefold() for key in extracted["weights"]}
    all_weights_present = bool(extracted["criteria"]) and all(
        criterion.strip().casefold() in weight_keys
        for criterion in extracted["criteria"]
    )
    if not all_weights_present:
        extracted["missing_information"].append("Criteria weights")

    missing_directions = [
        criterion for criterion in extracted["criteria"]
        if criterion not in extracted["directions"]
    ]
    for criterion in missing_directions:
        extracted["missing_information"].append(
            f"Criterion direction: {criterion}"
        )

    scores_complete = bool(extracted["alternatives"] and extracted["criteria"])
    for alternative in extracted["alternatives"]:
        score_key = next(
            (
                key for key in extracted["scores"]
                if key.strip().casefold() == alternative.strip().casefold()
            ),
            None,
        )
        scores = extracted["scores"].get(score_key, {}) if score_key else {}
        score_keys = {key.strip().casefold() for key in scores}
        if not all(criterion.strip().casefold() in score_keys
                   for criterion in extracted["criteria"]):
            scores_complete = False
            break

    if not scores_complete:
        extracted["missing_information"].append(
            "Alternative data for each criterion"
        )

    return extracted
