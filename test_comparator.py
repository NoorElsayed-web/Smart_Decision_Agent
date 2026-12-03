
from tools.comparator import build_decision_matrix

criteria_weights = {
    "Ease of Learning": 40,
    "Web Job Opportunities": 35,
    "Versatility": 25
}

alternatives_scores = {
    "Python": {
        "Ease of Learning": 9,
        "Web Job Opportunities": 7,
        "Versatility": 10
    },
    "JavaScript": {
        "Ease of Learning": 8,
        "Web Job Opportunities": 10,
        "Versatility": 8
    }
}

result = build_decision_matrix(
    criteria_weights,
    alternatives_scores
)

print("=== Decision Matrix ===")
print(result)
