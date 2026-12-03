
from tools.scoring import calculate_weighted_scores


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


results = calculate_weighted_scores(
    criteria_weights,
    alternatives_scores
)


print("=== Decision Results ===")

for result in results:
    print(f"\nRank: {result['rank']}")
    print(f"Alternative: {result['alternative']}")
    print(f"Total Score: {result['total_score']}")
    print(f"Breakdown: {result['breakdown']}")
