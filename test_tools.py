
from tools.calculator import calculator
from tools.wikipedia_search import search_wikipedia
from tools.database import save_decision, get_decisions


# Test Calculator
print("=== Calculator ===")
print(calculator("multiply", 10, 5))


# Test Wikipedia
print("\n=== Wikipedia ===")
print(search_wikipedia("Python programming language"))


# Test Database
print("\n=== Database ===")

decision_id = save_decision(
    topic="Choosing a programming language",
    alternatives=["Python", "JavaScript"],
    recommendation="JavaScript",
    reasoning="Suitable for the user's web development goal."
)

print("Saved decision ID:", decision_id)

print("\nSaved Decisions:")
for decision in get_decisions():
    print(decision)
