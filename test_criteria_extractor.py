
from tools.criteria_extractor import extract_decision_context

MODEL = "qwen2.5:3b"

request = """
I want to compare two universities.
The criteria are tuition fees, academic reputation,
and job opportunities.

I care more about job opportunities than tuition fees.
"""

result = extract_decision_context(request, MODEL)

print("=== Extracted Decision Context ===")

for key, value in result.items():
    print(f"\n{key}: {value}")
