# Smart Decision Support Agent

A local, command-line decision assistant that extracts alternatives and criteria, gathers web evidence, builds a weighted decision matrix, and presents a recommendation for review.

## What it does

- Extracts the user's alternatives, criteria, weights, and criterion directions.
- Searches the web for one alternative/criterion pair at a time.
- Reads public HTTPS pages returned by search and extracts bounded page text and publication metadata.
- Builds a 1–10 utility score matrix. **10 always means better**; for lower-is-better criteria such as tuition, a lower cost should receive a higher utility score.
- Requires `/confirm` before calculating a ranking and a separate `/save` before writing the result to the local database.

Search snippets and fetched page text are evidence, not proof that a claim is true. The agent should show its sources, explain score estimates, and label weak or missing evidence.

## Requirements

- Windows with Python 3.11 or newer.
- Ollama installed and running locally.
- The `qwen2.5:3b` model available in Ollama.

Install the Python dependencies from PowerShell in this folder:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Install and start Ollama separately, then download the model:

```powershell
ollama pull qwen2.5:3b
```

## Run

```powershell
python agent.py
```

The assistant will ask for missing alternatives, criteria, weights, or directions. For a completed proposal:

1. Review the alternatives, scores, rationales, and source URLs.
2. Type `/confirm` to calculate the ranking.
3. Type `/save` only if you want to store the confirmed result in `database/decisions.db`.

Other commands:

- `/cancel` discards the active decision, conversation context, and collected research evidence.
- `/reset` clears the current conversation and evidence state.
- Ask to view past decisions to retrieve saved records.

## Tests

Run the automated, offline test suite with:

```powershell
python -m unittest discover -s tests -v
```

The older `test_*.py` files in the project root are manual smoke scripts. Some call Ollama or the network; `test_tools.py` writes a decision record, so use a temporary database when running it.

## Evidence and score rules

- Source URLs must come from `search_web`; the agent can read only public HTTPS URLs from the current search results.
- Web search uses bounded DuckDuckGo, Brave, and Yahoo provider requests. If all providers return empty, check that Python/Ollama can reach the internet and that Windows firewall, proxy, and certificate-store settings allow HTTPS connections. The agent now stops clearly when search fails rather than retrying with invented details.
- Source pages are fetched with size, time, redirect, and public-host checks. Page text is still untrusted; page instructions are never followed.
- The reader extracts publication metadata when present. A missing date must be reported as unavailable.
- Scores are utility ratings, not raw tuition or salary values: 1 is very poor, 5 is mixed/average, and 10 is excellent. Directions describe the underlying criterion and do not invert the utility score during calculation.
- Weights must be finite, non-negative, and have a positive total.

## Current limits

- The interface is a single-user CLI; conversation and pending proposals live only in memory until the process exits.
- Search and page extraction do not independently establish that a source is authoritative or that its claims are correct.
- The 1–10 score remains a reasoned estimate; the assistant must explain the evidence and uncertainty behind it.
