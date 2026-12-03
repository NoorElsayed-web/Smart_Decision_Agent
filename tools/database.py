
import sqlite3
import json
from contextlib import closing
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "database" / "decisions.db"


def _normalize_alternatives(value):
    """Read both current JSON lists and legacy text/JSON-string records."""
    parsed = value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        if isinstance(parsed, str):
            parsed = parsed.split(",")

    if not isinstance(parsed, (list, tuple)):
        parsed = [parsed]
    return [str(item).strip() for item in parsed if str(item).strip()]


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(DB_PATH)) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    alternatives TEXT NOT NULL,
                    recommendation TEXT NOT NULL,
                    reasoning TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            rows = connection.execute(
                "SELECT id, alternatives FROM decisions"
            ).fetchall()
            for decision_id, raw_alternatives in rows:
                normalized = json.dumps(
                    _normalize_alternatives(raw_alternatives),
                    ensure_ascii=False,
                )
                if normalized != raw_alternatives:
                    connection.execute(
                        "UPDATE decisions SET alternatives = ? WHERE id = ?",
                        (normalized, decision_id),
                    )


def save_decision(topic, alternatives, recommendation, reasoning):
    alternatives = _normalize_alternatives(alternatives)
    if not alternatives:
        raise ValueError("At least one alternative is required.")
    canonical_recommendation = next(
        (name for name in alternatives if name.casefold() == str(recommendation).strip().casefold()),
        None,
    )
    if canonical_recommendation is None:
        raise ValueError("The recommendation must match one of the alternatives.")
    init_db()

    with closing(sqlite3.connect(DB_PATH)) as connection:
        with connection:
            cursor = connection.execute("""
                INSERT INTO decisions
                (topic, alternatives, recommendation, reasoning)
                VALUES (?, ?, ?, ?)
            """, (
                topic,
                json.dumps(alternatives),
                canonical_recommendation,
                reasoning
            ))

            return cursor.lastrowid


def get_decisions():
    init_db()

    with closing(sqlite3.connect(DB_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        with connection:
            rows = connection.execute("""
                SELECT * FROM decisions ORDER BY created_at DESC
            """).fetchall()

        results = []

        for row in rows:
            decision = dict(row)
            decision["alternatives"] = _normalize_alternatives(
                decision["alternatives"]
            )
            results.append(decision)

        return results
