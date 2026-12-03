import tempfile
import sqlite3
import json
from contextlib import closing
import unittest
from pathlib import Path
from unittest.mock import patch

import tools.database as database


class DecisionDatabaseTests(unittest.TestCase):
    def test_save_and_read_round_trip_in_temporary_database(self):
        with tempfile.TemporaryDirectory() as directory:
            test_db = Path(directory) / "decisions.db"
            with patch.object(database, "DB_PATH", test_db):
                decision_id = database.save_decision(
                    "University comparison",
                    ["Benha University", "Cairo University"],
                    "Cairo University",
                    "Higher weighted score",
                )
                decisions = database.get_decisions()

        self.assertEqual(decision_id, 1)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0]["recommendation"], "Cairo University")
        self.assertEqual(
            decisions[0]["alternatives"],
            ["Benha University", "Cairo University"],
        )

    def test_migrates_legacy_alternative_formats_to_json_lists(self):
        with tempfile.TemporaryDirectory() as directory:
            test_db = Path(directory) / "decisions.db"
            with closing(sqlite3.connect(test_db)) as connection, connection:
                connection.execute("""
                    CREATE TABLE decisions (
                        id INTEGER PRIMARY KEY, topic TEXT NOT NULL,
                        alternatives TEXT NOT NULL, recommendation TEXT NOT NULL,
                        reasoning TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)
                connection.executemany(
                    "INSERT INTO decisions (id, topic, alternatives, recommendation) VALUES (?, ?, ?, ?)",
                    [
                        (1, "Legacy JSON string", '"Benha University, Cairo University"', "Cairo University"),
                        (2, "Legacy plain text", "Benha University, Cairo University", "Benha University"),
                        (3, "Current JSON list", '["Benha University", "Cairo University"]', "Cairo University"),
                    ],
                )

            with patch.object(database, "DB_PATH", test_db):
                decisions = database.get_decisions()
                with closing(sqlite3.connect(test_db)) as connection, connection:
                    stored = connection.execute(
                        "SELECT alternatives FROM decisions ORDER BY id"
                    ).fetchall()

        self.assertEqual([row["alternatives"] for row in decisions], [
            ["Benha University", "Cairo University"],
            ["Benha University", "Cairo University"],
            ["Benha University", "Cairo University"],
        ])
        self.assertTrue(all(json.loads(value) == ["Benha University", "Cairo University"] for (value,) in stored))

    def test_save_rejects_recommendation_outside_alternatives(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(database, "DB_PATH", Path(directory) / "decisions.db"):
                with self.assertRaisesRegex(ValueError, "must match one of the alternatives"):
                    database.save_decision("Topic", ["A", "B"], "C", "Reason")


if __name__ == "__main__":
    unittest.main()
