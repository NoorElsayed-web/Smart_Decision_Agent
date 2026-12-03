import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import agent


class UniversityWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.original_context = copy.deepcopy(agent.current_context)
        self.original_pending = copy.deepcopy(agent.pending_decision)
        self.original_confirmed = copy.deepcopy(agent.last_confirmed_decision)
        self.original_conversation = list(agent.conversation)
        self.original_evidence = copy.deepcopy(agent.evidence_store)
        self.original_sources = copy.deepcopy(agent.source_content_store)
        agent.reset_conversation()

    def tearDown(self):
        agent.current_context = self.original_context
        agent.pending_decision = self.original_pending
        agent.last_confirmed_decision = self.original_confirmed
        agent.conversation[:] = self.original_conversation
        agent.evidence_store.clear()
        agent.evidence_store.update(self.original_evidence)
        agent.source_content_store.clear()
        agent.source_content_store.update(self.original_sources)

    @staticmethod
    def call(name, arguments):
        return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))

    def test_university_decision_research_proposal_confirm_and_save(self):
        alternatives = ["Benha University", "Cairo University"]
        criteria = ["Tuition fees", "Academic reputation", "Job opportunities"]
        weights = {"Tuition fees": 2, "Academic reputation": 3, "Job opportunities": 5}
        directions = {"Tuition fees": "lower", "Academic reputation": "higher", "Job opportunities": "higher"}
        agent.current_context = {
            "topic": "University comparison",
            "alternatives": alternatives,
            "criteria": criteria,
            "weights": weights,
            "directions": directions,
        }

        urls = {}
        for alternative in alternatives:
            for criterion in criteria:
                url = f"https://example.com/{alternative.split()[0].lower()}/{criterion.split()[0].lower()}"
                urls[(alternative, criterion)] = url
                with patch.object(agent, "search_web", return_value={
                    "results": [{"url": url, "title": criterion, "snippet": "Test search result"}]
                }) as search_mock:
                    result = agent.execute_tool(self.call(
                        "search_web", {"query": f"{alternative} {criterion} Egypt"}
                    ))
                search_mock.assert_called_once()
                self.assertEqual(result["results"][0]["url"], url)

                with patch.object(agent, "read_source", return_value={
                    "url": url,
                    "title": criterion,
                    "content": f"Test evidence for {alternative} and {criterion}.",
                }):
                    page = agent.execute_tool(self.call("read_source", {"url": url}))
                self.assertIn("Test evidence", page["content"])

        scores = {
            "Benha University": {"Tuition fees": 8, "Academic reputation": 6, "Job opportunities": 6},
            "Cairo University": {"Tuition fees": 6, "Academic reputation": 9, "Job opportunities": 9},
        }
        proposal = {
            "criteria_weights": weights,
            "alternatives_scores": scores,
            "criterion_directions": directions,
            "evidence_urls": {
                alternative: {
                    criterion: [urls[(alternative, criterion)]] for criterion in criteria
                } for alternative in alternatives
            },
            "rationales": {
                alternative: {
                    criterion: f"Test rationale for {criterion}." for criterion in criteria
                } for alternative in alternatives
            },
        }
        accepted = agent.execute_tool(self.call("propose_decision", proposal))
        self.assertEqual(accepted["status"], "pending_user_review")
        self.assertIsNotNone(agent.pending_decision)

        with patch.object(agent, "save_decision", return_value=123) as save_mock:
            result = agent.confirm_pending_decision()
            self.assertEqual(result["ranking"][0]["alternative"], "Cairo University")
            save_mock.assert_not_called()
            self.assertEqual(agent.save_confirmed_decision(), 123)
            save_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
