import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import agent


class AgentWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.original_context = agent.current_context
        self.original_pending = agent.pending_decision
        self.original_confirmed = agent.last_confirmed_decision
        self.original_conversation = list(agent.conversation)
        self.original_evidence = copy.deepcopy(agent.evidence_store)
        self.original_sources = copy.deepcopy(agent.source_content_store)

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
    def tool_call(name, arguments):
        return SimpleNamespace(
            function=SimpleNamespace(name=name, arguments=arguments)
        )

    def test_weights_accumulate_across_followups(self):
        criteria = ["Tuition fees", "Academic reputation", "Job opportunities"]
        extracted = {
            "topic": "University comparison",
            "alternatives": ["Benha University", "Cairo University"],
            "criteria": criteria,
            "weights": {},
            "directions": {
                "Tuition fees": "lower",
                "Academic reputation": "higher",
                "Job opportunities": "higher",
            },
            "scores": {
                "Benha University": dict(zip(criteria, [2, 3, 5])),
                "Cairo University": dict(zip(criteria, [2, 3, 5])),
            },
            "missing_information": [
                "Criteria weights",
                "Alternative data for each criterion",
            ],
        }
        agent.current_context = {
            **copy.deepcopy(extracted),
            "scores": {},
        }
        agent.conversation[:] = [
            self.original_conversation[0],
            {"role": "user", "content": "Compare Benha University and Cairo University."},
        ]
        agent.evidence_store.clear()
        agent.source_content_store.clear()

        with patch.object(agent, "extract_decision_context", return_value=extracted):
            result = None
            for message in (
                "Tuition fees: 2",
                "Academic reputation: 3",
                "Job opportunities: 5",
            ):
                agent.conversation.append({"role": "user", "content": message})
                result = agent.execute_tool(
                    self.tool_call("extract_decision_context", {"request_text": message})
                )

        self.assertEqual(
            result["weights"],
            {"Tuition fees": 2, "Academic reputation": 3, "Job opportunities": 5},
        )
        self.assertEqual(result["scores"], {})
        self.assertNotIn("Criteria weights", result["missing_information"])
        agent._validate_context_for_research()

    def test_confirm_does_not_save_until_save_command(self):
        agent.current_context = {
            "topic": "Choosing a tool",
            "alternatives": ["A", "B"],
            "criteria": ["Quality"],
        }
        agent.pending_decision = {
            "criteria_weights": {"Quality": 1},
            "alternatives_scores": {"A": {"Quality": 7}, "B": {"Quality": 9}},
            "criterion_directions": {"Quality": "higher"},
            "evidence_urls": {"A": {"Quality": ["https://example.com/a"]}},
            "rationales": {"A": {"Quality": "A rationale"}},
        }
        agent.last_confirmed_decision = None

        with patch.object(agent, "save_decision", return_value=41) as save_mock:
            result = agent.confirm_pending_decision()
            save_mock.assert_not_called()
            self.assertEqual(result["ranking"][0]["alternative"], "B")

            decision_id = agent.save_confirmed_decision()
            self.assertEqual(decision_id, 41)
            self.assertEqual(agent.save_confirmed_decision(), 41)
            save_mock.assert_called_once()

    def test_save_is_rejected_before_a_confirmed_result(self):
        agent.last_confirmed_decision = None
        with self.assertRaisesRegex(ValueError, "no confirmed decision"):
            agent.save_confirmed_decision()

    def test_refusal_to_proceed_does_not_call_model_or_search(self):
        agent.conversation[:] = [
            self.original_conversation[0],
            {"role": "assistant", "content": "Would you like to proceed with this search?"},
        ]
        with patch.object(agent.ollama, "chat") as chat_mock:
            answer = agent.run_agent("no")
        chat_mock.assert_not_called()
        self.assertIn("won't start the search", answer)

    def test_cancel_clears_context_pending_decision_and_evidence(self):
        agent.current_context = {"topic": "Active"}
        agent.pending_decision = {"draft": True}
        agent.last_confirmed_decision = {"saved_id": None}
        agent.evidence_store[("a", "quality")] = {"https://example.com"}
        agent.source_content_store[("a", "quality")] = {
            "https://example.com": {"content": "evidence"}
        }
        agent.conversation.append({"role": "user", "content": "Active decision"})

        message = agent.cancel_decision()

        self.assertIsNone(agent.current_context)
        self.assertIsNone(agent.pending_decision)
        self.assertIsNone(agent.last_confirmed_decision)
        self.assertEqual(agent.evidence_store, {})
        self.assertEqual(agent.source_content_store, {})
        self.assertEqual(len(agent.conversation), 1)
        self.assertIn("cancelled", message)

    def test_agent_can_complete_more_than_six_tool_rounds(self):
        def response(tool_calls=None, content=""):
            return SimpleNamespace(message=SimpleNamespace(
                tool_calls=tool_calls or [], content=content
            ))

        calls = [self.tool_call("calculator", {
            "operation": "add", "a": index, "b": 1
        }) for index in range(7)]
        responses = [response([tool_call]) for tool_call in calls]
        responses.append(response(content="Workflow complete."))

        with patch.object(agent.ollama, "chat", side_effect=responses) as chat_mock:
            result = agent.run_agent("Continue the current decision.")

        self.assertEqual(result, "Workflow complete.")
        self.assertEqual(chat_mock.call_count, 8)

    def test_named_universities_are_recovered_from_followup(self):
        self.assertEqual(
            agent.extract_named_institution_pairs(
                "Benha University and Cairo University. Tuition fees: 2"
            ),
            ["Benha University", "Cairo University"],
        )

    def test_proposal_requires_fetched_sources_for_every_pair(self):
        agent.current_context = {
            "topic": "Tool comparison",
            "alternatives": ["A", "B"],
            "criteria": ["Quality"],
            "weights": {"Quality": 1},
            "directions": {"Quality": "higher"},
        }
        url_a = "https://example.com/a"
        url_b = "https://example.com/b"
        agent.evidence_store.clear()
        agent.evidence_store[("a", "quality")] = {url_a}
        agent.evidence_store[("b", "quality")] = {url_b}
        agent.source_content_store.clear()

        proposal = {
            "criteria_weights": {"Quality": 1},
            "alternatives_scores": {"A": {"Quality": 7}, "B": {"Quality": 9}},
            "criterion_directions": {"Quality": "higher"},
            "evidence_urls": {
                "A": {"Quality": [url_a]},
                "B": {"Quality": [url_b]},
            },
            "rationales": {
                "A": {"Quality": "Evidence supports a 7."},
                "B": {"Quality": "Evidence supports a 9."},
            },
        }

        with self.assertRaisesRegex(ValueError, "Read at least one source page"):
            agent._validate_proposal(proposal)

        agent.source_content_store[("a", "quality")] = {
            url_a: {"url": url_a, "content": "Source A"}
        }
        agent.source_content_store[("b", "quality")] = {
            url_b: {"url": url_b, "content": "Source B"}
        }
        accepted = agent._validate_proposal(proposal)
        self.assertEqual(accepted["alternatives_scores"]["B"]["Quality"], 9)


if __name__ == "__main__":
    unittest.main()
