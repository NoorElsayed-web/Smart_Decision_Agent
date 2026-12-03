import unittest
from unittest.mock import patch

from tools.web_search import search_web


class WebSearchTests(unittest.TestCase):
    def test_uses_bounded_multi_provider_search_and_normalizes_results(self):
        mocked_ddgs = patch("tools.web_search.DDGS").start()
        self.addCleanup(patch.stopall)
        instance = mocked_ddgs.return_value.__enter__.return_value
        instance.text.return_value = [{
            "title": "Cairo University",
            "body": "Official university information",
            "href": "https://cu.edu.eg/",
        }]

        result = search_web("Cairo University reputation")

        mocked_ddgs.assert_called_once_with(timeout=8)
        instance.text.assert_called_once_with(
            "Cairo University reputation",
            max_results=6,
            backend="duckduckgo,brave,yahoo",
        )
        self.assertEqual(result["results"][0]["url"], "https://cu.edu.eg/")
        self.assertNotIn("error", result)

    def test_returns_explicit_error_when_providers_fail(self):
        mocked_ddgs = patch("tools.web_search.DDGS").start()
        self.addCleanup(patch.stopall)
        mocked_ddgs.return_value.__enter__.return_value.text.side_effect = TimeoutError("offline")

        result = search_web("Cairo University reputation")

        self.assertEqual(result["results"], [])
        self.assertEqual(result["error"], "offline")

    def test_explains_empty_provider_response(self):
        mocked_ddgs = patch("tools.web_search.DDGS").start()
        self.addCleanup(patch.stopall)
        mocked_ddgs.return_value.__enter__.return_value.text.return_value = []

        result = search_web("Cairo University reputation")

        self.assertIn("firewall", result["error"])


if __name__ == "__main__":
    unittest.main()
