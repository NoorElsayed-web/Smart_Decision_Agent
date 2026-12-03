import socket
import unittest
from unittest.mock import patch

from tools.source_reader import read_source


class FakeResponse:
    status_code = 200
    is_redirect = False
    is_permanent_redirect = False
    url = "https://example.com/report"
    headers = {"Content-Type": "text/html; charset=utf-8"}

    def __init__(self, body=b""):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        yield self.body


class FakeSession:
    def __init__(self, response):
        self.headers = {}
        self.response = response
        self.get_calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return self.response


def public_dns_record():
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


class SourceReaderTests(unittest.TestCase):
    def test_extracts_title_date_and_readable_text(self):
        html = b"""<html><head><title>Official report</title>
        <meta property='article:published_time' content='2026-11-01'></head>
        <body><nav>Navigation</nav><main><p>Graduate employment outcomes improved.</p></main>
        <script>ignore this script</script></body></html>"""
        session = FakeSession(FakeResponse(html))

        with patch("tools.source_reader.socket.getaddrinfo", return_value=public_dns_record()), \
             patch("tools.source_reader.requests.Session", return_value=session):
            result = read_source("https://example.com/report")

        self.assertEqual(result["title"], "Official report")
        self.assertEqual(result["published_at"], "2026-11-01")
        self.assertIn("Graduate employment outcomes improved.", result["content"])
        self.assertNotIn("Navigation", result["content"])
        self.assertEqual(result["evidence_level"], "page_content_fetched")

    def test_blocks_local_ip_urls(self):
        with self.assertRaisesRegex(ValueError, "public IP"):
            read_source("https://127.0.0.1/admin")

    def test_rechecks_redirect_targets(self):
        response = FakeResponse()
        response.is_redirect = True
        response.headers = {"Location": "https://127.0.0.1/private"}
        session = FakeSession(response)

        with patch("tools.source_reader.socket.getaddrinfo", return_value=public_dns_record()), \
             patch("tools.source_reader.requests.Session", return_value=session):
            with self.assertRaisesRegex(ValueError, "public IP"):
                read_source("https://example.com/start")

        self.assertEqual(len(session.get_calls), 1)


if __name__ == "__main__":
    unittest.main()
