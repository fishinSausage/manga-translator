"""A slow reply must not be sent again: OpenAI may still finish and bill the first request."""
import unittest
from unittest.mock import patch

import requests

import core.services.translation  # noqa: F401  (loads the endpoints package in the app's import order)
from utils.endpoints import openai as endpoint
from utils.exceptions import TranslationError


def call(**kwargs):
    return endpoint.call_openai_endpoint(api_key="local-test-only", model_name="gpt-5.4-2026-03-05",
                                         parts=[dict(text="page")], generation_config={}, **kwargs)


class ReplyTimeoutTests(unittest.TestCase):
    def test_the_reply_wait_allows_minutes_of_reasoning(self):
        with patch.object(endpoint.requests, "post", side_effect=requests.exceptions.ReadTimeout("slow")) as post:
            with self.assertRaises(TranslationError):
                call()
        self.assertEqual(post.call_args.kwargs["timeout"], (15, 600))

    def test_a_reply_timeout_is_not_sent_again(self):
        with patch.object(endpoint.requests, "post", side_effect=requests.exceptions.ReadTimeout("slow")) as post, \
                patch.object(endpoint.time, "sleep"):
            with self.assertRaises(TranslationError) as raised:
                call()
        self.assertEqual(post.call_count, 1)
        self.assertIn("did not reply within 600 seconds", str(raised.exception))
        self.assertIn("not sent again", str(raised.exception))

    def test_a_connection_failure_is_still_retried(self):
        # Nothing reached OpenAI, so another attempt cannot be billed twice.
        with patch.object(endpoint.requests, "post", side_effect=requests.exceptions.ConnectionError("down")) as post, \
                patch.object(endpoint.time, "sleep"):
            with self.assertRaises(TranslationError):
                call()
        self.assertEqual(post.call_count, 4)


if __name__ == "__main__":
    unittest.main()
