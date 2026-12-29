"""Tests for the Docker Hub tag guard, without network or credentials."""

import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "docker_hub_tag_state.py"
SPEC = importlib.util.spec_from_file_location("docker_hub_tag_state", SCRIPT)
guard = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = guard
SPEC.loader.exec_module(guard)

CONTROL = "known-tag"
TARGET = "new-tag"


def registry(**statuses):
    """A fake HEAD function: tag -> status (None = network error)."""
    calls = []

    def head(tag):
        calls.append(tag)
        return statuses[tag]

    head.calls = calls
    return head


class TagStateTest(unittest.TestCase):
    def test_absent_only_after_the_control_tag_is_visible(self):
        head = registry(**{CONTROL: 200, TARGET: 404})
        self.assertEqual(guard.tag_state(head, TARGET, CONTROL), "absent")
        self.assertEqual(head.calls, [CONTROL, TARGET])

    def test_present(self):
        self.assertEqual(guard.tag_state(registry(**{CONTROL: 200, TARGET: 200}), TARGET, CONTROL), "present")

    def test_a_404_is_not_trusted_when_the_control_tag_is_invisible(self):
        # A token without access to a private repository gets 404 for every tag.
        with self.assertRaises(guard.TagStateUnknown):
            guard.tag_state(registry(**{CONTROL: 404, TARGET: 404}), TARGET, CONTROL)

    def test_registry_errors_are_unknown(self):
        for status in (401, 403, 429, 500, 503, None):
            with self.subTest(status=status), self.assertRaises(guard.TagStateUnknown):
                guard.tag_state(registry(**{CONTROL: 200, TARGET: status}), TARGET, CONTROL)

    def test_control_errors_are_unknown(self):
        for status in (401, 429, 502, None):
            with self.subTest(status=status), self.assertRaises(guard.TagStateUnknown):
                guard.tag_state(registry(**{CONTROL: status, TARGET: 404}), TARGET, CONTROL)


class RetryTest(unittest.TestCase):
    def test_transient_errors_are_retried_until_a_definite_answer(self):
        answers = iter([503, None, 404])
        sleeps = []
        head = guard.with_retries(lambda tag: next(answers), sleep=sleeps.append)
        self.assertEqual(head(TARGET), 404)
        self.assertEqual(sleeps, [2, 4])

    def test_persistent_rate_limit_stays_an_error(self):
        head = guard.with_retries(lambda tag: 429, sleep=lambda seconds: None)
        self.assertEqual(head(TARGET), 429)

    def test_definite_answers_are_not_retried(self):
        calls = []
        head = guard.with_retries(lambda tag: calls.append(tag) or 401, sleep=lambda seconds: None)
        self.assertEqual(head(TARGET), 401)
        self.assertEqual(len(calls), 1)


class MainTest(unittest.TestCase):
    def test_missing_credentials_are_unknown(self):
        saved = {key: guard.os.environ.pop(key, None) for key in ("DOCKERHUB_USERNAME", "DOCKERHUB_TOKEN")}
        try:
            self.assertEqual(guard.main(["roboflow/l4t-ml", TARGET, CONTROL]), guard.EXIT_UNKNOWN)
        finally:
            for key, value in saved.items():
                if value is not None:
                    guard.os.environ[key] = value

    def test_wrong_arguments_are_unknown(self):
        self.assertEqual(guard.main(["roboflow/l4t-ml"]), guard.EXIT_UNKNOWN)


if __name__ == "__main__":
    unittest.main()
