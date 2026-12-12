#!/usr/bin/env python3
"""
Unit-Tests für die Trainingslauf-Auswertung (test_training_eval.py).
Deckt Evaluierungslogik, Parsing, Rate-Limit-Retries und Drive-Mocks ab.
"""

import unittest
from unittest.mock import patch, MagicMock
from googleapiclient.errors import HttpError
import httplib2

from scripts.training_eval.training_eval import (
    DataLoader,
    Evaluator,
    OutputWriter,
    DriveFileSearcher,
    retry_on_rate_limit
)


class TestDataLoader(unittest.TestCase):
    """Tests für das Parsen und Laden von JSON-Daten."""

    def test_parse_data_valid(self):
        raw_data = [
            {
                "id": 101,
                "gruppe": "code20",
                "lang": "python",
                "frage": "Was ist 2+2?",
                "ziel": "4",
                "antwort": "4"
            },
            {
                "id": 102,
                "gruppe": "final12",
                "lang": "rust",
                "frage": "Kompiliert das?",
                "ziel": "ja",
                "antwort": "nein"
            }
        ]
        parsed = DataLoader.parse_data(raw_data, "test_file.json")
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["id"], "101")
        self.assertTrue(parsed[0]["exakt"])
        self.assertEqual(parsed[1]["id"], "102")
        self.assertFalse(parsed[1]["exakt"])

    def test_parse_data_invalid_structure(self):
        parsed = DataLoader.parse_data({"key": "value"}, "invalid.json")
        self.assertEqual(parsed, [])

    def test_parse_data_explicit_exakt_flag(self):
        raw_data = [
            {"id": "1", "ziel": "A", "antwort": "B", "exakt": True}
        ]
        parsed = DataLoader.parse_data(raw_data)
        self.assertTrue(parsed[0]["exakt"])


class TestEvaluator(unittest.TestCase):
    """Tests für die Vergleichs- und Evaluierungslogik."""

    def setUp(self):
        self.case_1_before = {
            "id": "1", "gruppe": "code20", "lang": "py", "antwort": "alt", "ziel": "gut", "exakt": False
        }
        self.case_2_before = {
            "id": "2", "gruppe": "code20", "lang": "py", "antwort": "gut", "ziel": "gut", "exakt": True
        }
        self.case_3_before = {
            "id": "3", "gruppe": "final12", "lang": "rs", "antwort": "gut", "ziel": "gut", "exakt": True
        }

    def test_evaluate_cases_success(self):
        before = [self.case_1_before, self.case_2_before, self.case_3_before]

        case_1_after = {**self.case_1_before, "antwort": "gut", "exakt": True}
        case_2_after = {**self.case_2_before, "antwort": "falsch", "exakt": False}
        case_3_after = {**self.case_3_before}

        after = [case_1_after, case_2_after, case_3_after]

        results = Evaluator.evaluate_cases(before, after)

        self.assertNotIn("error", results)
        self.assertIn("code20", results)
        self.assertIn("final12", results)

        c20 = results["code20"]
        self.assertEqual(c20["neu_richtig"], 1)
        self.assertEqual(c20["neu_falsch"], 1)
        self.assertEqual(len(c20["geändert"]), 2)
        self.assertEqual(c20["vorher"]["exakt"], 1)
        self.assertEqual(c20["nachher"]["exakt"], 1)

        f12 = results["final12"]
        self.assertEqual(f12["neu_richtig"], 0)
        self.assertEqual(f12["neu_falsch"], 0)
        self.assertEqual(len(f12["geändert"]), 0)

    def test_evaluate_cases_id_mismatch(self):
        before = [{"id": "1", "gruppe": "g", "lang": "", "antwort": "", "ziel": "", "exakt": True}]
        after = [{"id": "2", "gruppe": "g", "lang": "", "antwort": "", "ziel": "", "exakt": True}]

        results = Evaluator.evaluate_cases(before, after)
        self.assertIn("error", results)
        self.assertIn("ID-Mismatch", results["error"])

    def test_evaluate_cases_empty(self):
        results = Evaluator.evaluate_cases([], [])
        self.assertIn("error", results)


class TestRateLimitDecorator(unittest.TestCase):
    """Tests für das Abfangen von HTTP 429 / 403 Rate-Limits mit Retries."""

    def _create_http_error(self, status: int, reason: str = ""):
        resp = httplib2.Response({"status": status, "reason": reason})
        return HttpError(resp, b'{"error": "mocked"}')

    @patch("time.sleep", return_value=None)
    def test_retry_on_429_then_success(self, mock_sleep):
        mock_api = MagicMock()
        mock_api.side_effect = [
            self._create_http_error(429, "Too Many Requests"),
            self._create_http_error(429, "Too Many Requests"),
            "SUCCESS"
        ]

        @retry_on_rate_limit(max_retries=3, base_delay=0.1)
        def call_api():
            return mock_api()

        result = call_api()
        self.assertEqual(result, "SUCCESS")
        self.assertEqual(mock_api.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("time.sleep", return_value=None)
    def test_retry_exceeded_raises_error(self, mock_sleep):
        mock_api = MagicMock(side_effect=self._create_http_error(429, "Rate limit"))

        @retry_on_rate_limit(max_retries=2, base_delay=0.1)
        def call_api():
            return mock_api()

        with self.assertRaises(HttpError):
            call_api()
        self.assertEqual(mock_api.call_count, 2)

    def test_other_http_errors_raise_immediately(self):
        mock_api = MagicMock(side_effect=self._create_http_error(404, "Not Found"))

        @retry_on_rate_limit(max_retries=3, base_delay=0.1)
        def call_api():
            return mock_api()

        with self.assertRaises(HttpError):
            call_api()
        self.assertEqual(mock_api.call_count, 1)


class TestDriveSearchAndOutput(unittest.TestCase):
    """Tests für Dateisuche und Report-Erstellung mit gemockter Drive-API."""

    @patch("scripts.training_eval.training_eval.drive_api")
    def test_search_pairs_found(self, mock_drive):
        mock_list = MagicMock()
        mock_list.execute.return_value = {
            "files": [
                {"id": "id_vorher", "name": "vorher.json"},
                {"id": "id_nachher", "name": "nachher.json"},
                {"id": "id_other", "name": "random.txt"}
            ]
        }
        mock_drive.files.return_value.list.return_value = mock_list

        pairs = DriveFileSearcher.search_pairs("dummy_folder", [("vorher.json", "nachher.json")])
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["pre"]["id"], "id_vorher")
        self.assertEqual(pairs[0]["post"]["id"], "id_nachher")

    @patch("scripts.training_eval.training_eval.drive_api")
    def test_write_report_success(self, mock_drive):
        mock_create = MagicMock()
        mock_create.execute.return_value = {"id": "new_report_id", "name": "Report.md"}
        mock_drive.files.return_value.create.return_value = mock_create

        mock_results = {
            "code20": {
                "vorher": {"anzahl": 10, "exakt": 8},
                "nachher": {"anzahl": 10, "exakt": 9},
                "neu_richtig": 1,
                "neu_falsch": 0,
                "geändert": [],
                "programmierfälle": {"py": ["1", "2"]}
            }
        }

        filename = OutputWriter.write_report(mock_results, "dummy_folder")
        self.assertIsNotNone(filename)
        self.assertTrue(filename.endswith(".md"))
        self.assertTrue(mock_create.execute.called)


if __name__ == "__main__":
    unittest.main()
