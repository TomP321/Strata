"""Check the benchmark inputs, counters and published scores without calling either model."""
import csv
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import check
import run


def request(date):
    return {
        "model": "strata", "reasoning_effort": "max", "stream": True,
        "max_completion_tokens": 256000, "tools": [], "tool_choice": "auto",
        "messages": [
            {"role": "system", "content": "Python\nToday's date: " + date + "\n"},
            {"role": "user", "content": "hello"},
        ],
    }


class Harness(unittest.TestCase):
    def test_change_of_day(self):
        before, after = request("Sun Dec 27 2026"), request("Mon Dec 28 2026")
        self.assertEqual(run.normalize(before, "hello", True), run.normalize(after, "hello", True))
        self.assertEqual(after, before)
        self.assertEqual(after["max_completion_tokens"], 256000)
        self.assertEqual(after["max_tokens"], 393216)
        self.assertNotIn("tools", after)
        self.assertNotIn("tool_choice", after)

    def test_new_request(self):
        body = request("Mon Dec 28 2026")
        run.normalize(body, "hello")
        self.assertIn("Mon Dec 28 2026", body["messages"][0]["content"])
        self.assertNotIn("max_completion_tokens", body)
        self.assertEqual(body["max_tokens"], 393216)

    def test_different_input(self):
        body = request("Mon Dec 28 2026")
        with self.assertRaises(ValueError):
            run.normalize(body, "different")
        body["messages"][0]["content"] = "No system date"
        with self.assertRaises(ValueError):
            run.normalize(body, "hello", True)

    def test_incomplete_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            answer = Path(tmp) / "soluzione.py"
            answer.write_text("pass\n")
            row = {"case": "01", "finish": "length",
                   "answer_sha256": hashlib.sha256(answer.read_bytes()).hexdigest()}
            (answer.parent / "metrics.json").write_text(json.dumps(row))
            with redirect_stdout(io.StringIO()):
                self.assertEqual(len(check.check("01", answer, Path(tmp))), 10)
            with self.assertRaises(ValueError):
                check.check("02", answer, Path(tmp))
            answer.write_text("pass\npass\n")
            with self.assertRaises(ValueError):
                check.check("01", answer, Path(tmp))

    def test_published_results(self):
        with (check.ROOT / "results.csv").open(newline="", encoding="utf-8") as file:
            runs = list(csv.DictReader(file))
        with (check.ROOT / "checks.csv").open(newline="", encoding="utf-8") as file:
            checks = list(csv.DictReader(file))
        self.assertEqual(len(runs), 20)
        self.assertEqual(len(checks), 100)
        for case in check.CASES:
            prompt, tests = check.case_files(case)
            pair = [r for r in runs if r["case"] == case]
            outcomes = [r for r in checks if r["case"] == case]
            self.assertCountEqual([row["service"] for row in pair], ["strata", "deepseek-flash"])
            self.assertEqual(pair[0]["request_sha256"], pair[1]["request_sha256"])
            self.assertCountEqual([r["group"] for r in outcomes], check.groups(tests))
            for row in pair:
                self.assertEqual(row["prompt_sha256"], hashlib.sha256(prompt.read_bytes()).hexdigest())
                self.assertEqual(row["test_sha256"], hashlib.sha256(tests.read_bytes()).hexdigest())
                self.assertRegex(row["request_sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(row["answer_sha256"], r"^[0-9a-f]{64}$")
                field = row["service"].replace("-", "_")
                self.assertTrue(all(r[field] in ("0", "1") for r in outcomes))
                self.assertEqual(sum(int(r[field]) for r in outcomes), int(row["passed"]))
                if row["finish"] != "stop":
                    self.assertEqual(int(row["passed"]), 0)


if __name__ == "__main__":
    unittest.main()
