"""Benchmark runner bookkeeping: picks, report extraction and summaries."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.run import (
    extract_report,
    load_done,
    read_picks,
    resolve_pick,
    results_path,
    summarise,
    summarise_outputs,
)


class BenchmarkRunnerTests(unittest.TestCase):
    def test_read_picks_skips_comments_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "picks.txt"
            path.write_text("# header\n\n68250\n  42291  \n", encoding="utf-8")
            self.assertEqual(read_picks(path), ["68250", "42291"])

    def test_resolve_pick_accepts_a_path_or_an_id_with_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            meshes = Path(directory)
            (meshes / "68250.stl").write_bytes(b"")
            self.assertEqual(resolve_pick("68250", meshes), meshes / "68250.stl")
            self.assertEqual(resolve_pick(str(meshes / "68250.stl"), None), meshes / "68250.stl")
            with self.assertRaises(FileNotFoundError):
                resolve_pick("999", meshes)

    def test_extract_report_reads_json_and_embedded_reports(self):
        self.assertEqual(extract_report('{"run_id": "a", "status": "accepted"}', "")["run_id"], "a")
        self.assertIsNone(extract_report("garbage", ""))
        stderr = 'prefix\n{\n  "run_id": "b",\n  "status": "needs_review"\n}'
        self.assertEqual(extract_report("", stderr)["run_id"], "b")

    def test_summarise_maps_report_fields(self):
        report = {"status": "accepted", "achieved_tier": 2, "tool_calls": 3, "model_calls": 4,
                  "model_usage": {"input_tokens": 100, "output_tokens": 20, "calls": 5},
                  "budget_grants": {"planner": 1, "executor": 0}}
        record = summarise(2, "m.stl", report, 1.234, 0, "", "conf", 24)
        self.assertEqual((record["index"], record["status"], record["tier"]), (2, "accepted", 2))
        self.assertEqual((record["tool_calls"], record["model_calls"], record["calls"]), (3, 4, 5))
        self.assertEqual((record["input_tokens"], record["output_tokens"]), (100, 20))
        self.assertEqual(record["budget_grants"], {"planner": 1, "executor": 0})
        self.assertEqual((record["config"], record["budget"], record["elapsed_s"]), ("conf", 24, 1.2))

    def test_results_path_and_load_done(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            path = results_path(out, 0, "fixed")
            self.assertEqual(path.name, "fixed-results-0.jsonl")
            path.write_text(json.dumps({"index": 1}) + "\nnot json\n", encoding="utf-8")
            self.assertEqual(load_done(path), {1})

    def test_summarise_outputs_aggregates_and_writes_the_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            records = [
                {"index": 0, "source": "a.stl", "status": "accepted", "tier": 2,
                 "input_tokens": 100, "output_tokens": 10, "calls": 2, "elapsed_s": 1.5},
                {"index": 1, "source": "b.stl", "status": "needs_review", "tier": 0,
                 "input_tokens": 50, "output_tokens": 5, "calls": 1, "elapsed_s": 2.0},
            ]
            (out / "fixed-results-0.jsonl").write_text(
                "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
            summary = summarise_outputs(out, "fixed")
            self.assertEqual(summary["run"], 2)
            self.assertEqual(summary["status"], {"accepted": 1, "needs_review": 1})
            self.assertEqual(summary["accepted"], ["a"])
            self.assertEqual(summary["tier_two_or_better"], 1)
            self.assertEqual((summary["input_tokens"], summary["output_tokens"]), (150, 15))
            self.assertEqual(summary["model_requests"], 3)
            self.assertTrue((out / "fixed-summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
