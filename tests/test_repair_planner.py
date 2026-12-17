import asyncio
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import meshio
from test_mesh_repair import FACES, POINTS

from agents.executor import ChatExecutor
from agents.planner import ChatPlanner, PlannerConfig, PlannerError
from agents.workflow import RepairRun
from geometry.mesh import Mesh
from storage.cost_report import summarize_cost
from storage.journal import Journal
from storage.snapshots import Snapshots


class PlannerTests(unittest.TestCase):
    def test_invalid_planner_output_falls_back_and_executor_retries(self):
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            journal, snapshots = Journal(db), Snapshots(base / "snapshots")
            run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                            model_planner=planner, model_executor=executor)
            artifact = snapshots.save(Mesh(POINTS, FACES[:-1]))
            with patch.object(planner, "make_plan", side_effect=PlannerError("model returned an invalid plan")), patch.object(
                executor, "dispatch", side_effect=[PlannerError("model connection failed"), ("fill_small_holes", "Close loop")]
            ) as dispatch:
                winner, _ = asyncio.run(run.search(artifact, "open tetrahedron"))
            self.assertEqual(winner.tier, 2)
            self.assertEqual((run.model_calls, run.executor_model_calls), (2, 2))
            self.assertIn("fill_small_holes", dispatch.call_args.args[0])
            audited = [(stage, json.loads(report)) for stage, report in db.execute(
                "SELECT stage, report FROM agent_events WHERE stage IN ('planner', 'executor_dispatch') ORDER BY id"
            )]
            self.assertTrue(audited[0][1]["retrying"])
            self.assertEqual(audited[2][1]["source"], "rules_fallback")
            self.assertTrue(audited[3][1]["retrying"])

    def test_model_outage_preserves_best_repair_snapshot(self):
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        for failing_role in ("planner", "executor"):
            with self.subTest(failing_role=failing_role), tempfile.TemporaryDirectory() as directory, closing(
                sqlite3.connect(":memory:")
            ) as db:
                base = Path(directory)
                journal, snapshots = Journal(db), Snapshots(base / "snapshots")
                planner, executor = ChatPlanner(config), ChatExecutor(config)
                run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                                model_planner=planner, model_executor=executor)
                artifact = snapshots.save(Mesh(POINTS, FACES[:-1]))
                failing_model, method = (planner, "make_plan") if failing_role == "planner" else (executor, "dispatch")
                with patch.object(planner, "complete", return_value={
                    "actions": ["fill_small_holes"], "root_cause": "Test scenario root cause", "diagnosis": "Open loop", "reason": "Patch the missing face",
                }), patch.object(failing_model, method, side_effect=PlannerError("model connection failed")) as failure:
                    winner, best = asyncio.run(run.search(artifact, "open tetrahedron"))
                self.assertIsNone(winner)
                self.assertEqual(best.artifact, artifact)
                self.assertEqual(failure.call_count, 2)
                errors = [json.loads(report) for report, in db.execute(
                    "SELECT report FROM agent_events WHERE json_extract(report, '$.source') = 'model_error' ORDER BY id"
                )]
                self.assertEqual([e["retrying"] for e in errors], [True, False])
                self.assertTrue(errors[-1]["halted"])

    def test_dual_models_feedback_replans_after_unchanged_mcp_result(self):
        requests = []
        responses = [
            {"root_cause": "Test scenario root cause", "diagnosis": "R1 is a small open boundary", "actions": ["cleanup"],
             "reason": "Check whether cleanup removes the boundary defect."},
            {"action": "cleanup", "reason": "Try the authorized cleanup operation."},
            {"feedback": "Cleanup made no change; the closed triangular boundary still needs a patch."},
            {"root_cause": "Test scenario root cause", "diagnosis": "R1 remains an open triangular loop", "actions": ["fill_small_holes"],
             "reason": "Use a local patch since cleanup did not weld the boundary."},
            {"action": "fill_small_holes", "reason": "The localized loop matches this tool."},
        ]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                index = len(requests)
                requests.append(payload)
                if index >= len(responses):
                    self.send_error(400)
                    return
                body = json.dumps({"choices": [{"message": {"role": "assistant",
                                                           "content": json.dumps(responses[index])}}],
                                   "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                                             "prompt_tokens_details": {"cached_tokens": 40}}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with tempfile.TemporaryDirectory() as directory:
                    base = Path(directory)
                    config = base / "config.toml"
                    config.write_text(
                        f'[deepseek]\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
                        'model="planner-model"\napi_key="test-token"\n'
                        '[repair_agent]\nprovider="deepseek"\nmax_calls=2\n'
                        '[execution_agent]\nprovider="repair_agent"\nmodel="executor-model"\nmax_calls=3\n'
                        '[execution_agent.pricing]\ninput_usd_per_million=2\noutput_usd_per_million=4\n'
                        'cached_input_usd_per_million=1\n',
                        encoding="utf-8",
                    )
                    source = base / "input.ply"
                    meshio.write(source, meshio.Mesh(POINTS, [("triangle", FACES[:-1])]))
                    run = subprocess.run(
                        [sys.executable, "-m", "mesh_repair", str(source), "--config", str(config),
                         "--out", str(base / "output.ply"), "--store", str(base / "audit"),
                         "--log-dir", str(base / "logs"),
                         "--native-dir", str(base / "no-native")],
                        capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                    summary = json.loads(run.stdout)
                    self.assertEqual((summary["agent_mode"], summary["model_calls"],
                                      summary["executor_model_calls"], summary["tool_calls"]),
                                     ("dual_llm", 2, 3, 2))
                    self.assertEqual(summary["achieved_tier"], 2)
                    usage = summary['model_usage']
                    self.assertEqual((usage['input_tokens'], usage['output_tokens'], usage['cached_input_tokens']),
                                     (500, 100, 200))
                    self.assertEqual((usage['by_role']['planner']['calls'], usage['by_role']['executor']['calls']), (2, 3))
                    self.assertIsNone(usage['cost_usd'])
                    self.assertAlmostEqual(usage['known_cost_usd'], .00072)
                    with closing(sqlite3.connect(summary['journal'])) as db:
                        costs = summarize_cost(db)
                    self.assertEqual((costs['runs_with_accounting'], costs['total_tokens']), (1, 600))
                    self.assertIsNone(costs['cost_usd'])
                    self.assertAlmostEqual(float(costs['known_cost_usd']), .00072)
                    self.assertEqual([call["model"] for call in requests],
                                     ["planner-model", "executor-model", "executor-model",
                                      "planner-model", "executor-model"])
                    replan = json.loads(requests[3]["messages"][1]["content"])
                    self.assertEqual(replan["feedback"][-1]["status"], "no_change")
                    self.assertIn("still needs a patch", replan["feedback"][-1]["executor_feedback"])
                    self.assertNotIn("cleanup", replan["candidate_tools"])
                    log = json.loads(Path(summary["run_log"]).read_text(encoding="utf-8"))
                    self.assertEqual([event["stage"] for event in log["agent_events"]],
                                     ["case_hints", "context_size", "planner", "context_size",
                                      "executor_dispatch", "executor_feedback", "context_size", "planner",
                                      "context_size", "executor_dispatch", "executor_feedback", "case_admission"])
            finally:
                server.shutdown()
                thread.join()

    def test_model_orders_mcp_actions_and_invalid_plan_falls_back(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Authorization"], payload))
                action = "fill_small_holes" if len(requests) == 1 else "unknown_tool"
                message = {"actions": [action], "reason": "Close the triangular boundary"}
                raw = json.dumps({"choices": [{"message": {"role": "assistant",
                                                          "content": json.dumps(message)}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with tempfile.TemporaryDirectory() as directory:
                    base = Path(directory)
                    config = base / "config.toml"
                    config.write_text(
                        f'[repair_agent]\nbase_url="http://127.0.0.1:{server.server_port}/v1"\n'
                        'model="test-model"\napi_key="test-token"\nmax_calls=1\n',
                        encoding="utf-8",
                    )
                    input_mesh = base / "input.ply"
                    meshio.write(input_mesh, meshio.Mesh(POINTS, [("triangle", FACES[:-1])]))
                    for mode, count in (("model", 1), ("rules_fallback", 2)):
                        store = base / mode
                        run = subprocess.run(
                            [sys.executable, "-m", "mesh_repair", str(input_mesh),
                             "--out", str(base / f"{mode}.ply"), "--config", str(config),
                             "--store", str(store), "--log-dir", str(base / "logs")],
                            capture_output=True, text=True, timeout=60,
                        )
                        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                        result = json.loads(run.stdout)
                        self.assertEqual(result["achieved_tier"], 2)
                        self.assertEqual(result["tool_calls"], count)
                        with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                            source, actions = db.execute("SELECT planner, actions FROM plans").fetchone()
                            self.assertEqual(source, mode)
                            self.assertEqual(json.loads(actions)[0],
                                             "fill_small_holes" if mode == "model" else "cleanup")
                    path, authorization, payload = requests[0]
                    self.assertEqual((path, authorization), ("/v1/chat/completions", "Bearer test-token"))
                    self.assertEqual(payload["model"], "test-model")
                    context = json.loads(payload["messages"][1]["content"])
                    self.assertNotIn(str(input_mesh), payload["messages"][1]["content"])
                    analysis = context["local_analysis"]
                    self.assertEqual(analysis["fillable_boundary_count"], 1)
                    self.assertEqual(analysis["findings"][0]["confidence"], "hypothesis")
                    self.assertTrue(analysis["regions"][0]["face_ids"])
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
