"""Stall detection and per-request context size statistics."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agents.planner import PlannerConfig
from agents.workflow import RepairRun
from storage.journal import Journal
from storage.snapshots import Snapshots
from tests.test_budget_extension import crossing_mesh


class StallConfigTests(unittest.TestCase):
    def load(self, **extra):
        section = {"base_url": "http://localhost:1/v1", "model": "m", "api_key": "k", **extra}
        return PlannerConfig.from_config({"repair_agent": section}, "repair_agent")

    def test_stall_check_defaults_to_off_and_is_read(self):
        self.assertEqual(self.load().stall_calls, 0)
        self.assertEqual(self.load(stall_calls=3).stall_calls, 3)

    def test_invalid_stall_calls_is_rejected(self):
        for bad in (-1, 1.5, "2"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(stall_calls=bad)


class StubPlanner:
    def __init__(self, max_calls=3, stall_calls=0):
        self.config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key",
                                    max_calls=max_calls, stall_calls=stall_calls)
        self.calls = 0

    def make_plan(self, candidates, context):
        self.calls += 1
        return ["cleanup"], "Try cleanup", "Initial plan", None

    def rank(self, actions, context):
        return actions, "ranked"

    def priority(self, node):
        d = node.diagnostics
        return (-node.tier, d.self_intersections, d.nonmanifold_edges, d.nonmanifold_vertices,
                d.open_edges, d.reversed_edges, d.degenerate_faces + d.duplicate_faces, len(node.trace))


class StubExecutor:
    def __init__(self):
        self.config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=8)
        self.calls = 0

    def dispatch(self, actions, context):
        self.calls += 1
        return actions[0], "authorised"

    def assess(self, feedback):
        return ""

    def clean_text(self, text):
        return text


class SearchStallTests(unittest.TestCase):
    def search(self, stall_calls, max_calls=3):
        planner = StubPlanner(max_calls=max_calls, stall_calls=stall_calls)
        executor = StubExecutor()
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "objects")
            engine = RepairRun(Journal(db), snapshots, 2, 4, 5, "tetgen",
                               native_dir=base / "no-native",
                               model_planner=planner, model_executor=executor)
            root = snapshots.save(crossing_mesh(1))

            async def execute(action, artifact):
                # A successful tool call that leaves the mesh unchanged.
                return {"artifact": artifact, "version": engine.versions[action]}

            engine.executor.execute = execute
            winner, best = asyncio.run(engine.search(root, "stall test"))
            rows = [json.loads(report) for (report,) in db.execute(
                "SELECT report FROM agent_events WHERE stage IN ('stall', 'context_size')")]
            stages = [(stage,) for (stage,) in db.execute(
                "SELECT stage FROM agent_events")]
            return engine, winner, best, rows, stages

    def test_stall_stops_before_the_next_call(self):
        engine, winner, _, rows, stages = self.search(stall_calls=1)
        self.assertIsNone(winner)
        self.assertEqual(engine.model_calls, 1)
        self.assertTrue(any(stage == ("stall",) for stage in stages))
        stall = next(row for row in rows if row.get("role") == "planner" and "stall_calls" in row)
        self.assertEqual(stall["stall_calls"], 1)

    def test_disabled_stall_keeps_calling_until_the_budget_is_used(self):
        engine, _, _, _, _ = self.search(stall_calls=0)
        self.assertEqual(engine.model_calls, 3)

    def test_context_sizes_are_recorded_for_each_role(self):
        _, _, _, rows, _ = self.search(stall_calls=1)
        planner = [row for row in rows if row["role"] == "planner" and "fields" in row]
        executor = [row for row in rows if row["role"] == "executor" and "fields" in row]
        self.assertTrue(planner and executor)
        self.assertIn("geometry", planner[0]["fields"])
        self.assertIn("local_analysis", planner[0]["fields"])
        self.assertIn("plan", executor[0]["fields"])
        self.assertGreater(planner[0]["total"], 0)
        self.assertEqual(planner[0]["total"], sum(planner[0]["fields"].values()))


if __name__ == "__main__":
    unittest.main()
