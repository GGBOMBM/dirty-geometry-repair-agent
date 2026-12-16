"""repair_policy.extension_budget controls Planner extension proposals per run."""

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agents.extensions import MAX_PROPOSALS
from agents.planner import PlannerConfig
from agents.workflow import RepairRun
from storage.journal import Journal
from storage.snapshots import Snapshots
from tests.test_budget_extension import crossing_mesh


class StubPlanner:
    def __init__(self):
        self.config = PlannerConfig("http://localhost:1/v1", "m", "k", max_calls=1)
        self.seen = []

    def make_plan(self, candidates, context):
        self.seen.append((context.get("extension_proposals_left"), "extension_operators" in context))
        return ["cleanup"], "cleanup", "plan", None


class StubExecutor:
    def __init__(self):
        self.config = PlannerConfig("http://localhost:1/v1", "m", "k", max_calls=4)

    def dispatch(self, actions, context):
        return actions[0], "ok"

    def assess(self, feedback):
        return ""

    def clean_text(self, text):
        return text


class ExtensionBudgetTests(unittest.TestCase):
    def run_search(self, **kwargs):
        planner = StubPlanner()
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "objects")
            engine = RepairRun(Journal(db), snapshots, 2, 4, 5, "tetgen",
                               native_dir=base / "no-native", model_planner=planner,
                               model_executor=StubExecutor(), **kwargs)

            async def execute(action, artifact):
                return {"artifact": artifact, "version": engine.versions[action]}

            engine.executor.execute = execute
            root = snapshots.save(crossing_mesh(1))
            asyncio.run(engine.search(root, "extension budget"))
            return engine, planner

    def test_budget_is_reported_to_the_planner_and_extension_tools_follow_it(self):
        engine, planner = self.run_search(extension_budget=5)
        self.assertEqual(engine.extension_budget, 5)
        self.assertEqual(planner.seen[0], (5, True))

    def test_zero_budget_removes_extension_tools_and_blocks_proposals(self):
        engine, planner = self.run_search(extension_budget=0)
        self.assertEqual(engine.extension_budget, 0)
        self.assertEqual(planner.seen[0], (0, False))

    def test_default_budget_matches_the_static_limit(self):
        engine, _ = self.run_search()
        self.assertEqual(engine.extension_budget, MAX_PROPOSALS)


if __name__ == "__main__":
    unittest.main()
