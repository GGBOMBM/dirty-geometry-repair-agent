"""Continuing a run from a saved node skips attempted (snapshot, action) pairs."""

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agents.workflow import Node, RepairRun
from storage.journal import Journal
from storage.snapshots import Snapshots
from tests.test_budget_extension import crossing_mesh


class ResumeAttemptTests(unittest.TestCase):
    def test_stagnant_snapshot_yields_to_another_saved_branch(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            engine = RepairRun(Journal(db), Snapshots(base / "objects"), 2, 4, 5, "tetgen",
                               native_dir=base / "no-native")
            engine.dual_agents = True
            artifact = engine.snapshots.save(crossing_mesh(1))
            diagnostics = engine.validate(artifact)[0]
            first = Node(1, artifact, diagnostics, [], 0)
            sibling = Node(2, "sibling", diagnostics, [], 0)
            engine.region_attempts[first.artifact] = 2
            state = {"frontier": [(engine.planner.priority(node), node.id, node) for node in (first, sibling)],
                     "explored": {}}
            next_state = asyncio.run(engine.select_snapshot(state))
            self.assertEqual(next_state["parent"], sibling)
            self.assertEqual(asyncio.run(engine.select_snapshot(next_state))["parent"], first)

    def test_lineage_retries_failures_and_new_versions(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            journal = Journal(db)
            root = journal.node("first", None, "mesh", None, "input", {})
            cleaned = journal.node("first", root, "clean", "cleanup", "candidate", {"tool_version": "v1"})
            journal.node("first", root, None, "orient", "failed", {"tool_version": "v1"})
            db.execute("INSERT INTO runs (id,source_run,source_node) VALUES (?,?,?)", ("second", "first", cleaned))
            restored = journal.node("second", None, "clean", None, "input", {})
            welded = journal.node("second", restored, "welded", "weld", "candidate", {"tool_version": "v2"})
            engine = RepairRun(journal, Snapshots(Path(directory) / "objects"), 2, 4, 5, "tetgen",
                               native_dir=Path(directory) / "no-native")
            engine.seed_attempts(("second", welded))
            self.assertTrue(engine.seen_tool("mesh", "cleanup", "v1"))
            self.assertFalse(engine.seen_tool("mesh", "cleanup", "v2"))
            self.assertFalse(engine.seen_tool("mesh", "orient", "v1"))
            self.assertEqual(journal.trace_for("second", welded),
                             [{"name": "cleanup", "version": "v1"}, {"name": "weld", "version": "v2"}])

    def test_seed_attempts_skips_prior_pairs_without_spending_the_new_budget(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "objects")
            journal = Journal(db)
            artifact = snapshots.save(crossing_mesh(1))
            run_id = "prior-run"
            root_id = journal.node(run_id, None, artifact, None, "input", {"geometry": {}})
            journal.node(run_id, root_id, artifact, "cleanup", "no_change", {"geometry": {}})
            engine = RepairRun(journal, snapshots, 2, 4, 5, "tetgen", native_dir=base / "no-native")
            engine.seed_attempts((run_id, root_id))
            self.assertEqual(engine.seen_versions, {(artifact, "cleanup"): {None}})

            diagnostics = engine.validate(artifact)[0]
            parent = Node(root_id, artifact, diagnostics, [], 0)
            analysis = engine.localize_node(parent)
            self.assertNotIn("cleanup", engine.remaining_actions(parent, analysis))

            calls = []

            async def execute(action, target):
                calls.append(action)
                return {"artifact": target, "version": engine.versions[action]}

            engine.executor.execute = execute
            self.assertIsNone(asyncio.run(engine.step(parent, "cleanup", "test")))
            self.assertEqual(calls, [])
            self.assertEqual(len(engine.attempts), 0)

    def test_without_an_origin_nothing_is_seeded(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            engine = RepairRun(Journal(db), Snapshots(Path(directory) / "objects"), 2, 4, 5, "tetgen",
                               native_dir=Path(directory) / "no-native")
            engine.seed_attempts(None)
            self.assertEqual(engine.seen_versions, {})

    def test_resuming_clears_the_old_region_attempts_for_the_start_snapshot(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "objects")
            journal = Journal(db)
            artifact = snapshots.save(crossing_mesh(1))
            run_id = "prior-run"
            root_id = journal.node(run_id, None, artifact, None, "input", {"geometry": {}})
            journal.agent_event(run_id, root_id, "executor_feedback",
                                {"status": "candidate", "region_attempts": 2})
            engine = RepairRun(journal, snapshots, 2, 4, 5, "tetgen", native_dir=base / "no-native")
            engine.seed_attempts((run_id, root_id))
            self.assertEqual(engine.region_attempts[artifact], 2)
            engine.seed_attempts((run_id, root_id), artifact)
            self.assertNotIn(artifact, engine.region_attempts)


if __name__ == "__main__":
    unittest.main()
