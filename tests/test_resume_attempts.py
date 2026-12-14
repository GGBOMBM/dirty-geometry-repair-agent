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
            self.assertEqual(engine.seen, {(artifact, "cleanup")})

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
            self.assertEqual(engine.seen, set())


if __name__ == "__main__":
    unittest.main()
