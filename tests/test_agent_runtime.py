"""Runtime guards for the agent layer: worker reuse, prompt budgets, tool budgets."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from agents.executor import ExecutionAgent
from agents.extensions import MAX_PROPOSALS
from agents.workflow import PlanningAgent, bounded_entries
from geometry.mesh import Diagnostics, Mesh
from storage.journal import Journal
from storage.snapshots import Snapshots

TETRAHEDRON = Mesh(
    np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]]),
    np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
)


class BoundedEntriesTests(unittest.TestCase):
    def test_keeps_the_newest_entries_that_fit(self):
        entries = [{"index": index, "pad": "x" * 200} for index in range(20)]
        kept = bounded_entries(entries, 1000)
        self.assertLess(len(kept), len(entries))
        self.assertEqual(kept, entries[-len(kept):])
        self.assertEqual(kept[-1], entries[-1])
        self.assertLessEqual(sum(len(json.dumps(entry)) for entry in kept), 1000 + 250)

    def test_respects_the_item_limit(self):
        entries = [{"index": index} for index in range(20)]
        self.assertEqual(bounded_entries(entries, 1_000_000, 8), entries[-8:])

    def test_a_single_oversized_entry_is_still_offered(self):
        entries = [{"pad": "x" * 5000}]
        self.assertEqual(bounded_entries(entries, 10), entries)

    def test_empty_input(self):
        self.assertEqual(bounded_entries([], 1000), [])


class ActionPlanningTests(unittest.TestCase):
    def test_manifold_merge_is_offered_only_when_it_can_apply(self):
        planner = PlanningAgent()
        closed_self_intersecting = Diagnostics(4, 2, 0, 0, 0, 0, 0, 1)
        self.assertNotIn("manifold_merge", planner.actions(closed_self_intersecting))
        nonmanifold_only = Diagnostics(6, 4, 0, 0, 0, 0, 1, 0)
        self.assertIn("manifold_merge", planner.actions(nonmanifold_only))
        open_surface = Diagnostics(4, 3, 0, 0, 3, 0, 0, 0)
        self.assertIn("manifold_merge", planner.actions(open_surface))


class WorkerSessionTests(unittest.TestCase):
    def _agent(self, directory, timeout=120):
        snapshots = Snapshots(Path(directory) / "objects")
        return ExecutionAgent(snapshots, timeout), snapshots.save(TETRAHEDRON)

    def test_one_worker_serves_the_whole_run(self):
        with tempfile.TemporaryDirectory() as directory:
            agent, artifact = self._agent(directory)

            async def scenario():
                try:
                    first = await agent.execute("cleanup", artifact)
                    task = agent._task
                    second = await agent.execute("orient", artifact)
                    self.assertIs(agent._task, task)
                    self.assertIsNotNone(first["artifact"])
                    self.assertIsNotNone(second["artifact"])
                finally:
                    await agent.aclose()
                self.assertIsNone(agent._task)
                self.assertIsNone(agent._requests)

            asyncio.run(scenario())

    def test_a_tool_error_keeps_the_worker_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            agent, artifact = self._agent(directory)

            async def scenario():
                try:
                    # Rejected by the tool itself, not by the transport.
                    with self.assertRaises(RuntimeError):
                        await agent.execute("manifold_union_components", artifact)
                    task = agent._task
                    await agent.execute("cleanup", artifact)
                    self.assertIs(agent._task, task)
                finally:
                    await agent.aclose()

            asyncio.run(scenario())

    def test_closing_without_a_session_is_harmless(self):
        with tempfile.TemporaryDirectory() as directory:
            agent, _ = self._agent(directory)
            asyncio.run(agent.aclose())

    def test_the_agent_moves_to_a_new_event_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            agent, artifact = self._agent(directory)
            # Leave the session open: the loop cancels its task at shutdown, and the
            # cancelled task is what makes reuse from a second loop safe.
            asyncio.run(agent.execute("cleanup", artifact))
            self.assertTrue(agent._task.done())
            result = asyncio.run(agent.execute("orient", artifact))
            self.assertIsNotNone(result["artifact"])
            self.assertIsNotNone(agent._task)
            asyncio.run(agent.aclose())
            self.assertIsNone(agent._task)


class RunsTimestampTests(unittest.TestCase):
    def test_an_older_database_gains_the_started_at_column(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE runs (id TEXT PRIMARY KEY, source TEXT, target INTEGER, "
                       "status TEXT, winner INTEGER, source_run TEXT, source_node INTEGER)")
            db.execute("INSERT INTO runs VALUES ('legacy','src',2,'accepted',NULL,NULL,NULL)")
            Journal(db)
            self.assertIn("started_at", {row[1] for row in db.execute("PRAGMA table_info(runs)")})
            self.assertEqual(db.execute("SELECT count(*) FROM runs").fetchone()[0], 1)
            self.assertIsNone(db.execute("SELECT started_at FROM runs").fetchone()[0])


class ExecutorBudgetTests(unittest.TestCase):
    """Running out of authorisation budget ends the search; it must not fail the run."""

    def test_an_exhausted_executor_budget_halts_instead_of_raising(self):
        from types import SimpleNamespace

        from agents.workflow import RepairRun

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            snapshots = Snapshots(Path(directory) / "objects")
            engine = RepairRun(Journal(db), snapshots, 2, 4, 5, "tetgen",
                               native_dir=Path(directory) / "no-native")
            engine.model_executor = SimpleNamespace(config=SimpleNamespace(max_calls=0))
            node = engine.record(None, snapshots.save(TETRAHEDRON), None, "input", [])
            state = {"parent": node, "pending_actions": ["cleanup"], "analysis": {}}
            result = asyncio.run(engine.dispatch_plan(state))
        self.assertTrue(result["halt"])
        self.assertIsNone(result["dispatched_action"])

    def test_search_ends_with_the_best_snapshot_when_the_executor_budget_runs_out(self):
        from types import SimpleNamespace

        from agents.workflow import RepairRun

        class StubPlanner:
            config = SimpleNamespace(max_calls=10)

            def make_plan(self, candidates, context):
                return ["cleanup"], "reason", "diagnosis", None

        class StubExecutor:
            # One authorisation is enough for the first action, then the budget is gone.
            config = SimpleNamespace(max_calls=1)

            def dispatch(self, actions, context):
                return "cleanup", "reason"

            def assess(self, outcome):
                return "feedback"

            def clean_text(self, text):
                return text

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            snapshots = Snapshots(Path(directory) / "objects")
            engine = RepairRun(Journal(db), snapshots, 2, 8, 5, "tetgen",
                               native_dir=Path(directory) / "no-native",
                               model_planner=StubPlanner(), model_executor=StubExecutor())
            root = snapshots.save(Mesh(TETRAHEDRON.points, TETRAHEDRON.faces[:3]))
            winner, best = asyncio.run(engine.search(root, "budget"))
            self.assertIsNone(winner)
            self.assertIsNotNone(best)
            self.assertEqual(engine.executor_model_calls, 1)


class ExtensionBudgetTests(unittest.TestCase):
    def test_exhausted_budget_is_not_reported_as_a_rejection(self):
        from agents.workflow import RepairRun

        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory) / "objects")
            artifact = snapshots.save(TETRAHEDRON)
            with closing(sqlite3.connect(":memory:")) as db:
                engine = RepairRun(Journal(db), snapshots, 2, 8, 2, "tetgen",
                                   native_dir=Path(directory) / "no-native")
                node = engine.record(None, artifact, None, "input", [])
                engine.extension_proposals = MAX_PROPOSALS
                result = asyncio.run(engine.stage_extension(node, {"steps": [{"op": "retriangulate_planar_base"}]}))
                self.assertIsNone(result)
                self.assertEqual(engine.feedback, [])
                stages = [stage for (stage,) in db.execute("SELECT stage FROM agent_events")]
                self.assertIn("extension_skipped", stages)
                self.assertNotIn("extension_rejected", stages)


if __name__ == "__main__":
    unittest.main()
