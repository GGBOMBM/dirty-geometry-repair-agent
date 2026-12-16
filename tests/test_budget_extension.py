"""Budget extensions: extra model calls are earned by a better result, and capped."""

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from agents.planner import PlannerConfig
from agents.workflow import Node, RepairRun
from geometry.mesh import Diagnostics, Mesh
from storage.journal import Journal
from storage.snapshots import Snapshots

PLANS = []


def crossing_mesh(count):
    points, faces = [], []
    for index in range(count):
        base = 4.0 * index
        points += [[base, 0, .5], [base + 1, 0, .5], [base, 1, .5],
                   [base + .2, .2, 0], [base + .2, .2, 1], [base + .7, .1, .5]]
        faces += [[6 * index, 6 * index + 1, 6 * index + 2],
                  [6 * index + 3, 6 * index + 4, 6 * index + 5]]
    return Mesh(np.array(points), np.array(faces))


def make_node(node_id, self_intersections, tier=0):
    diagnostics = Diagnostics(vertices=4, faces=4, degenerate_faces=0, duplicate_faces=0,
                              open_edges=0, reversed_edges=0, nonmanifold_edges=0,
                              self_intersections=self_intersections)
    return Node(node_id, f"artifact-{node_id}", diagnostics, [], tier)


class BudgetConfigTests(unittest.TestCase):
    def load(self, **extra):
        section = {"base_url": "http://localhost:1/v1", "model": "m", "api_key": "k", **extra}
        return PlannerConfig.from_config({"repair_agent": section}, "repair_agent")

    def test_the_extension_defaults_to_off(self):
        config = self.load()
        self.assertEqual((config.extra_calls, config.extra_grants), (0, 0))

    def test_the_extension_parameters_are_read(self):
        config = self.load(extra_calls=4, extra_grants=2)
        self.assertEqual((config.extra_calls, config.extra_grants), (4, 2))

    def test_invalid_extension_parameters_are_rejected(self):
        for bad in ({"extra_calls": -1}, {"extra_calls": 1.5}, {"extra_grants": -2},
                    {"extra_grants": "2"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(**bad)


class BudgetGrantTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def engine(self, max_calls=2, extra_calls=1, extra_grants=2):
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=max_calls,
                               extra_calls=extra_calls, extra_grants=extra_grants)
        engine = RepairRun(Journal(self.db), Snapshots(Path(self.directory.name) / "objects"),
                           2, 4, 5, "tetgen", native_dir=Path(self.directory.name) / "no-native")
        engine.model_planner = type("P", (), {"config": config})
        engine.model_executor = type("E", (), {"config": config})
        engine.budget_markers = {"planner": engine.planner.priority(make_node(1, 12)),
                                 "executor": engine.planner.priority(make_node(1, 12))}
        return engine

    def test_a_better_best_result_earns_extra_calls(self):
        engine = self.engine(max_calls=2, extra_calls=3, extra_grants=2)
        self.assertTrue(engine.grant_budget("planner", {"best": make_node(2, 6)}))
        self.assertEqual(engine.planner_grants, 1)
        self.assertEqual(engine.call_limit("planner"), 5)
        self.assertEqual(engine.executor_model_calls, 0)
        self.assertEqual(engine.call_limit("executor"), 2)

    def test_an_unchanged_or_worse_result_earns_nothing(self):
        engine = self.engine()
        self.assertFalse(engine.grant_budget("planner", {"best": make_node(2, 12)}))
        self.assertFalse(engine.grant_budget("planner", {"best": make_node(2, 20)}))
        self.assertEqual(engine.planner_grants, 0)

    def test_the_extension_is_disabled_when_unconfigured(self):
        engine = self.engine(extra_calls=0, extra_grants=0)
        self.assertFalse(engine.grant_budget("planner", {"best": make_node(2, 6)}))

    def test_grants_are_capped_and_each_needs_new_progress(self):
        engine = self.engine(max_calls=1, extra_calls=2, extra_grants=2)
        self.assertTrue(engine.grant_budget("planner", {"best": make_node(2, 10)}))
        # Same best as the granted checkpoint: no further progress, no grant.
        self.assertFalse(engine.grant_budget("planner", {"best": make_node(2, 10)}))
        self.assertTrue(engine.grant_budget("planner", {"best": make_node(3, 5)}))
        self.assertFalse(engine.grant_budget("planner", {"best": make_node(4, 1)}))
        self.assertEqual(engine.planner_grants, 2)
        self.assertEqual(engine.call_limit("planner"), 1 + 2 * 2)
        stages = [stage for (stage,) in self.db.execute("SELECT stage FROM agent_events")]
        self.assertEqual(stages.count("budget_grant"), 2)

    def test_an_accepted_intermediate_snapshot_also_earns_a_grant(self):
        engine = self.engine(max_calls=1, extra_calls=2, extra_grants=1)
        state = {"best": make_node(2, 12)}
        engine.intermediate_progress = 1
        self.assertTrue(engine.grant_budget("planner", state))
        self.assertEqual(engine.planner_grants, 1)
        self.assertFalse(engine.grant_budget("planner", state))

    def test_clean_selfintersection_only_snapshot_ranks_before_messier_one(self):
        engine = self.engine()
        clean = Node(1, "clean", Diagnostics(vertices=4, faces=4, degenerate_faces=0, duplicate_faces=0,
                                             open_edges=0, reversed_edges=0, nonmanifold_edges=0,
                                             self_intersections=77, nonmanifold_vertices=0), [], 0)
        messy = Node(2, "messy", Diagnostics(vertices=4, faces=4, degenerate_faces=0, duplicate_faces=0,
                                             open_edges=4, reversed_edges=0, nonmanifold_edges=4,
                                             self_intersections=5, nonmanifold_vertices=6), [], 0)
        self.assertLess(engine.planner.priority(clean), engine.planner.priority(messy))

    def test_the_executor_has_its_own_grant_counter(self):
        engine = self.engine(max_calls=1, extra_calls=1, extra_grants=1)
        self.assertTrue(engine.grant_budget("executor", {"best": make_node(2, 6)}))
        self.assertEqual((engine.executor_grants, engine.planner_grants), (1, 0))
        self.assertEqual(engine.call_limit("executor"), 2)


class SearchBudgetExtensionTests(unittest.TestCase):
    def search(self, extra_calls, extra_grants):
        global PLANS
        PLANS = []

        class StubPlanner:
            config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=1,
                                   extra_calls=extra_calls, extra_grants=extra_grants)

            def make_plan(self, candidates, context):
                PLANS.append(context.get("remaining_model_calls"))
                if len(PLANS) == 1:
                    return ["cleanup"], "Try cleanup", "Initial plan", None
                return [], "Nothing else to try", "Stop", None

        class StubExecutor:
            config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=8)

            def dispatch(self, actions, context):
                return actions[0], "authorised"

            def assess(self, feedback):
                return ""

            def clean_text(self, text):
                return text

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "objects")
            engine = RepairRun(Journal(db), snapshots, 2, 4, 5, "tetgen",
                               native_dir=base / "no-native",
                               model_planner=StubPlanner(), model_executor=StubExecutor())
            improved = snapshots.save(crossing_mesh(1))
            root = snapshots.save(crossing_mesh(3))

            async def execute(action, artifact):
                return {"artifact": improved, "version": engine.versions[action]}

            engine.executor.execute = execute
            winner, best = asyncio.run(engine.search(root, "extend budget"))
            return engine, winner, best

    def test_an_improving_budget_earns_extra_calls(self):
        engine, winner, best = self.search(extra_calls=1, extra_grants=1)
        self.assertIsNone(winner)
        self.assertEqual(engine.model_calls, 2)
        self.assertEqual(engine.planner_grants, 1)
        self.assertGreater(best.diagnostics.self_intersections, 0)
        self.assertLess(best.diagnostics.self_intersections, 3)

    def test_without_the_option_the_budget_stops_at_the_limit(self):
        engine, _, _ = self.search(extra_calls=0, extra_grants=0)
        self.assertEqual(engine.model_calls, 1)
        self.assertEqual(engine.planner_grants, 0)

    def test_an_exhausted_executor_budget_with_progress_is_extended(self):
        class StubExecutor:
            config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=1,
                                   extra_calls=1, extra_grants=1)

            def dispatch(self, actions, context):
                return "cleanup", "authorised"

            def clean_text(self, text):
                return text

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "objects")
            executor = StubExecutor()
            engine = RepairRun(Journal(db), snapshots, 2, 4, 5, "tetgen", native_dir=base / "no-native",
                               model_planner=type("P", (), {"config": executor.config})(),
                               model_executor=executor)
            node = engine.record(None, snapshots.save(crossing_mesh(1)), None, "input", [])
            engine.executor_model_calls = 1
            engine.budget_markers = {"planner": engine.planner.priority(make_node(1, 12)),
                                     "executor": engine.planner.priority(make_node(1, 12))}
            state = {"parent": node, "pending_actions": ["cleanup"], "analysis": {"regions": []},
                     "best": make_node(2, 6), "plan_diagnosis": "", "plan_reason": ""}
            result = asyncio.run(engine.dispatch_plan(state))
        self.assertEqual(engine.executor_grants, 1)
        self.assertEqual(result["dispatched_action"], "cleanup")


if __name__ == "__main__":
    unittest.main()
