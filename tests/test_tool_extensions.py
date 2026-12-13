import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from agents.executor import ChatExecutor, ExecutionAgent
from agents.planner import ChatPlanner, PlannerConfig, PlannerError
from agents.workflow import RepairRun
from geometry.mesh import Mesh, inspect
from geometry.planar_caps import planar_cap_replacements
from mcp_servers.extensions import Recipe, boundary_matches
from storage.journal import Journal
from storage.snapshots import Snapshots
from test_mesh_repair import FACES, POINTS


def split_seam() -> Mesh:
    points = np.vstack((POINTS, POINTS[FACES[-1]] + 1e-7))
    return Mesh(points, np.vstack((FACES[:-1], [[4, 5, 6]])))


def overlapping_base() -> Mesh:
    xy = np.array([[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]])
    points = np.vstack((np.column_stack((xy, np.zeros(6))), np.column_stack((xy, np.ones(6)))))
    base = [(1, (j + 1) % 6, j % 6) for j in range(2, 6)]
    top = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]]) + 6
    wall = [(i, (i + 1) % 6, (i + 1) % 6 + 6) for i in range(6)]
    wall += [(i, (i + 1) % 6 + 6, i + 6) for i in range(6)]
    return Mesh(points, np.vstack((base, top, wall)))


class ToolExtensionTests(unittest.TestCase):
    def test_planar_cap_is_local_and_a_malformed_plan_can_retry(self):
        mesh = overlapping_base()
        self.assertGreater(inspect(mesh).self_intersections, 0)
        self.assertEqual([ids for ids, _ in planar_cap_replacements(mesh)], [[0, 1, 2, 3]])
        proposal = {"steps": [{"op": "retriangulate_planar_base"}]}
        recipe = Recipe.parse(proposal)
        repaired = recipe.apply(mesh)
        self.assertEqual(inspect(repaired).tier, 2)
        np.testing.assert_array_equal(repaired.points, mesh.points)
        np.testing.assert_array_equal(repaired.faces[4:], mesh.faces[4:])
        self.assertEqual(list(planar_cap_replacements(repaired)), [])
        planner = ChatPlanner(PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=3))
        executor = ChatExecutor(planner.config)
        contexts = []

        def plan(_prompt, context):
            contexts.append(context.copy())
            if len(contexts) == 1:
                raise PlannerError("model returned an invalid JSON response")
            if len(contexts) == 2:
                return {"inspect": {"kind": "intersection"}}
            return {"diagnosis": "Overlapping lowest horizontal cap", "actions": [],
                    "reason": "Use the evidence for the cap rim", "extension": proposal}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "snapshots")
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                            model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan), patch.object(
                executor, "complete", return_value={"action": recipe.name, "reason": "Verified local cap"}
            ):
                winner, _ = asyncio.run(run.search(snapshots.save(mesh), "overlapping base"))
            self.assertEqual(contexts[0]["extension_evidence"]["planar_base_caps"], 1)
            self.assertIn("invalid JSON", contexts[1]["previous_request_error"])
            self.assertEqual((run.model_calls, run.planner_replies), (3, 2))
            self.assertTrue(contexts[2]['observations'][0]['regions'])
            self.assertEqual(contexts[2]['observations'][0]['regions'][0]['kind'], 'intersection')
            self.assertEqual(winner.tier, 2)

    def test_economy_validates_cap_without_model_calls(self):
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key")
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / 'snapshots')
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / 'no-native',
                            model_planner=planner, model_executor=executor, economy=True)
            with patch.object(planner, 'complete', side_effect=AssertionError('Planner called')), patch.object(
                executor, 'complete', side_effect=AssertionError('Executor called')
            ):
                winner, _ = asyncio.run(run.search(snapshots.save(overlapping_base()), 'overlapping base'))
            self.assertEqual(winner.tier, 2)
            self.assertEqual((run.model_calls, run.executor_model_calls), (0, 0))
            self.assertEqual(run.usage.report()['cost_usd'], 0)

    def test_recipe_rejects_builtin_alias_and_untrusted_parameters(self):
        proposals = (
            {"steps": [{"op": "cleanup"}]},
            {"name": "cleanup", "steps": [{"op": "orient"}]},
            {"steps": [{"op": "shell", "cmd": "anything"}]},
            {"steps": [{"op": "weld_boundary_vertices", "tolerance": True}]},
            {"steps": [{"op": "weld_boundary_vertices", "tolerance": 0.001}]},
            {"steps": [{"op": "orient", "script": "anything"}, {"op": "cleanup"}]},
        )
        for proposal in proposals:
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                Recipe.parse(proposal)

    def test_weld_requires_opposed_edges_and_unique_neighbors(self):
        mesh = split_seam()
        self.assertEqual(boundary_matches(mesh, 1e-6)[1], 6)
        exact = Mesh(np.vstack((POINTS, POINTS[FACES[-1]])), mesh.faces)
        self.assertEqual(boundary_matches(exact, 1e-6)[1], 6)
        reversed_patch = Mesh(mesh.points, np.vstack((FACES[:-1], [[6, 5, 4]])))
        self.assertEqual(boundary_matches(reversed_patch, 1e-6)[1], 0)
        ambiguous = Mesh(np.vstack((mesh.points, mesh.points[4:] + 1e-8)),
                         np.vstack((mesh.faces, [[7, 8, 9]])))
        self.assertEqual(boundary_matches(ambiguous, 1e-6)[1], 0)

    def test_validation_feedback_registers_real_mcp_tool_and_executor_adopts_it(self):
        mesh = split_seam()
        self.assertEqual(inspect(mesh).open_edges, 6)
        bad = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-9}]}
        good = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}, {"op": "cleanup"}]}
        recipe = Recipe.parse(good)
        self.assertEqual(Recipe.parse(recipe.payload()), recipe)
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        calls = []

        def plan(_prompt, context):
            calls.append(context)
            proposal = bad if len(calls) == 1 else good
            return {"actions": [], "diagnosis": "A narrow detached seam", "reason": "Weld the matching edges",
                    "extension": proposal}

        def dispatch(_prompt, context):
            self.assertEqual(list(context["proposed_tools"]), [recipe.name])
            proposed = context["proposed_tools"][recipe.name]
            self.assertEqual(proposed["steps"], good["steps"])
            self.assertEqual(proposed["version"], recipe.version)
            self.assertEqual(proposed["verified_geometry"]["open_edges"], 0)
            return {"action": recipe.name, "reason": "Adopt the preflight-validated repair"}

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            snapshots = Snapshots(base / "snapshots")
            with closing(sqlite3.connect(base / "audit.sqlite3")) as connection:
                journal = Journal(connection)
                with patch.object(planner, "complete", side_effect=plan), patch.object(
                    executor, "complete", side_effect=dispatch
                ), patch.object(ExecutionAgent, "execute", side_effect=AssertionError("Unexpected legacy call")):
                    run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                                    model_planner=planner, model_executor=executor)
                    artifact = snapshots.save(mesh)
                    winner, root = asyncio.run(run.search(artifact, "split seam"))
                self.assertEqual(calls[0]["extension_evidence"]["opposite_near_boundary_edges"], 6)
                self.assertIn("did not improve", calls[1]["feedback"][-1]["reason"])
                self.assertEqual((run.extension_proposals, len(run.attempts)), (2, 1))
                self.assertEqual(winner.tier, 2)
                self.assertEqual(winner.trace, [{"name": recipe.name, "version": recipe.version, "extension": good}])
                self.assertEqual(run.extension_descriptions(winner.artifact, [recipe.name]), {})
                self.assertEqual(root.artifact, artifact)
                self.assertEqual(connection.execute(
                    "SELECT stage FROM agent_events WHERE stage LIKE 'extension_%' ORDER BY id"
                ).fetchall(), [("extension_rejected",), ("extension_registered",)])
                run.finish("accepted", winner, root)
                next_run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                                     model_planner=planner, model_executor=executor)

                def replay_plan(_prompt, context):
                    self.assertNotIn(recipe.name, context["candidate_tools"])
                    hint = context["case_hints"][0]
                    self.assertEqual(hint["run_id"], run.id)
                    return {"actions": [], "diagnosis": "Similar seam", "reason": "Reuse the validated recipe",
                            "extension": hint["extension_recipes"][recipe.name]}

                with patch.object(planner, "complete", side_effect=replay_plan), patch.object(
                    executor, "complete", side_effect=dispatch
                ):
                    next_winner, _ = asyncio.run(next_run.search(artifact, "similar seam"))
                self.assertEqual(next_winner.trace, winner.trace)
                self.assertEqual(next_run.extension_proposals, 1)


if __name__ == "__main__":
    unittest.main()
