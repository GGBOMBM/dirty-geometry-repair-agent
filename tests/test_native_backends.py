import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_mesh_repair import FACES, POINTS

from agents.executor import ChatExecutor, ExecutionAgent
from agents.planner import ChatPlanner, PlannerConfig
from agents.workflow import RepairRun
from geometry.mesh import Mesh, inspect
from mcp_servers.native_backend import DEFAULT_NATIVE_DIR, _only_reindexed, discover_native
from storage.journal import Journal
from storage.snapshots import Snapshots


class NativeBackendTests(unittest.TestCase):
    def test_reindexing_is_not_repair(self):
        mesh = Mesh(POINTS, FACES)
        order = np.array([3, 0, 2, 1])
        shuffled = np.argsort(order)[np.roll(FACES[::-1], 1, axis=1)]
        self.assertTrue(_only_reindexed(mesh, Mesh(POINTS[order], shuffled)))
        self.assertFalse(_only_reindexed(mesh, Mesh(POINTS[order], shuffled[:, ::-1])))

    def check_repair(self, name, mesh):
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 20)
        if name not in backends:
            self.skipTest(f"{name} executable has not been built")
        self.assertLess(inspect(mesh).tier, 2)
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            agent = ExecutionAgent(snapshots, 30)
            result = asyncio.run(agent.execute(name, snapshots.save(mesh)))
            self.assertEqual(result["version"], backends[name].version)
            self.assertEqual(inspect(snapshots.load(result["artifact"])).tier, 2)

    def test_cgal_repairs_triangle_soup(self):
        self.check_repair("cgal_repair_soup",
                          Mesh(POINTS[FACES].reshape(-1, 3), np.arange(12).reshape(-1, 3)))

    def test_cgal_closes_five_edge_hole(self):
        angles = np.arange(5) * 2 * np.pi / 5
        points = np.vstack((np.column_stack((np.cos(angles), np.sin(angles), np.zeros(5))), [0, 0, 1]))
        faces = np.array([[i, (i + 1) % 5, 5] for i in range(5)])
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 20)
        if "cgal_fill_holes" not in backends:
            self.skipTest("CGAL executable has not been built")
        with tempfile.TemporaryDirectory() as directory, sqlite3.connect(":memory:") as db:
            snapshots = Snapshots(Path(directory))
            original = snapshots.save(Mesh(points, faces))
            engine = RepairRun(Journal(db), snapshots, 2, 8, 30, "tetgen")
            winner, _ = asyncio.run(engine.search(original, "five-edge hole"))
            self.assertIsNotNone(winner)
            self.assertEqual(winner.tier, 2)
            self.assertEqual(winner.trace[-1]["name"], "cgal_fill_holes")

    def test_geogram_welds_close_points(self):
        points = POINTS[FACES].copy()
        points += np.arange(4)[:, None, None] * 1e-9
        self.check_repair("geogram_repair", Mesh(points.reshape(-1, 3), np.arange(12).reshape(-1, 3)))

    def test_occt_sews_close_faces(self):
        points = POINTS[FACES].copy()
        points += np.arange(4)[:, None, None] * 1e-8
        self.check_repair("occ_sew_faces", Mesh(points.reshape(-1, 3), np.arange(12).reshape(-1, 3)))

    def test_shape_fix_retriangulates_a_seam_that_changes_face_topology(self):
        points = np.vstack((POINTS, (POINTS[0] + POINTS[1]) / 2))
        faces = np.vstack((FACES[[0, 2, 3]], [[0, 4, 3], [4, 1, 3]]))
        mesh = Mesh(points, faces)
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 30)
        if "occ_shape_fix" not in backends:
            self.skipTest("OCCT ShapeFix worker has not been built")
        with self.assertRaisesRegex(RuntimeError, "changed the triangular face topology"):
            backends["occ_sew_faces"](mesh)
        self.check_repair("occ_shape_fix", mesh)

    def test_cgal_duplicates_nonmanifold_edges(self):
        """Three faces glued along one edge must become separate manifold sheets."""
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0], [0., 0, 1]])
        mesh = Mesh(points, np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]]))
        self.assertGreater(inspect(mesh).nonmanifold_edges, 0)
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 60)
        if "cgal_duplicate_nonmanifold" not in backends:
            self.skipTest("CGAL executable has not been built")
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            agent = ExecutionAgent(snapshots, 60)
            result = asyncio.run(agent.execute("cgal_duplicate_nonmanifold", snapshots.save(mesh)))
            fixed = snapshots.load(result["artifact"])
        self.assertEqual(inspect(fixed).nonmanifold_edges, 0)

    def test_cgal_self_intersection_action_never_worsens(self):
        """Guards the plumbing and the no-worse property, not a full repair.

        How much CGAL clears depends on the geometry: on Thingi10K it took one folded
        shell from 63 self-intersections to 0 but left 29 of 124 on another, and it
        leaves a tangled cube untouched. A full-repair assertion here would encode a
        behaviour the library does not guarantee.
        """
        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                             [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
        faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        tangled = vertices.copy()
        tangled[0] = [1.5, 0.5, 0.5]
        mesh = Mesh(tangled, faces)
        before = inspect(mesh).self_intersections
        self.assertGreater(before, 0)
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 120)
        if "cgal_remove_self_intersections" not in backends:
            self.skipTest("CGAL executable has not been built")
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            agent = ExecutionAgent(snapshots, 120)
            result = asyncio.run(agent.execute("cgal_remove_self_intersections", snapshots.save(mesh)))
            fixed = snapshots.load(result["artifact"])
        self.assertLessEqual(inspect(fixed).self_intersections, before)
        self.assertGreater(inspect(fixed).faces, 0)


class NativeRegistryTests(unittest.TestCase):
    def test_every_native_action_has_a_planner_description(self):
        """A worker the planner cannot describe is invisible, so keep the two in step."""
        from agents.planner import TOOL_DESCRIPTIONS
        from mcp_servers.native_backend import NATIVE_ACTIONS
        for action in NATIVE_ACTIONS:
            self.assertIn(action, TOOL_DESCRIPTIONS, action)


class NativeRecipeTests(unittest.TestCase):
    """Native workers must be composable, not only callable one at a time."""

    def test_every_native_operator_is_accepted_by_the_recipe_schema(self):
        from mcp_servers.extensions import NATIVE_OPERATORS, RecipeInput

        for name in NATIVE_OPERATORS:
            RecipeInput.model_validate({"steps": [{"op": name}]})

    def test_native_steps_compose_into_one_recipe(self):
        from mcp_servers.extensions import Recipe

        registry = {"cgal_duplicate_nonmanifold": (None, "cgal:1"), "occ_sew_faces": (None, "occt:1")}
        recipe = Recipe.parse({"steps": [{"op": "cgal_duplicate_nonmanifold"},
                                         {"op": "occ_sew_faces"}]}, registry)
        self.assertEqual([op for op, _ in recipe.steps],
                         ["cgal_duplicate_nonmanifold", "occ_sew_faces"])
        self.assertTrue(recipe.name.startswith("ext_"))

    def test_a_single_native_step_must_use_its_tool_name(self):
        from mcp_servers.extensions import Recipe

        with self.assertRaises(ValueError):
            Recipe.parse({"steps": [{"op": "geogram_repair"}]}, {"geogram_repair": (None, "v")})

    def test_an_unavailable_operator_is_rejected(self):
        from mcp_servers.extensions import Recipe

        with self.assertRaises(ValueError):
            Recipe.parse({"steps": [{"op": "occ_sew_faces"}, {"op": "cgal_repair_soup"}]}, {})

    def test_a_composed_recipe_runs_against_real_workers(self):
        from mcp_servers.extensions import Recipe

        backends = discover_native(DEFAULT_NATIVE_DIR, None, 120)
        needed = {"cgal_duplicate_nonmanifold", "geogram_repair"}
        if not needed <= set(backends):
            self.skipTest("native workers have not been built")
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0], [0., 0, 1]])
        mesh = Mesh(points, np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]]))
        self.assertGreater(inspect(mesh).nonmanifold_edges, 0)
        recipe = Recipe.parse({"steps": [{"op": "cgal_duplicate_nonmanifold"},
                                         {"op": "geogram_repair"}]})
        output = recipe.apply(mesh)
        self.assertGreater(len(output.faces), 0)
        self.assertLessEqual(inspect(output).nonmanifold_edges, inspect(mesh).nonmanifold_edges)

    def test_planner_proposal_is_probed_and_dispatched_to_native_workers(self):
        proposal = {"steps": [{"op": "cgal_repair_soup"}, {"op": "occ_sew_faces"}]}
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 30)
        if not {step["op"] for step in proposal["steps"]} <= backends.keys():
            self.skipTest("CGAL and OCCT workers have not been built")

        detached = POINTS[FACES[-1]] + 1e-7
        mesh = Mesh(np.vstack((POINTS, detached)), np.vstack((FACES[:-1], [[4, 5, 6]], FACES[0])))
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)

        def plan(_prompt, context):
            evidence = context["extension_evidence"]["native_composition"]
            self.assertIn("nonmanifold_edges", evidence["blockers"])
            self.assertIn("occ_sew_faces", context["extension_operators"])
            return {"actions": [], "diagnosis": "Duplicate face and detached seam",
                    "reason": "Deduplicate before sewing", "extension": proposal}

        def dispatch(_prompt, context):
            name, tool = next(iter(context["proposed_tools"].items()))
            self.assertEqual(tool["steps"], proposal["steps"])
            self.assertEqual(tool["verified_geometry"]["tier"], 2)
            return {"action": name, "reason": "The native probe closed the seam"}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            snapshots = Snapshots(Path(directory))
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan), patch.object(
                executor, "complete", side_effect=dispatch
            ):
                winner, root = asyncio.run(run.search(snapshots.save(mesh), "duplicate face and detached seam"))
            self.assertEqual(root.tier, 0)
            self.assertIsNotNone(winner)
            self.assertEqual(winner.tier, 2)
            self.assertEqual(winner.trace[-1]["extension"], proposal)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM agent_events WHERE stage = 'extension_registered'"
            ).fetchone(), (1,))
