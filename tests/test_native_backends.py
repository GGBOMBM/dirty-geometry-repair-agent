import asyncio
import sqlite3
import sys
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
from mcp_servers.native_backend import (
    DEFAULT_NATIVE_DIR,
    PATCH_REBUILD,
    PATCH_SEED_FACE,
    NativeTool,
    _only_reindexed,
    discover_native,
)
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

    def test_optional_cgal_operations_require_worker_advertisement(self):
        suffix = ".exe" if sys.platform == "win32" else ""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / f"mesh_repair_cgal{suffix}").write_bytes(b"legacy worker fixture")
            with patch("mcp_servers.native_backend._advertised_actions", return_value=frozenset()):
                self.assertIn("cgal_repair_soup", discover_native(root, None, 20))
                self.assertNotIn("cgal_stitch_borders", discover_native(root, None, 20))
            with patch("mcp_servers.native_backend._advertised_actions",
                       return_value=frozenset({"cgal_stitch_borders", "unknown_action"})):
                available = discover_native(root, None, 20)
            self.assertIn("cgal_stitch_borders", available)
            self.assertNotIn("cgal_orient_soup", available)
            self.assertNotIn("unknown_action", available)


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

    def test_local_reconstruction_recipe_has_bounded_versioned_options(self):
        from mcp_servers.extensions import Recipe

        registry = {PATCH_REBUILD: (None, "cgal-patch:1")}
        p = {"steps": [{"op": PATCH_REBUILD, "rings": 1, "sharp_angle": 65}]}
        recipe = Recipe.parse(p, registry)
        self.assertEqual(recipe.payload(), p)
        self.assertNotEqual(Recipe.parse({"steps": [{"op": PATCH_REBUILD}]}, registry).name, recipe.name)
        for key, invalid in (("rings", -1), ("rings", 4), ("sharp_angle", 81), ("sharp_angle", "65"),
                             ("seed_face", -1), ("command", "other")):
            with self.subTest(key=key, invalid=invalid), self.assertRaises(ValueError):
                Recipe.parse({"steps": [{**p["steps"][0], key: invalid}]}, registry)
        seeded = {**p["steps"][0], "seed_face": 5}
        with self.assertRaisesRegex(ValueError, "installed CGAL patch worker"):
            Recipe.parse({"steps": [seeded]}, registry)
        worker = NativeTool(PATCH_REBUILD, (), "test", 15, frozenset({PATCH_SEED_FACE}))
        registry[PATCH_REBUILD] = (worker, worker.version)
        self.assertEqual(Recipe.parse({"steps": [seeded]}, registry).payload(), {"steps": [seeded]})
        with self.assertRaisesRegex(ValueError, "first recipe step"):
            Recipe.parse({"steps": [{"op": "orient"}, seeded]}, registry)

    def test_local_reconstruction_reports_mcp_precondition_back_to_planner(self):
        if PATCH_REBUILD not in discover_native(DEFAULT_NATIVE_DIR, None, 30):
            self.skipTest("CGAL local reconstruction worker has not been built")

        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)

        def plan(_prompt, context):
            self.assertIn(PATCH_REBUILD, context["extension_operators"])
            if context["feedback"]:
                self.assertIn("no intersecting faces", context["feedback"][-1]["reason"])
                return {"actions": ["fill_small_holes"], "root_cause": "Test scenario root cause", "diagnosis": "Missing triangular face", "reason": "Fill loop"}
            return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "Test whether local reconstruction applies", "reason": "Probe local patch",
                    "extension": {"steps": [{"op": PATCH_REBUILD, "rings": 1, "sharp_angle": 65}]}}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            snapshots = Snapshots(Path(directory))
            run = RepairRun(Journal(db), snapshots, 2, 4, 30, None, model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan), patch.object(
                executor, "complete", return_value={"action": "fill_small_holes", "reason": "Boundary loop was verified"}
            ):
                winner, _ = asyncio.run(run.search(snapshots.save(Mesh(POINTS, FACES[:-1])), "open tetrahedron"))
            self.assertIsNotNone(winner)
            self.assertEqual(winner.tier, 2)
            self.assertEqual(db.execute(
                "SELECT COUNT(*) FROM agent_events WHERE stage = 'extension_rejected'"
            ).fetchone(), (1,))

    def test_planner_registers_local_reconstruction_that_preserves_box_walls(self):
        tool = discover_native(DEFAULT_NATIVE_DIR, None, 30).get(PATCH_REBUILD)
        if not tool or PATCH_SEED_FACE not in tool.capabilities:
            self.skipTest("The seeded CGAL local reconstruction worker has not been built")

        n = 9
        top = np.array([(x, y, 1.) for y in range(n) for x in range(n)])
        faces = []
        for y in range(n - 1):
            for x in range(n - 1):
                a = y * n + x
                faces.extend(([a, a + 1, a + n + 1], [a, a + n + 1, a + n]))
        rim = [*range(n), *(y * n + n - 1 for y in range(1, n)),
               *((n - 1) * n + x for x in reversed(range(n - 1))), *(y * n for y in reversed(range(1, n - 1)))]
        bottom = top[rim].copy()
        bottom[:, 2] = 0
        points = np.vstack((top, bottom, [4., 4., 0.]))
        for j, a in enumerate(rim):
            k = (j + 1) % len(rim)
            b, low_a, low_b = rim[k], n * n + j, n * n + k
            faces.extend(([b, a, low_a], [b, low_a, low_b], [low_b, low_a, len(points) - 1]))
        points[4 * n + 4] += [1.35, .07, 0]
        mesh = Mesh(points, np.array(faces))

        def walls_and_floor(m):
            return {tuple(sorted(map(tuple, triangle))) for triangle in m.points[m.faces] if (triangle[:, 2] == 0).any()}

        proposal = {"steps": [{"op": PATCH_REBUILD, "rings": 1, "sharp_angle": 60, "seed_face": 74}]}
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=1)
        planner, executor = ChatPlanner(config), ChatExecutor(config)

        def plan(_prompt, context):
            self.assertIn(PATCH_REBUILD, context["candidate_tools"])
            self.assertTrue(context["extension_evidence"]["local_rebuild_seeds"])
            return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "Folded patch on an otherwise closed box",
                    "reason": "Rebuild the folded patch and preserve the outline", "extension": proposal}

        def dispatch(_prompt, context):
            name, tool = next(iter(context["proposed_tools"].items()))
            self.assertEqual(tool["verified_geometry"]["tier"], 2)
            return {"action": name, "reason": "The probe removed the crossing"}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            snapshots = Snapshots(Path(directory))
            run = RepairRun(Journal(db), snapshots, 2, 4, 30, None, model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan), patch.object(
                executor, "complete", side_effect=dispatch
            ):
                winner, root = asyncio.run(run.search(snapshots.save(mesh), "folded box top"))
            self.assertGreater(root.diagnostics.self_intersections, 0)
            self.assertIsNotNone(winner)
            self.assertEqual(winner.trace[-1]["extension"], proposal)
            self.assertEqual(winner.tier, 2)
            self.assertEqual(walls_and_floor(snapshots.load(winner.artifact)), walls_and_floor(mesh))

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
            return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "Duplicate face and detached seam",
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

    def test_cgal_orientation_and_stitching_run_separately_and_as_a_planner_recipe(self):
        actions = ["cgal_orient_soup", "cgal_stitch_borders"]
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 30)
        if not set(actions) <= backends.keys():
            self.skipTest("The CGAL worker with separately advertised seam operators has not been built")

        faces = FACES.copy()
        points = np.vstack((POINTS, POINTS[faces[-1]]))
        faces[-1] = [4, 5, 6]
        faces[1] = faces[1, ::-1]
        mesh = Mesh(points, faces)
        proposal = {"steps": [{"op": name} for name in actions]}
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)

        def plan(_prompt, context):
            self.assertTrue(set(actions) <= context["candidate_tools"].keys())
            self.assertTrue(set(actions) <= context["extension_operators"].keys())
            return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "Exact border seam and a winding conflict",
                    "reason": "Orient the crossing seam faces before stitching", "extension": proposal}

        def dispatch(_prompt, context):
            tool_name, tool = next(iter(context["proposed_tools"].items()))
            self.assertEqual(tool["steps"], proposal["steps"])
            return {"action": tool_name, "reason": "Probe confirmed a closed oriented shell"}

        async def run_individual_tools(snapshots, artifact):
            agent = ExecutionAgent(snapshots, 30)
            try:
                first = await agent.execute(actions[0], artifact)
                intermediate = inspect(snapshots.load(first["artifact"]))
                self.assertEqual((intermediate.faces, intermediate.open_edges, intermediate.reversed_edges), (4, 6, 0))
                second = await agent.execute(actions[1], first["artifact"])
                self.assertEqual(inspect(snapshots.load(second["artifact"])).tier, 2)
            finally:
                await agent.aclose()

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            snapshots = Snapshots(Path(directory))
            artifact = snapshots.save(mesh)
            asyncio.run(run_individual_tools(snapshots, artifact))
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan), patch.object(
                executor, "complete", side_effect=dispatch
            ):
                winner, _ = asyncio.run(run.search(artifact, "exact seam with winding conflict"))
            self.assertIsNotNone(winner)
            self.assertEqual((winner.tier, winner.diagnostics.faces), (2, 4))
            self.assertEqual(winner.trace[-1]["extension"], proposal)
