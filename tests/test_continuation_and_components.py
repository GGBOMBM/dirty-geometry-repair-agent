import asyncio
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

import meshio
import numpy as np
from test_mesh_repair import FACES, POINTS

from agents.executor import ChatExecutor
from agents.extensions import StagedExtension
from agents.planner import ChatPlanner, InspectRegions
from agents.workflow import Node, RepairRun
from geometry.localize import localize
from geometry.mesh import Mesh, inspect
from mcp_servers.extensions import Recipe
from mcp_servers.native_backend import PATCH_MAX_PAIRS, PATCH_REBUILD
from mcp_servers.tools import orient_components
from mesh_repair import main
from storage.journal import Journal
from storage.snapshots import Snapshots


class ContinuationTests(unittest.TestCase):
    def test_cli_links_rounds_after_improvement_and_model_budget_exhaustion(self):
        faces = FACES[:-1].copy()
        faces[0] = faces[0, ::-1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.toml"
            config.write_text("""
[repair_agent]
base_url = "http://127.0.0.1:1/v1"
model = "test"
api_key = "test"
max_calls = 1

[execution_agent]
provider = "repair_agent"
max_calls = 4

[repair_policy]
executor_assess = false
""", encoding="utf-8")
            source, output = root / "input.obj", root / "output.obj"
            meshio.write(source, meshio.Mesh(POINTS, [("triangle", faces)]))
            stdout = io.StringIO()
            with (patch.object(ChatPlanner, "make_plan", side_effect=[
                      (["orient"], "Orient first", "Winding conflict", None),
                      (["fill_small_holes"], "Fill the loop", "Open boundary", None),
                  ]),
                  patch.object(ChatExecutor, "dispatch", side_effect=lambda actions, _: (actions[0], "approve")),
                  patch.object(ChatExecutor, "assess", return_value="") as assess,
                  redirect_stdout(stdout)):
                code = main([str(source), "--out", str(output), "--store", str(root / "store"),
                             "--log-dir", str(root / "logs"), "--native-dir", str(root / "no-native"),
                             "--config", str(config), "--rounds", "2"])
            report = json.loads(stdout.getvalue())
            self.assertEqual(code, 0, report)
            first, second = report["rounds"]
            self.assertEqual(first["model_budget_exhausted"], "planner")
            self.assertEqual(second["resumed_from"], {"run_id": first["run_id"], "node_id": first["best_node"]})
            self.assertEqual(report["round_totals"]["model_calls"], 2)
            self.assertEqual(report["round_totals"]["executor_model_calls"], 2)
            self.assertEqual(report["continuation_stop"], "accepted")
            assess.assert_not_called()
            self.assertTrue(output.is_file())


class ComponentTests(unittest.TestCase):
    def test_component_diagnostics_and_winding_keep_other_faces(self):
        faces = np.vstack((FACES, FACES + 4))
        faces[0] = faces[0, ::-1]
        mesh = Mesh(np.vstack((POINTS, POINTS + 3)), faces)
        analysis = localize(mesh, [], 0)
        self.assertEqual([part["reversed_edges"] for part in analysis["component_summary"]], [3, 0])
        repaired = orient_components(mesh)
        self.assertEqual(inspect(repaired).tier, 2)
        np.testing.assert_array_equal(repaired.points, mesh.points)
        np.testing.assert_array_equal(repaired.faces[4:], mesh.faces[4:])

    def test_patch_candidate_is_filtered_only_above_pair_limit(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            root = Path(directory)
            engine = RepairRun(Journal(db), Snapshots(root / "objects"), 2, 4, 5, "tetgen",
                               native_dir=root / "no-native", model_planner=object())
            engine.native_tools[PATCH_REBUILD] = object()
            mesh = Mesh(POINTS, FACES)
            d = replace(inspect(mesh), self_intersections=PATCH_MAX_PAIRS)
            analysis = dict(localize(mesh, [], 0), same_component_pairs=1)
            self.assertIn(PATCH_REBUILD, engine.eligible_actions(Node(1, "x", d, [], 0), analysis))
            large = replace(d, self_intersections=PATCH_MAX_PAIRS + 1)
            self.assertNotIn(PATCH_REBUILD, engine.eligible_actions(Node(2, "y", large, [], 0), analysis))

    def test_frontier_variant_keeps_canonical_best_priority(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            root = Path(directory)
            engine = RepairRun(Journal(db), Snapshots(root / "objects"), 2, 4, 5, "tetgen",
                               native_dir=root / "no-native", frontier_order="open-edges")
            d = inspect(Mesh(POINTS, FACES[:-1]))
            fewer_crossings = Node(1, "x", replace(d, open_edges=10, self_intersections=1), [], 0)
            fewer_openings = Node(2, "y", replace(d, open_edges=2, self_intersections=5), [], 0)
            self.assertLess(engine.planner.priority(fewer_crossings), engine.planner.priority(fewer_openings))
            self.assertLess(engine.frontier_priority(fewer_openings), engine.frontier_priority(fewer_crossings))

    def test_cached_observation_keeps_its_scope(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            root = Path(directory)
            engine = RepairRun(Journal(db), Snapshots(root / "objects"), 2, 4, 5, "tetgen",
                               native_dir=root / "no-native")
            mesh = Mesh(POINTS, FACES[:-1])
            artifact = engine.snapshots.save(mesh)
            node = Node(1, artifact, inspect(mesh), [], 0)
            engine.intersection_pairs[artifact] = []
            state = {"parent": node, "inspection_request": InspectRegions(face_ids=[0]), "analysis": {}}
            with (patch.object(engine.journal, "agent_event"),
                  patch("agents.workflow.inspect_snapshot", new=AsyncMock(
                      return_value={"neighborhood": {"face_ids": [0]}})) as inspect_once):
                first = asyncio.run(engine.observe_plan(state))["observations"][0]
                second = asyncio.run(engine.observe_plan(state))["observations"][0]
            inspect_once.assert_awaited_once()
            self.assertEqual(first["local_scope"], second["local_scope"])
            self.assertTrue(second["cached"])

    def test_reuse_disallows_scope_bound_and_unexecuted_extensions(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            root = Path(directory)
            engine = RepairRun(Journal(db), Snapshots(root / "objects"), 2, 4, 5, "tetgen",
                               native_dir=root / "no-native")
            d = inspect(Mesh(POINTS, FACES[:-1]))
            parent = Node(1, "new", d, [], 0)
            recipe = Recipe.parse({"steps": [{"op": "orient"}, {"op": "fill_small_holes"}]})
            key = ("prior", recipe.name)
            engine.extensions[key] = StagedExtension(recipe, "candidate", 2, d)
            request = {"reuse": recipe.name}
            with self.assertRaises(ValueError):
                engine.resolve_reuse(request, parent)
            engine.attempts[key] = Node(2, "candidate", d, [], 0)
            self.assertEqual(engine.resolve_reuse(request, parent), recipe.payload())
            engine.extensions[key] = replace(engine.extensions[key], local_scope="patch_old")
            with self.assertRaises(ValueError):
                engine.resolve_reuse(request, parent)
