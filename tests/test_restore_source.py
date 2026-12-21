"""Restore an original surface region into a repaired result."""

import asyncio
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agents.planner import ChatPlanner, PlannerConfig, RestoreRequest
from agents.workflow import RepairRun
from geometry.mesh import Mesh, inspect
from geometry.transplant import transplant_regions
from storage.journal import Journal
from storage.snapshots import Snapshots

POINTS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                   [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
SIDES = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
BOTTOM = np.array([[0, 2, 1], [0, 3, 2]])
CURRENT_TOP = np.array([[4, 5, 6], [4, 6, 7]])
ORIGINAL_TOP = np.array([[4, 5, 7], [5, 6, 7]])


class TransplantTests(unittest.TestCase):
    def test_swap_welds_vertices_and_matches_boundaries(self):
        current = Mesh(POINTS, np.vstack((BOTTOM, CURRENT_TOP, SIDES)))
        original = Mesh(POINTS, np.vstack((BOTTOM, ORIGINAL_TOP, SIDES)))
        mesh, stats = transplant_regions(current, original, [2, 3], [2, 3])
        self.assertEqual(stats["removed_faces"], 2)
        self.assertEqual(stats["added_faces"], 2)
        self.assertEqual(stats["matched_boundary_edges"], 4)
        self.assertEqual(stats["new_vertices"], 0)
        diagnostics = inspect(mesh)
        self.assertEqual(diagnostics.open_edges, 0)
        self.assertEqual(diagnostics.tier, 2)

    def test_swap_exposes_mismatched_boundary(self):
        current = Mesh(POINTS, np.vstack((BOTTOM, CURRENT_TOP, SIDES)))
        original = Mesh(POINTS, np.vstack((BOTTOM, ORIGINAL_TOP, SIDES)))
        _, stats = transplant_regions(current, original, [2, 3], [2])
        self.assertEqual(stats["removed_faces"], 2)
        self.assertEqual(stats["added_faces"], 1)
        self.assertGreater(stats["unmatched_current_boundary_edges"], 0)


class RestoreSourceFlowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.snapshots = Snapshots(Path(self.directory.name) / "objects")
        self.current = self.snapshots.save(Mesh(POINTS, np.vstack((BOTTOM, CURRENT_TOP, SIDES))))
        self.original = self.snapshots.save(Mesh(POINTS, np.vstack((BOTTOM, ORIGINAL_TOP, SIDES))))
        self.engine = RepairRun(Journal(self.db), self.snapshots, 2, 4, 5, "tetgen",
                                native_dir=Path(self.directory.name) / "no-native")
        self.engine.root_artifact = self.original
        self.parent = self.engine.record(None, self.current, None, "input", [])

    def regions(self):
        return {"V1": {"face_ids": [2, 3], "mesh": "current", "predecessor": None,
                       "side": "added", "diff": "vs_original"},
                "V2": {"face_ids": [2, 3], "mesh": "original", "predecessor": None,
                       "side": "removed", "diff": "vs_original"}}

    def state(self, request):
        return {"parent": self.parent, "restore_request": request,
                "frontier": [(self.engine.frontier_priority(self.parent), self.parent.id, self.parent)],
                "best": self.parent}

    def test_restore_region_creates_an_acceptable_snapshot(self):
        self.engine.visual_regions[self.parent.artifact] = self.regions()
        request = RestoreRequest.model_validate({"current_region": "V1", "original_region": "V2"})
        result = asyncio.run(self.engine.restore_source(self.state(request)))
        self.assertIn("winner", result)
        restored = inspect(self.snapshots.load(result["winner"].artifact))
        self.assertEqual(restored.tier, 2)
        self.assertEqual(restored.open_edges, 0)
        feedback = [item for item in self.engine.feedback if item.get("status") == "restored"]
        self.assertEqual(len(feedback), 1)
        self.assertEqual(feedback[0]["restore"]["matched_boundary_edges"], 4)
        self.assertEqual(feedback[0]["action"], "restore_source_region")
        self.assertIsNone(result["restore_request"])

    def test_restore_rejects_non_original_removed_region(self):
        self.engine.visual_regions[self.parent.artifact] = self.regions()
        request = RestoreRequest.model_validate({"current_region": "V1", "original_region": "V1"})
        result = asyncio.run(self.engine.restore_source(self.state(request)))
        self.assertNotIn("winner", result)
        self.assertTrue(any(item.get("status") == "restore_rejected" for item in self.engine.feedback))


class RestoreRequestParseTests(unittest.TestCase):
    def test_planner_can_request_a_region_restore(self):
        planner = ChatPlanner(PlannerConfig("http://localhost:1/v1", "vision-model", "test-key"))
        planner.complete = lambda prompt, context, images=None: {
            "restore": {"current_region": "V3", "original_region": "V7"}}
        actions, reason, diagnosis, request = planner._plan([], {"inspection_available": ["visual"]}, dual=True)
        self.assertEqual(actions, [])
        self.assertIsInstance(request, RestoreRequest)
        self.assertEqual((request.current_region, request.original_region), ("V3", "V7"))


if __name__ == "__main__":
    unittest.main()
