"""The visual review gates acceptance: a rejected result cannot become the winner."""

import asyncio
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from agents.workflow import RepairRun
from geometry.mesh import Mesh
from storage.journal import Journal
from storage.snapshots import Snapshots

TETRA = (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float),
         np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]))


class FakePlanner:
    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []

    def review_images(self, question, images, context=None):
        self.calls.append({"question": question, "images": list(images), "context": context or {}})
        return dict(self.verdict)


class VisualGateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.snapshots = Snapshots(Path(self.directory.name) / "objects")

    def engine(self, verdict, visual_review=True):
        planner = FakePlanner(verdict)
        engine = RepairRun(Journal(self.db), self.snapshots, 2, 1, 5, "tetgen",
                           model_planner=planner, visual_review=visual_review)
        return engine, planner

    def test_rejected_visual_review_blocks_acceptance_and_records_feedback(self):
        engine, planner = self.engine({"looks_correct": False, "issues": ["the hole is still open"],
                                       "notes": "n"})
        root = self.snapshots.save(Mesh(*TETRA))
        result = self.snapshots.save(Mesh(TETRA[0], TETRA[1].copy()))
        engine.root_artifact = root
        node = engine.record(None, result, None, "input", [])
        self.assertFalse(asyncio.run(engine.visual_gate(node)))
        self.assertIn(node.artifact, engine.visual_failures)
        self.assertFalse(engine.acceptable(node))
        self.assertTrue(any(item.get("status") == "visual_review_failed" for item in engine.feedback))
        self.assertEqual(len(planner.calls), 1)
        self.assertGreaterEqual(len(planner.calls[0]["images"]), 6)

    def test_passed_visual_review_or_disabled_flag_stays_acceptable(self):
        engine, planner = self.engine({"looks_correct": True, "issues": [], "notes": "ok"})
        root = self.snapshots.save(Mesh(*TETRA))
        result = self.snapshots.save(Mesh(TETRA[0], TETRA[1].copy()))
        engine.root_artifact = root
        node = engine.record(None, result, None, "input", [])
        self.assertTrue(asyncio.run(engine.visual_gate(node)))
        self.assertNotIn(node.artifact, engine.visual_failures)
        self.assertEqual(len(planner.calls), 1)
        disabled, disabled_planner = self.engine({"looks_correct": False, "issues": ["x"], "notes": ""},
                                                 visual_review=False)
        disabled.root_artifact = root
        self.assertTrue(asyncio.run(disabled.visual_gate(node)))
        self.assertEqual(disabled_planner.calls, [])


class VisualRegionInspectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.snapshots = Snapshots(Path(self.directory.name) / "objects")

    def engine_and_node(self):
        engine = RepairRun(Journal(self.db), self.snapshots, 2, 1, 5, "tetgen")
        current = self.snapshots.save(Mesh(*TETRA))
        original = self.snapshots.save(Mesh(TETRA[0] + 0.25, TETRA[1].copy()))
        engine.root_artifact = original
        node = engine.record(None, current, None, "input", [])
        return engine, node

    def test_visual_region_inspection_uses_the_result_or_the_original_mesh(self):
        from agents.planner import InspectRegions
        engine, node = self.engine_and_node()
        engine.visual_regions[node.artifact] = {
            "V1": {"face_ids": [0, 1], "mesh": "current", "predecessor": None,
                   "side": "added", "diff": "vs_original"},
            "V2": {"face_ids": [0, 1], "mesh": "original", "predecessor": None,
                   "side": "removed", "diff": "vs_original"},
        }
        for region_id, mesh_kind in (("V1", "current"), ("V2", "original")):
            request = InspectRegions.model_validate({"visual_region": region_id, "rings": 0})
            state = {"parent": node, "inspection_request": request, "observations": []}
            result = asyncio.run(engine.observe_plan(state))
            observation = result["observations"][-1]
            self.assertEqual(observation["visual_region"], region_id)
            self.assertEqual(observation["mesh"], mesh_kind)
            self.assertIn("evidence", observation)
            self.assertEqual(observation["evidence"]["face_count"], 2)
            self.assertEqual(result["inspection_request"], None)

    def test_visual_region_cannot_be_combined_with_other_selectors(self):
        from pydantic import ValidationError

        from agents.planner import InspectRegions
        for bad in ({"visual_region": "V1", "face_ids": [0]}, {"visual_region": "V1", "kind": "intersection"},
                    {"visual_region": "V1", "zone_id": "Z0"}, {"visual_region": "not-a-region"}):
            with self.assertRaises(ValidationError):
                InspectRegions.model_validate(bad)
        request = InspectRegions.model_validate({"face_ids": list(range(64))})
        self.assertEqual(len(request.face_ids), 64)


if __name__ == "__main__":
    unittest.main()
