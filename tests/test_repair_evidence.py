import asyncio
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from agents.observations import inspect_snapshot
from agents.planner import ChatPlanner, InspectRegions, PlannerConfig, PlannerError
from geometry.mesh import Mesh, inspect
from geometry.neighborhood import MAX_PATCH_FACES, verify_patch, zone_scope_summary
from geometry.repair_evidence import intersection_partitions, winding_cycles
from mesh_repair import main


def overlapping_triangles():
    points = np.tile([[0., 0, 0], [1., 0, 0], [0., 1, 0]], (18, 1))
    # A degenerate first face exercises mapping valid-face pair IDs back to input.
    faces = np.vstack(([0, 0, 0], np.arange(len(points)).reshape(-1, 3)))
    return Mesh(points, faces)


class RepairEvidenceTests(unittest.TestCase):
    def test_dense_zones_include_pairs_outside_the_global_sample(self):
        mesh = overlapping_triangles()
        sample, partitions = [], []
        diagnostics = inspect(mesh, intersection_pairs=sample, intersection_evidence=lambda p, pairs:
                              partitions.extend(intersection_partitions(p, mesh.faces, pairs)))
        self.assertEqual(diagnostics.self_intersections, 153)
        self.assertEqual(len(sample), 128)
        zone, = partitions
        self.assertEqual(zone["pair_count"], 153)
        self.assertNotIn(0, zone["core_face_ids"])
        self.assertEqual(zone["pairs_inside_core"], 66)
        self.assertEqual(zone["pairs_leaving_core"], 72)

    def test_observed_zone_remains_bounded_and_protects_exterior_faces(self):
        mesh = overlapping_triangles()
        zones = []
        inspect(mesh, intersection_evidence=lambda p, pairs:
                zones.extend(intersection_partitions(p, mesh.faces, pairs)))
        zones = zone_scope_summary(mesh, zones)
        observation = asyncio.run(inspect_snapshot(InspectRegions(zone_id=zones[0]["zone_id"], rings=2),
                                                   {"intersection_zones": zones}, mesh))
        patch_info = observation["neighborhood"]
        self.assertLessEqual(len(patch_info["face_ids"]), MAX_PATCH_FACES)
        for pair in patch_info["pair_evidence"]:
            self.assertEqual(pair["contact_dimension"], 2)
            self.assertAlmostEqual(pair["overlap_area_normalized"], .5)
        self.assertEqual(len(patch_info["interior_vertex_candidates"]), zones[0]["interior_vertex_count"])
        verify_patch(mesh, mesh, patch_info)
        outside = next(face for face in range(1, len(mesh.faces)) if face not in patch_info["face_ids"])
        with self.assertRaisesRegex(ValueError, "outside"):
            verify_patch(mesh, Mesh(mesh.points, np.delete(mesh.faces, outside, axis=0)), patch_info)

    def test_inconsistent_flip_cycle_has_a_local_witness(self):
        incidence = {
            (0, 1): [(0, True), (1, True)],
            (1, 2): [(1, True), (2, False)],
            (0, 2): [(2, True), (0, False)],
        }
        witness, = winding_cycles(incidence)
        self.assertEqual(witness["cycle_length"], 3)
        self.assertEqual(set(witness["cycle_preview"]), {0, 1, 2})
        self.assertIn(tuple(witness["edge"]), incidence)
        incidence[(0, 2)] = [(2, True), (0, True)]
        self.assertEqual(winding_cycles(incidence), [])

    def test_planner_uses_advertised_zone_and_corrects_a_repeated_request(self):
        model = ChatPlanner(PlannerConfig("http://localhost:1/v1", "test", "key"))
        context = {"inspection_available": ["intersection"], "intersection_zone_ids": ["Z7"]}
        with patch.object(model, "complete", return_value={"inspect": {"zone_id": "Z7"}}):
            request = model.make_plan([], context)[3]
            self.assertEqual(request.zone_id, "Z7")
            with self.assertRaisesRegex(PlannerError, "evidence is already supplied"):
                model.make_plan([], {**context, "observed_requests": [request.cache_key()]})
            with self.assertRaisesRegex(PlannerError, "available zone ID"):
                model.make_plan([], {**context, "intersection_zone_ids": []})

    def test_requiring_source_tools_stops_before_running_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "empty.toml"
            config.touch()
            with (patch("mesh_repair.ChatPlanner") as planner,
                  redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit) as stopped):
                main([str(root / "mesh.obj"), "--out", str(root / "out.obj"), "--config", str(config),
                      "--require-source-tools"])
            self.assertEqual(stopped.exception.code, 2)
            planner.assert_not_called()
