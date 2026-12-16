"""What a self-intersection region tells the planner about the contact itself."""

import unittest

import numpy as np

from geometry.localize import intersection_geometry, localize
from geometry.mesh import Mesh, inspect

# A lies in z = 0.5; B stands vertically through it. Both fit in the unit cube, so
# Mesh.normalized() is the identity and the expected numbers are easy to read.
PLANE_A = np.array([[0., 0, .5], [1., 0, .5], [0., 1, .5]])
CROSSING_B = np.array([[.2, .2, 0.], [.2, .2, 1.], [.7, .1, .5]])


class IntersectionSegmentTests(unittest.TestCase):
    def test_a_crossing_pair_yields_its_segment_and_side_offsets(self):
        points = np.vstack((PLANE_A, CROSSING_B))
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        kind, segment = intersection_geometry(points, faces[0], faces[1])
        self.assertEqual(kind, "crossing")
        start, end, a_offsets, b_offsets = segment
        expected = np.array([[.2, .2, .5], [.7, .1, .5]])
        np.testing.assert_allclose(np.sort([start, end], axis=0), np.sort(expected, axis=0), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(end - start)), 0.5099, places=3)
        np.testing.assert_allclose(a_offsets, [-.23534, -.03922, .74524], atol=1e-5)
        np.testing.assert_allclose(b_offsets, [-.5, .5, 0.0], atol=1e-12)

    def test_coplanar_triangles_have_no_segment(self):
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0],
                           [.2, .2, 0], [.7, .1, 0], [.2, .7, 0]])
        faces = np.array([[0, 1, 2], [3, 4, 5]])
        self.assertEqual(intersection_geometry(points, faces[0], faces[1]), ("coplanar", None))

    def test_a_disjoint_pair_is_not_classified_as_coplanar_overlap(self):
        points = np.vstack((PLANE_A, PLANE_A + [0., 0., 1.]))
        kind, segment = intersection_geometry(points, [0, 1, 2], [3, 4, 5])
        self.assertEqual((kind, segment), ("unresolved", None))


class LocalizedIntersectionTests(unittest.TestCase):
    def regions(self, mesh):
        pairs = []
        diagnostics = inspect(mesh, intersection_pairs=pairs)
        self.assertGreater(diagnostics.self_intersections, 0)
        analysis = localize(mesh, pairs, diagnostics.self_intersections)
        return [region for region in analysis["regions"] if region["kind"] == "intersection"]

    def test_a_blocked_crossing_is_labelled_a_crossing_and_located(self):
        mesh = Mesh(np.vstack((PLANE_A, CROSSING_B)), np.array([[0, 1, 2], [3, 4, 5]]))
        region, = self.regions(mesh)
        self.assertEqual(region["intersection_kind"], "crossing")
        self.assertEqual(region["shared_vertex_ids"], [])
        self.assertEqual(region["a_vertex_ids"], [0, 1, 2])
        self.assertEqual(region["b_vertex_ids"], [3, 4, 5])
        self.assertAlmostEqual(region["segment_length_normalized"], 0.5099, places=3)
        self.assertEqual(len(region["segment_normalized"]), 2)
        self.assertEqual(len(region["a_vertices_to_b_plane"]), 3)
        pair = region["nearest_vertex_pair"]
        self.assertIn(pair["a_vertex"], (0, 1, 2))
        self.assertIn(pair["b_vertex"], (3, 4, 5))
        self.assertGreater(pair["distance_normalized"], 0)
        self.assertEqual(len(pair["a_position_normalized"]), 3)

    def test_a_vertex_contact_is_a_point_not_a_crossing(self):
        """The two faces only meet at a duplicated vertex, so cutting is not the fix."""
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0],
                           [0., 0, 0], [1., 0, 1], [0., 1, 1]])
        mesh = Mesh(points, np.array([[0, 1, 2], [3, 4, 5]]))
        region, = self.regions(mesh)
        self.assertEqual(region["intersection_kind"], "point")
        self.assertLess(region["segment_length_normalized"], 1e-6)
        self.assertEqual(region["shared_vertex_ids"], [])
        pair = region["nearest_vertex_pair"]
        self.assertEqual(pair["distance_normalized"], 0.0)
        self.assertEqual((pair["a_vertex"], pair["b_vertex"]), (0, 3))
        np.testing.assert_allclose(pair["a_position_normalized"], pair["b_position_normalized"])

    def test_coplanar_overlap_is_labelled_coplanar(self):
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0],
                           [0., 0, 0], [1., 0, 0], [0., 1, 0]])
        mesh = Mesh(points, np.array([[0, 1, 2], [3, 4, 5]]))
        region, = self.regions(mesh)
        self.assertEqual(region["intersection_kind"], "coplanar")
        self.assertTrue(region["exact_coincidence"])
        self.assertNotIn("segment_normalized", region)

    def test_preview_identifies_a_crossing_after_the_region_limit(self):
        mesh = Mesh(np.vstack((PLANE_A, CROSSING_B)), np.array([[0, 1, 2], [3, 4, 5]]))
        analysis = localize(mesh, [(0, 1)], 1, limit=1)
        self.assertEqual(analysis["regions"][0]["kind"], "boundary")
        group, = analysis["intersection_groups"]
        self.assertEqual(group["face_ids"], [0, 1])
        self.assertEqual(group["kinds"], {"crossing": 1})
        observed = localize(mesh, [(0, 1)], 1, region_ids=(group["region_id"],))
        self.assertEqual(observed["regions"][0]["face_ids"], [0, 1])


if __name__ == "__main__":
    unittest.main()
