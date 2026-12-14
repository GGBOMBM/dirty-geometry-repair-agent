"""Vertex-manifold detection: bowties must not pass as a two-manifold surface."""

import unittest

import numpy as np

from geometry.mesh import Mesh, inspect

TETRA = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])


class VertexManifoldTests(unittest.TestCase):
    def test_closed_tetrahedron_is_vertex_manifold_tier_two(self):
        d = inspect(Mesh(np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]), TETRA))
        self.assertEqual((d.nonmanifold_edges, d.nonmanifold_vertices, d.tier), (0, 0, 2))

    def test_two_closed_shells_touching_at_one_vertex_are_not_tier_two(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                           [-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]])
        second = np.array([[0, 4, 5], [0, 5, 6], [0, 6, 4], [4, 6, 5]])
        faces = np.vstack((TETRA, second))
        d = inspect(Mesh(points, faces))
        self.assertEqual((d.open_edges, d.reversed_edges, d.nonmanifold_edges), (0, 0, 0))
        self.assertEqual(d.nonmanifold_vertices, 1)
        self.assertEqual(d.tier, 1)

    def test_open_bowtie_counts_the_shared_vertex(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]])
        d = inspect(Mesh(points, np.array([[0, 1, 2], [0, 3, 4]])))
        self.assertEqual(d.nonmanifold_vertices, 1)

    def test_bowtie_is_reported_in_the_diagnostics_report(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., -1., 0.]])
        report = inspect(Mesh(points, np.array([[0, 1, 2], [0, 3, 4]]))).report()
        self.assertEqual(report["nonmanifold_vertices"], 1)


if __name__ == "__main__":
    unittest.main()
