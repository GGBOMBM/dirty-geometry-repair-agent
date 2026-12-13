"""Equivalence guards for the vectorized edge primitives.

``edge_groups`` replaced a per-face Python loop that dominated acceptance and
localization. These tests keep the old dict-based formulation as an oracle so a
future change cannot silently alter what the validator counts.
"""

import unittest

import numpy as np

from geometry.localize import boundary_regions
from geometry.mesh import Mesh, degenerate_mask, edge_groups, edges, inspect
from geometry.seams import surface_incidence

POINTS = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1],
                   [1., 1, 0], [1., 1, 1], [2., 0, 0]])
CLOSED = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


def reference_counts(faces):
    """The dict-based counters inspect() used before vectorization."""
    incidence = edges(faces)
    return (sum(len(items) == 1 for items in incidence.values()),
            sum(len(items) == 2 and items[0][1] == items[1][1] for items in incidence.values()),
            sum(len(items) > 2 for items in incidence.values()))


def reference_incidence(faces, points):
    """The dict-based surface_incidence() used before vectorization."""
    degenerate = degenerate_mask(points, faces)
    valid = np.flatnonzero(~degenerate)
    return {edge: [(int(valid[i]), forward) for i, forward in adjacent]
            for edge, adjacent in edges(faces[valid]).items()}


def sampled_meshes():
    flipped = CLOSED.copy()
    flipped[0] = flipped[0, ::-1]
    nonmanifold = np.vstack((CLOSED, [[0, 1, 4]]))
    degenerate = np.vstack((CLOSED, [[0, 0, 1]]))
    return {
        "closed": (POINTS, CLOSED),
        "open": (POINTS, CLOSED[:-1]),
        "flipped": (POINTS, flipped),
        "nonmanifold": (POINTS, nonmanifold),
        "degenerate": (POINTS, degenerate),
        "duplicate": (POINTS, np.vstack((CLOSED, [[0, 2, 1]]))),
    }


class EdgeGroupTests(unittest.TestCase):
    def test_groups_reproduce_the_edge_dict(self):
        for name, (_points, faces) in sampled_meshes().items():
            with self.subTest(mesh=name):
                keys, starts, counts, incident, direction, stride = edge_groups(faces)
                self.assertEqual(int(counts.sum()), 3 * len(faces))
                decoded = {(int(key) // stride, int(key) % stride) for key in keys}
                self.assertEqual(decoded, set(edges(faces)))
                ends = np.r_[starts[1:], len(incident)].tolist()
                rebuilt = {
                    (int(key) // stride, int(key) % stride):
                        list(zip(incident[s:e].tolist(), direction[s:e].tolist(), strict=True))
                    for key, s, e in zip(keys.tolist(), starts.tolist(), ends, strict=True)
                }
                self.assertEqual(rebuilt, edges(faces))

    def test_empty_input_has_no_groups(self):
        keys, starts, counts, _incident, _direction, _stride = edge_groups(np.empty((0, 3), dtype=np.int64))
        self.assertEqual((len(keys), len(starts), len(counts)), (0, 0, 0))


class InspectEquivalenceTests(unittest.TestCase):
    def test_counters_match_the_dict_based_reference(self):
        for name, (points, faces) in sampled_meshes().items():
            with self.subTest(mesh=name):
                mesh = Mesh(points, faces)
                degenerate = degenerate_mask(mesh.normalized(), faces)
                expected = reference_counts(faces[~degenerate])
                diagnostics = inspect(mesh)
                self.assertEqual(
                    (diagnostics.open_edges, diagnostics.reversed_edges, diagnostics.nonmanifold_edges),
                    expected,
                )

    def test_incidence_matches_the_dict_based_reference(self):
        for name, (points, faces) in sampled_meshes().items():
            with self.subTest(mesh=name):
                mesh = Mesh(points, faces)
                self.assertEqual(surface_incidence(faces, mesh.normalized()), reference_incidence(faces, mesh.points))

    def test_boundary_regions_accepts_precomputed_vertex_keys(self):
        points, faces = POINTS, CLOSED[:-1]
        mesh = Mesh(points, faces)
        incidence = surface_incidence(faces, mesh.normalized())
        _, vertex_keys = np.unique(np.asarray(points), axis=0, return_inverse=True)
        self.assertEqual(
            list(boundary_regions(incidence, np.asarray(points))),
            list(boundary_regions(incidence, np.asarray(points), vertex_keys)),
        )


if __name__ == "__main__":
    unittest.main()
