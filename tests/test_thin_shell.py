"""Thin-shell evidence: opposite-normal parallel layers one thickness apart."""

import unittest

import numpy as np

from geometry.mesh import Mesh
from geometry.thin_shell import thin_shell_evidence


class ThinShellEvidenceTests(unittest.TestCase):
    def test_two_parallel_layers_are_paired_at_their_thickness(self):
        h = 0.02
        points = np.array([[0, 0, h / 2], [10, 0, h / 2], [10, 10, h / 2], [0, 10, h / 2],
                           [0, 0, -h / 2], [10, 0, -h / 2], [10, 10, -h / 2], [0, 10, -h / 2]], float)
        faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]])
        evidence = thin_shell_evidence(Mesh(points, faces))
        self.assertEqual(evidence["paired_face_count"], 4)
        self.assertAlmostEqual(evidence["paired_face_fraction"], 1.0)
        self.assertAlmostEqual(evidence["median_thickness"], h, places=6)
        self.assertEqual(evidence["sharp_paired_edge_count"], 0)

    def test_single_sheet_without_a_partner_reports_no_pairs(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        faces = np.array([[0, 2, 1], [0, 3, 2]])
        evidence = thin_shell_evidence(Mesh(points, faces))
        self.assertEqual(evidence["paired_face_count"], 0)
        self.assertEqual(evidence["rim_loop_candidates"], [])


if __name__ == "__main__":
    unittest.main()
