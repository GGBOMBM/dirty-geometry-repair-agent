"""Face-level diff evidence for rejected visual reviews."""

import unittest

import numpy as np

from geometry.diff import changed_face_regions
from geometry.mesh import Mesh


class ChangedFaceTests(unittest.TestCase):
    def test_added_and_removed_patch_are_reported_with_face_ids(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.2, 0.2, 0], [0.8, 0.2, 0],
                           [0.8, 0.8, 0], [0.2, 0.8, 0]], float)
        big = np.array([[0, 2, 1], [0, 3, 2]])
        small = np.array([[4, 5, 6], [4, 6, 7]])
        before = Mesh(points, big)
        after = Mesh(points, np.vstack((big, small)))
        diff = changed_face_regions(before, after)
        self.assertEqual(diff["face_counts"]["added"], 2)
        self.assertEqual(diff["face_counts"]["removed"], 0)
        self.assertEqual(len(diff["added_regions"]), 1)
        self.assertEqual(diff["added_regions"][0]["face_count"], 2)
        self.assertEqual(diff["added_regions"][0]["face_ids"], [2, 3])
        self.assertEqual(diff["removed_regions"], [])
        reverse = changed_face_regions(after, before)
        self.assertEqual(reverse["face_counts"]["removed"], 2)
        self.assertEqual(reverse["removed_regions"][0]["face_ids"], [2, 3])

    def test_shifted_coordinates_are_all_changed(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        faces = np.array([[0, 1, 2]])
        diff = changed_face_regions(Mesh(points, faces), Mesh(points + 0.5, faces))
        self.assertEqual(diff["face_counts"]["added"], 1)
        self.assertEqual(diff["face_counts"]["removed"], 1)


if __name__ == "__main__":
    unittest.main()
