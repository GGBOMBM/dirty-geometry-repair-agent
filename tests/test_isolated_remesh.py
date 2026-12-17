import unittest

import numpy as np

from geometry.mesh import Mesh
from geometry.neighborhood import neighborhood, repair_isolated_patch, verify_patch
from mcp_servers.extensions import IsolatedRecipe, Recipe
from mcp_servers.native_backend import PATCH_ISOLATED, PATCH_REBUILD, NativeTool, patch_protection_counts


class IsolatedRemeshTests(unittest.TestCase):
    def setUp(self):
        self.mesh = Mesh(np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [1., 1, 0]]),
                         np.array([[0, 1, 2], [2, 1, 3]]))

    def test_compact_patch_can_be_retriangulated_without_changing_exterior(self):
        def split(local):
            self.assertEqual(local.faces.shape, (1, 3))
            self.assertEqual(local.points.shape, (3, 3))
            return Mesh(np.vstack((local.points, [.25, .25, 0])),
                        np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]]))

        after = repair_isolated_patch(self.mesh, (0,), split)
        np.testing.assert_array_equal(after.faces[0], self.mesh.faces[1])
        np.testing.assert_array_equal(after.points[:4], self.mesh.points)
        verify_patch(self.mesh, after, neighborhood(self.mesh, [], [0], [], 0))

    def test_fixed_interface_cannot_move(self):
        def move(local):
            points = local.points.copy()
            points[1, 2] = .1
            return Mesh(points, local.faces)

        with self.assertRaisesRegex(ValueError, "fixed interface vertex"):
            repair_isolated_patch(self.mesh, (0,), move)

    def test_source_can_preserve_distinct_coincident_interface_vertices_by_index(self):
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0],
                           [0., 0, 0], [-1., 0, 0], [0., 0, 1], [0., 0, -1]])
        mesh = Mesh(points, np.array([[0, 1, 2], [1, 0, 3], [4, 5, 6], [5, 4, 7]]))

        def split(local):
            return Mesh(np.vstack((local.points, [.25, .25, 0])),
                        np.array([[0, 1, 6], [1, 2, 6], [2, 0, 6], [3, 4, 5]]))

        with self.assertRaisesRegex(ValueError, "coincident vertices"):
            repair_isolated_patch(mesh, (0, 2), split)
        after = repair_isolated_patch(mesh, (0, 2), split, allow_indexed_interface=True)
        np.testing.assert_array_equal(after.faces[:2], mesh.faces[[1, 3]])
        verify_patch(mesh, after, neighborhood(mesh, [], [0, 2], [], 0))

    def test_disconnected_editable_fans_are_reported_before_native_dispatch(self):
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [-1., 0, 0], [0., -1, 0]])
        mesh = Mesh(points, np.array([[0, 1, 2], [0, 3, 4]]))
        patch = neighborhood(mesh, [], [0, 1], [], 0)
        self.assertIn("nonmanifold_vertices", patch["isolated_native_blockers"])

    def test_observed_sharp_edge_keeps_both_incident_faces_outside_compact_input(self):
        points = self.mesh.points.copy()
        points[3] = [0., 0., 1.]
        mesh = Mesh(points, self.mesh.faces)
        patch = neighborhood(mesh, [], [0, 1], [], 0)
        self.assertEqual(patch["frozen_sharp_face_count"], 2)
        self.assertEqual(patch["isolated_face_ids"], [])

    def test_isolated_native_recipe_is_versioned_and_capability_checked(self):
        request = {"steps": [{"op": PATCH_REBUILD}], "isolated_scope": {"face_ids": [0]}}
        worker = NativeTool(PATCH_REBUILD, ("worker",), "test", 30, frozenset({PATCH_ISOLATED}))
        native = {PATCH_REBUILD: (worker, worker.version)}
        recipe = Recipe.parse(request, native)
        self.assertIsInstance(recipe, IsolatedRecipe)
        self.assertEqual(Recipe.parse(recipe.payload(), native).version, recipe.version)
        self.assertNotEqual(Recipe.parse(request | {"isolated_scope": {"face_ids": [1]}}, native).name, recipe.name)
        legacy = NativeTool(PATCH_REBUILD, ("worker",), "legacy", 30)
        with self.assertRaisesRegex(ValueError, "does not support isolated reconstruction"):
            Recipe.parse(request, {PATCH_REBUILD: (legacy, legacy.version)})

    def test_protection_counts_are_kept_separate(self):
        error = "MCP: Local reconstruction violated protection (open_border=0, patch_perimeter=3, "+                "sharp_edge=2, outside_faces=4)"
        self.assertEqual(patch_protection_counts(error),
                         {"open_border": 0, "patch_perimeter": 3, "sharp_edge": 2, "outside_faces": 4})
