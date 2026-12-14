import sqlite3
import unittest
from contextlib import closing

import numpy as np
from test_mesh_repair import FACES, POINTS

from geometry.mesh import Mesh
from storage.tool_catalog import ToolCatalog, mesh_identity


class ToolCatalogTests(unittest.TestCase):
    def test_mesh_identity_ignores_reindexing_winding_and_unused_points(self):
        mesh = Mesh(POINTS, FACES)
        order = np.array([2, 0, 3, 1])
        reindexed = Mesh(np.vstack((POINTS[order], [[2, 2, 2]])), np.argsort(order)[FACES[::-1, ::-1]])
        self.assertEqual(mesh_identity(mesh), mesh_identity(reindexed))
        self.assertNotEqual(mesh_identity(mesh), mesh_identity(Mesh(POINTS * 2, FACES)))

    def test_release_rejects_used_holdouts_and_rolls_back_to_the_predecessor(self):
        def batch(prefix, pairs, action="ext_second"):
            return [{"mesh_id": f"{prefix}{index}", "baseline": {"accepted": before},
                     "trial": {"accepted": after, "actions": [action]}}
                    for index, (before, after) in enumerate(pairs)]

        with closing(sqlite3.connect(":memory:")) as db:
            catalog = ToolCatalog(db)
            first = catalog.get(catalog.propose(
                {"name": "ext_first", "version": "v1", "extension": {"steps": [{"op": "weld_boundary_vertices"}]}},
                "open seams", "validator", ["seen0"], "run1",
            ))
            second = catalog.get(catalog.propose(
                {"name": "ext_second", "version": "v2", "extension": {"steps": [{"op": "weld_boundary_vertices"}]}},
                "open seams", "validator", ["seen1"], "run2",
            ))
            gain = [(False, True), (True, True), (False, False)]
            regression = [(False, True), (True, False), (True, True)]
            with self.assertRaisesRegex(ValueError, "used to develop"):
                catalog.record_evaluation(first, None, batch("seen", gain), policy={})
            self.assertEqual(catalog.record_evaluation(
                first, None, batch("set-0", gain, "cleanup"), policy={}
            )["decision"], "not_promoted")
            self.assertEqual(catalog.record_evaluation(
                first, None, batch("set-a", gain, "ext_first"), policy={}
            )["decision"], "promoted")
            release, _ = catalog.head(first.family)
            with self.assertRaisesRegex(ValueError, "active tool changed"):
                catalog.record_evaluation(second, None, batch("set-b", regression), policy={})
            self.assertEqual(catalog.record_evaluation(second, release, batch("set-b", regression), policy={})[
                "decision"], "not_promoted")
            with self.assertRaisesRegex(ValueError, "used to develop or evaluate"):
                catalog.record_evaluation(second, release, batch("set-a", gain), policy={})
            self.assertEqual(catalog.record_evaluation(second, release, batch("set-c", gain), policy={})["decision"],
                             "promoted")
            new_release, _ = catalog.head(second.family)
            self.assertEqual(catalog.predecessor(new_release), first)
            rollback = catalog.record_evaluation(second, new_release, batch("set-d", regression), policy={})
            self.assertEqual(rollback["decision"], "rolled_back")
            self.assertEqual(rollback["restored"], first.id)
            self.assertEqual(catalog.active_for("open seams", "validator"), [first])
            self.assertEqual([entry["event"] for entry in catalog.history(second.id)],
                             ["not_promoted", "promoted", "rolled_back"])
