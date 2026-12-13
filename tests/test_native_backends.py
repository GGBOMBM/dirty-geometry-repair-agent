import asyncio
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_mesh_repair import FACES, POINTS

from agents.executor import ExecutionAgent
from agents.workflow import RepairRun
from geometry.mesh import Mesh, inspect
from mcp_servers.native_backend import DEFAULT_NATIVE_DIR, _only_reindexed, discover_native
from storage.journal import Journal
from storage.snapshots import Snapshots


class NativeBackendTests(unittest.TestCase):
    def test_reindexing_is_not_repair(self):
        mesh = Mesh(POINTS, FACES)
        order = np.array([3, 0, 2, 1])
        shuffled = np.argsort(order)[np.roll(FACES[::-1], 1, axis=1)]
        self.assertTrue(_only_reindexed(mesh, Mesh(POINTS[order], shuffled)))
        self.assertFalse(_only_reindexed(mesh, Mesh(POINTS[order], shuffled[:, ::-1])))

    def check_repair(self, name, mesh):
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 20)
        if name not in backends:
            self.skipTest(f"{name} executable has not been built")
        self.assertLess(inspect(mesh).tier, 2)
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            agent = ExecutionAgent(snapshots, 30)
            result = asyncio.run(agent.execute(name, snapshots.save(mesh)))
            self.assertEqual(result["version"], backends[name].version)
            self.assertEqual(inspect(snapshots.load(result["artifact"])).tier, 2)

    def test_cgal_repairs_triangle_soup(self):
        self.check_repair("cgal_repair_soup",
                          Mesh(POINTS[FACES].reshape(-1, 3), np.arange(12).reshape(-1, 3)))

    def test_cgal_closes_five_edge_hole(self):
        angles = np.arange(5) * 2 * np.pi / 5
        points = np.vstack((np.column_stack((np.cos(angles), np.sin(angles), np.zeros(5))), [0, 0, 1]))
        faces = np.array([[i, (i + 1) % 5, 5] for i in range(5)])
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 20)
        if "cgal_fill_holes" not in backends:
            self.skipTest("CGAL executable has not been built")
        with tempfile.TemporaryDirectory() as directory, sqlite3.connect(":memory:") as db:
            snapshots = Snapshots(Path(directory))
            original = snapshots.save(Mesh(points, faces))
            engine = RepairRun(Journal(db), snapshots, 2, 8, 30, "tetgen")
            winner, _ = asyncio.run(engine.search(original, "five-edge hole"))
            self.assertIsNotNone(winner)
            self.assertEqual(winner.tier, 2)
            self.assertEqual(winner.trace[-1]["name"], "cgal_fill_holes")

    def test_geogram_welds_close_points(self):
        points = POINTS[FACES].copy()
        points += np.arange(4)[:, None, None] * 1e-9
        self.check_repair("geogram_repair", Mesh(points.reshape(-1, 3), np.arange(12).reshape(-1, 3)))

    def test_occt_sews_close_faces(self):
        points = POINTS[FACES].copy()
        points += np.arange(4)[:, None, None] * 1e-8
        self.check_repair("occ_sew_faces", Mesh(points.reshape(-1, 3), np.arange(12).reshape(-1, 3)))
