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

    def test_cgal_duplicates_nonmanifold_edges(self):
        """Three faces glued along one edge must become separate manifold sheets."""
        points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0], [0., 0, 1]])
        mesh = Mesh(points, np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]]))
        self.assertGreater(inspect(mesh).nonmanifold_edges, 0)
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 60)
        if "cgal_duplicate_nonmanifold" not in backends:
            self.skipTest("CGAL executable has not been built")
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            agent = ExecutionAgent(snapshots, 60)
            result = asyncio.run(agent.execute("cgal_duplicate_nonmanifold", snapshots.save(mesh)))
            fixed = snapshots.load(result["artifact"])
        self.assertEqual(inspect(fixed).nonmanifold_edges, 0)

    def test_cgal_self_intersection_action_never_worsens(self):
        """Guards the plumbing and the no-worse property, not a full repair.

        How much CGAL clears depends on the geometry: on Thingi10K it took one folded
        shell from 63 self-intersections to 0 but left 29 of 124 on another, and it
        leaves a tangled cube untouched. A full-repair assertion here would encode a
        behaviour the library does not guarantee.
        """
        vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                             [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
        faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                          [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        tangled = vertices.copy()
        tangled[0] = [1.5, 0.5, 0.5]
        mesh = Mesh(tangled, faces)
        before = inspect(mesh).self_intersections
        self.assertGreater(before, 0)
        backends = discover_native(DEFAULT_NATIVE_DIR, None, 120)
        if "cgal_remove_self_intersections" not in backends:
            self.skipTest("CGAL executable has not been built")
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            agent = ExecutionAgent(snapshots, 120)
            result = asyncio.run(agent.execute("cgal_remove_self_intersections", snapshots.save(mesh)))
            fixed = snapshots.load(result["artifact"])
        self.assertLessEqual(inspect(fixed).self_intersections, before)
        self.assertGreater(inspect(fixed).faces, 0)


class NativeRegistryTests(unittest.TestCase):
    def test_every_native_action_has_a_planner_description(self):
        """A worker the planner cannot describe is invisible, so keep the two in step."""
        from agents.planner import TOOL_DESCRIPTIONS
        from mcp_servers.native_backend import NATIVE_ACTIONS
        for action in NATIVE_ACTIONS:
            self.assertIn(action, TOOL_DESCRIPTIONS, action)
