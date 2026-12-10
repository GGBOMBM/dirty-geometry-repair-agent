import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import meshio
import numpy as np

from mesh_repair.engine import Journal, RepairRun, run_tetgen
from mesh_repair.geometry import Mesh, Snapshots, inspect
from mesh_repair.tools import manifold_union_components


POINTS = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


class GeometryTests(unittest.TestCase):
    def test_tiers_and_intersections(self):
        self.assertEqual(inspect(Mesh(POINTS, FACES)).tier, 2)
        self.assertEqual(inspect(Mesh(POINTS, FACES[:-1])).open_edges, 3)
        flipped = FACES.copy()
        flipped[0] = flipped[0, ::-1]
        self.assertEqual(inspect(Mesh(POINTS, flipped)).reversed_edges, 3)
        points = np.vstack((POINTS, [[0, -1, 0], [0, 0, -1]]))
        faces = np.vstack((FACES, np.array([0, 1, 4, 5])[FACES]))
        edge_touching = inspect(Mesh(points, faces))
        self.assertEqual(edge_touching.nonmanifold_edges, 1)
        self.assertEqual(edge_touching.tier, 1)
        crossing = Mesh(np.vstack((POINTS, POINTS + 0.2)), np.vstack((FACES, FACES + 4)))
        self.assertGreater(inspect(crossing).self_intersections, 0)
        self.assertEqual(inspect(crossing).tier, 0)

    def test_coplanar_overlap_with_shared_vertex(self):
        points = np.array([[0., 0, 0], [3., 0, 0], [0., 3, 0], [1., 0.3, 0], [0.3, 1., 0]])
        self.assertEqual(inspect(Mesh(points, np.array([[0, 1, 2], [0, 3, 4]]))).self_intersections, 1)

    def test_manifold_union_removes_component_intersections(self):
        crossing = Mesh(np.vstack((POINTS, POINTS + 0.2)), np.vstack((FACES, FACES + 4)))
        self.assertEqual(inspect(manifold_union_components(crossing)).tier, 2)

    def test_missing_tetgen_does_not_pass_tier_three(self):
        result = run_tetgen(Mesh(POINTS, FACES), "missing-tetgen-acceptance-test", 1)
        self.assertEqual(result["status"], "unavailable")


class WorkflowTests(unittest.TestCase):
    def test_real_mcp_and_case_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            input_mesh = base / "input.ply"
            meshio.write(input_mesh, meshio.Mesh(POINTS, [("triangle", FACES[:-1])]))
            command = [sys.executable, "-m", "mesh_repair", str(input_mesh), "--store", str(base / "audit")]
            for name in ("first", "second"):
                output = base / f"{name}.ply"
                run = subprocess.run([*command, "--out", str(output)], capture_output=True,
                                     text=True, timeout=80)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue(output.is_file())
                self.assertIn('"achieved_tier": 2', run.stdout)
            self.assertNotIn('"replayed_case": null', run.stdout)
            with closing(sqlite3.connect(base / "audit" / "repair.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM cases").fetchone()[0], 2)

    def test_failed_child_returns_to_ancestor(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            root = snapshots.save(Mesh(POINTS, FACES[:-2]))
            partial = snapshots.save(Mesh(POINTS, FACES[:-1]))
            done = snapshots.save(Mesh(POINTS, FACES))
            with closing(sqlite3.connect(":memory:")) as db:
                engine = RepairRun(Journal(db), snapshots, 2, 8, 2, "tetgen")
                engine.planner.actions = lambda d: ["cleanup", "orient"] if d.faces == 2 else ["orient", "fill_small_holes"]

                async def execute(action, artifact):
                    outputs = {(root, "cleanup"): partial, (root, "orient"): root,
                               (partial, "fill_small_holes"): done}
                    if (artifact, action) not in outputs:
                        raise ValueError("forced failure")
                    return {"artifact": outputs[artifact, action], "version": engine.versions[action]}

                engine.executor.execute = execute
                winner, _ = asyncio.run(engine.search(root, "test"))
                self.assertEqual(winner.artifact, done)
                failed = db.execute("SELECT parent FROM nodes WHERE status='failed'").fetchone()[0]
                parent = db.execute("SELECT parent FROM nodes WHERE id=?", (winner.id,)).fetchone()[0]
                self.assertEqual(parent, failed)


if __name__ == "__main__":
    unittest.main()
