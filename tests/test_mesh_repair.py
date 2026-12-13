import asyncio
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import meshio
import numpy as np

from agents.diagnosis import analyze_causes
from agents.workflow import RepairRun
from geometry.localize import MAX_CGAL_HOLE_EDGES, is_cgal_hole, is_small_hole, localize
from geometry.mesh import Mesh, inspect
from geometry.tetgen import run_tetgen
from mcp_servers.tools import fill_small_holes, manifold_union_components
from storage.journal import Journal
from storage.snapshots import Snapshots

POINTS = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


class GeometryTests(unittest.TestCase):
    def test_localizes_self_intersections_by_shell(self):
        points = np.array([[0., 0, 0], [3., 0, 0], [0., 3, 0], [1., .3, 0]])
        mesh = Mesh(points, np.array([[0, 1, 2], [1, 0, 3]]))
        pairs = []
        d = inspect(mesh, intersection_pairs=pairs)
        evidence = analyze_causes(localize(mesh, pairs, d.self_intersections))
        self.assertEqual((evidence["face_components"], evidence["same_component_pairs"],
                          evidence["cross_component_pairs"]), (1, 1, 0))
        self.assertIn("same_component_self_intersection", [x["cause"] for x in evidence["findings"]])

    def test_coincident_boundary_is_classified_as_seam_and_not_filled(self):
        mesh = Mesh(np.vstack((POINTS[:3], POINTS[:3])), np.array([[0, 1, 2], [3, 5, 4]]))
        pairs = []
        diagnostics = inspect(mesh, intersection_pairs=pairs)
        report = analyze_causes(localize(mesh, pairs, diagnostics.self_intersections))
        self.assertEqual(report["fillable_boundary_count"], 0)
        self.assertEqual(pairs, [(0, 1)])
        self.assertEqual([item["cause"] for item in report["findings"]],
                         ["unwelded_seam", "unwelded_seam", "coincident_triangles"])
        np.testing.assert_array_equal(fill_small_holes(mesh).faces, mesh.faces)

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

    def test_hole_eligibility_is_not_capped_at_64_edges(self):
        """PMP::triangulate_hole handles large loops; only an absurd fill is refused."""
        loop = {"consistent_winding": True, "vertex_count": 128, "coincident_boundary_edges": 0}
        self.assertTrue(is_cgal_hole(loop))
        self.assertFalse(is_cgal_hole({**loop, "vertex_count": MAX_CGAL_HOLE_EDGES + 1}))
        self.assertFalse(is_cgal_hole({**loop, "coincident_boundary_edges": 1}))
        self.assertFalse(is_cgal_hole({**loop, "consistent_winding": False}))
        # Small loops stay with the cheap in-process filler.
        self.assertTrue(is_small_hole({**loop, "vertex_count": 3}))
        self.assertFalse(is_small_hole(loop))


class WorkflowTests(unittest.TestCase):
    def test_planner_aligns_t_junction_and_logs_evidence(self):
        points = np.vstack((POINTS, [0.37, 0, 1e-6]))
        faces = np.vstack((FACES[1:], [[1, 4, 2], [4, 0, 2]]))
        self.assertEqual(inspect(Mesh(points, faces)).open_edges, 3)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = base / "config.toml"
            config.touch()
            original, output = base / "input.ply", base / "output.ply"
            meshio.write(original, meshio.Mesh(points, [("triangle", faces)]))
            run = subprocess.run(
                [sys.executable, "-m", "mesh_repair", str(original), "--out", str(output),
                 "--store", str(base / "audit"), "--log-dir", str(base / "logs"), "--config", str(config),
                 "--native-dir", str(base / "no-native")], capture_output=True, text=True, timeout=80,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads(run.stdout)
            self.assertEqual(Path(report['run_log']).parent, base / 'logs' / 'runs')
            self.assertEqual(Path(report['journal']), base / 'audit' / 'repair.sqlite3')
            self.assertEqual(Path(report['worker_log']).parent, base / 'logs' / 'workers')
            self.assertTrue(Path(report['worker_log']).is_file())
            self.assertEqual(report["achieved_tier"], 2)
            self.assertEqual(report["tool_calls"], 1)
            self.assertTrue(report["native_tools_missing"])
            self.assertTrue(any("No native repair worker" in item for item in report["warnings"]))
            np.testing.assert_array_equal(meshio.read(output).points, points)
            log = json.loads(Path(report["run_log"]).read_text(encoding="utf-8"))
            self.assertEqual(log["plans"][0]["actions"][0], "align_t_junction_seams")
            self.assertEqual(log["analyses"][0]["report"]["seam_split_count"], 1)
            self.assertIn("tool_ms", log["nodes"][1]["report"])

    def test_missing_rag_weights_are_reported_before_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = base / "config.toml"
            # Relative model paths resolve against the config file, so this cannot be found.
            config.write_text('[rag]\nenabled = true\nmodel_path = "absent-model"\n', encoding="utf-8")
            source, output = base / "input.ply", base / "output.ply"
            meshio.write(source, meshio.Mesh(POINTS, [("triangle", FACES[:-1])]))
            run = subprocess.run(
                [sys.executable, "-m", "mesh_repair", str(source), "--out", str(output),
                 "--store", str(base / "audit"), "--log-dir", str(base / "logs"),
                 "--config", str(config), "--native-dir", str(base / "no-native")],
                capture_output=True, text=True, timeout=80,
            )
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            report = json.loads(run.stdout)
            self.assertTrue(report["rag_weights_missing"])
            self.assertTrue(any("BGE-M3" in item for item in report["warnings"]))
            # The run still completes, degrading to geometry-only retrieval, and the
            # report says so both up front and with the encoding error.
            self.assertEqual(report["status"], "accepted")
            self.assertEqual(report["rag"]["status"], "fallback")
            self.assertIn("absent-model", report["rag"]["error"])

    def test_real_mcp_and_case_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            input_mesh = base / "input.ply"
            config = base / "config.toml"
            config.touch()
            meshio.write(input_mesh, meshio.Mesh(POINTS, [("triangle", FACES[:-1])]))
            command = [sys.executable, "-m", "mesh_repair", str(input_mesh),
                       "--store", str(base / "audit"), "--log-dir", str(base / "logs"), "--config", str(config),
                       "--native-dir", str(base / "no-native")]
            for name in ("first", "second"):
                output = base / f"{name}.ply"
                run = subprocess.run([*command, "--out", str(output)], capture_output=True,
                                     text=True, timeout=80)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue(output.is_file())
                self.assertIn('"achieved_tier": 2', run.stdout)
            self.assertNotIn('"replayed_case": null', run.stdout)
            second = json.loads(run.stdout)
            self.assertEqual(second['case_admission']['status'], 'similar_case_skipped')
            self.assertEqual(second['case_admission']['representative_run_id'], second['replayed_case'])
            with closing(sqlite3.connect(base / "audit" / "repair.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM cases").fetchone()[0], 1)
                self.assertEqual(db.execute("SELECT count(*) FROM runs WHERE status='accepted'").fetchone()[0], 2)

    def test_failed_child_returns_to_ancestor(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            root = snapshots.save(Mesh(POINTS, FACES[:-2]))
            partial = snapshots.save(Mesh(POINTS, FACES[:-1]))
            done = snapshots.save(Mesh(POINTS, FACES))
            with closing(sqlite3.connect(":memory:")) as db:
                engine = RepairRun(Journal(db), snapshots, 2, 8, 2, "tetgen",
                                   native_dir=Path(directory) / "no-native")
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
