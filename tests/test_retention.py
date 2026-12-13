"""Retention of the content-addressed snapshot store."""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path

import numpy as np

from geometry.mesh import Mesh
from storage.journal import Journal
from storage.retention import apply_prune, main, plan_prune, run_recency
from storage.snapshots import Snapshots


def tetrahedron(offset=0.0, faces=4):
    points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]]) + offset
    all_faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    return Mesh(points, all_faces[:faces])


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.base = Path(self._directory.name)
        self.snapshots = Snapshots(self.base / "objects")
        self.db = sqlite3.connect(":memory:")
        self.journal = Journal(self.db)

    def tearDown(self):
        self.db.close()
        self._directory.cleanup()

    def add_run(self, name, mesh, status="accepted"):
        self.db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                        (name, "src", 2, status, None, None, None))
        artifact = self.snapshots.save(mesh)
        self.journal.node(name, None, artifact, None, "input", {})
        return artifact

    def stored(self):
        return {path.name[:64] for path in (self.base / "objects").glob("*.npz")}

    def test_keeps_the_newest_run_and_drops_older_snapshots(self):
        self.add_run("old", tetrahedron(0.0))
        self.add_run("middle", tetrahedron(1.0))
        newest = self.add_run("newest", tetrahedron(2.0))
        report = plan_prune(self.db, self.base / "objects", keep_runs=1)
        self.assertEqual(report["runs_kept"], ["newest"])
        self.assertEqual(report["delete_files"], 2)
        self.assertEqual(sorted(report["runs_losing_snapshots"]), ["middle", "old"])
        applied = apply_prune(report, self.base / "objects")
        self.assertEqual(applied["deleted_files"], 2)
        self.assertEqual(self.stored(), {newest})

    def test_an_artifact_survives_while_a_kept_run_references_it(self):
        shared = self.add_run("old", tetrahedron(0.0))
        alone = self.add_run("middle", tetrahedron(1.0))
        # Same content in the newest run: content addressing makes it one file.
        self.add_run("newest", tetrahedron(0.0))
        report = plan_prune(self.db, self.base / "objects", keep_runs=1)
        self.assertEqual(report["delete"], [f"{alone}.npz"])
        apply_prune(report, self.base / "objects")
        self.assertEqual(self.stored(), {shared})

    def test_orphan_files_are_removed_first(self):
        newest = self.add_run("newest", tetrahedron(0.0))
        orphan = self.base / "objects" / ("a" * 64 + ".npz")
        orphan.write_bytes(b"orphan")
        report = plan_prune(self.db, self.base / "objects", keep_runs=1)
        self.assertEqual(report["delete"][0], orphan.name)
        apply_prune(report, self.base / "objects")
        self.assertEqual(self.stored(), {newest})

    def test_max_bytes_stops_once_the_store_fits(self):
        for index, name in enumerate(("oldest", "middle", "newest")):
            self.add_run(name, tetrahedron(float(index)))
        size = next((self.base / "objects").glob("*.npz")).stat().st_size
        report = plan_prune(self.db, self.base / "objects", keep_runs=1, max_bytes=2 * size)
        self.assertEqual(report["delete_files"], 1)
        self.assertLessEqual(report["bytes_after"], 2 * size)
        self.assertEqual(report["runs_losing_snapshots"], ["oldest"])

    def test_a_generous_budget_deletes_nothing(self):
        self.add_run("old", tetrahedron(0.0))
        self.add_run("newest", tetrahedron(1.0))
        report = plan_prune(self.db, self.base / "objects", keep_runs=1, max_bytes=1_000_000)
        self.assertEqual(report["delete_files"], 0)

    def test_planning_alone_deletes_nothing(self):
        first = self.add_run("old", tetrahedron(0.0))
        second = self.add_run("newest", tetrahedron(1.0))
        report = plan_prune(self.db, self.base / "objects", keep_runs=1)
        self.assertFalse(report["applied"])
        self.assertEqual(self.stored(), {first, second})

    def test_non_artifact_files_are_left_alone(self):
        self.add_run("old", tetrahedron(0.0))
        self.add_run("newest", tetrahedron(1.0))
        keep = self.base / "objects" / "README.txt"
        keep.write_text("not an artifact", encoding="utf-8")
        report = plan_prune(self.db, self.base / "objects", keep_runs=1)
        self.assertEqual(report["files_total"], 2)
        apply_prune(report, self.base / "objects")
        self.assertTrue(keep.is_file())

    def test_an_empty_audit_never_empties_the_store(self):
        artifact = self.snapshots.save(tetrahedron())
        report = plan_prune(self.db, self.base / "objects", keep_runs=1)
        self.assertEqual(report["status"], "no_runs")
        self.assertEqual(report["delete_files"], 0)
        self.assertEqual(self.stored(), {artifact})

    def test_keep_runs_larger_than_the_history_keeps_everything(self):
        self.add_run("old", tetrahedron(0.0))
        self.add_run("newest", tetrahedron(1.0))
        report = plan_prune(self.db, self.base / "objects", keep_runs=10)
        self.assertEqual(report["delete_files"], 0)

    def test_recency_follows_the_node_counter(self):
        self.add_run("first", tetrahedron(0.0))
        self.add_run("second", tetrahedron(1.0))
        self.assertEqual(run_recency(self.db), ["second", "first"])

    def test_applying_twice_is_harmless(self):
        self.add_run("old", tetrahedron(0.0))
        self.add_run("newest", tetrahedron(1.0))
        report = apply_prune(plan_prune(self.db, self.base / "objects", keep_runs=1), self.base / "objects")
        self.assertEqual(report["deleted_files"], 1)
        again = apply_prune(plan_prune(self.db, self.base / "objects", keep_runs=1), self.base / "objects")
        self.assertEqual(again["deleted_files"], 0)

    def test_rejects_a_zero_window(self):
        with self.assertRaises(ValueError):
            plan_prune(self.db, self.base / "objects", keep_runs=0)


class RetentionCliTests(unittest.TestCase):
    def test_cli_resolves_the_store_layout_and_applies(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            snapshots = Snapshots(store / "objects")
            with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                journal = Journal(db)
                for index, name in enumerate(("old", "newest")):
                    db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                               (name, "src", 2, "accepted", None, None, None))
                    journal.node(name, None, snapshots.save(tetrahedron(float(index))), None, "input", {})
                db.commit()
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main(["--store", str(store), "--keep-runs", "1", "--apply"])
            self.assertEqual(code, 0)
            report = json.loads(buffer.getvalue())
            self.assertTrue(report["applied"])
            self.assertEqual(report["deleted_files"], 1)
            self.assertEqual(report["database"], str((store / "repair.sqlite3").resolve()))
            self.assertEqual(len(list((store / "objects").glob("*.npz"))), 1)


if __name__ == "__main__":
    unittest.main()
