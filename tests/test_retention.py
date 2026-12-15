"""Retention of the content-addressed snapshot store."""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from geometry.mesh import Mesh
from storage.journal import Journal
from storage.retention import apply_prune, discover_stores, main, plan_prune, run_recency
from storage.snapshots import Snapshots


def tetrahedron(offset=0.0, faces=4):
    points = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]]) + offset
    all_faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    return Mesh(points, all_faces[:faces])


class StoreFixture(unittest.TestCase):
    """A snapshot store plus an in-memory audit database holding named runs."""

    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.base = Path(self._directory.name)
        self.snapshots = Snapshots(self.base / "objects")
        self.db = sqlite3.connect(":memory:")
        self.journal = Journal(self.db)

    def tearDown(self):
        self.db.close()
        self._directory.cleanup()

    def add_run(self, name, mesh, status="accepted", started_at=None):
        self.db.execute("INSERT INTO runs (id,source,target,status,started_at) VALUES (?,?,?,?,?)",
                        (name, "src", 2, status, started_at))
        artifact = self.snapshots.save(mesh)
        self.journal.node(name, None, artifact, None, "input", {})
        return artifact

    def stored(self):
        return {path.name[:64] for path in (self.base / "objects").glob("*.npz")}


class RetentionTests(StoreFixture):
    def test_kept_continuation_protects_its_original_input(self):
        original = self.add_run("original", tetrahedron(0.0))
        self.add_run("unrelated", tetrahedron(1.0))
        revised = self.add_run("continuation", tetrahedron(2.0))
        self.db.execute("UPDATE runs SET source_run='original' WHERE id='continuation'")
        apply_prune(plan_prune(self.db, self.base / "objects", keep_runs=1), self.base / "objects")
        self.assertEqual(self.stored(), {original, revised})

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

    def test_a_missing_window_is_rejected(self):
        with self.assertRaises(ValueError):
            plan_prune(self.db, self.base / "objects")


class AgeWindowTests(StoreFixture):
    """``--keep-days`` protects by wall-clock age and never guesses at an unknown age."""

    NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)

    def aged(self, run, days, offset):
        self.add_run(run, tetrahedron(offset),
                     started_at=(self.NOW - timedelta(days=days)).isoformat())

    def test_recent_runs_survive_and_old_runs_do_not(self):
        self.aged("old", 40, 0.0)
        self.aged("recent", 1, 1.0)
        report = plan_prune(self.db, self.base / "objects", keep_days=30, now=self.NOW)
        self.assertEqual(report["runs_kept"], ["recent"])
        self.assertEqual(report["runs_losing_snapshots"], ["old"])
        self.assertEqual(report["delete_files"], 1)

    def test_a_run_without_a_timestamp_is_kept(self):
        self.aged("old", 40, 0.0)
        self.add_run("undated", tetrahedron(9.0))
        report = plan_prune(self.db, self.base / "objects", keep_days=30, now=self.NOW)
        self.assertEqual(report["undated_runs"], 1)
        self.assertIn("undated", report["runs_kept"])
        self.assertEqual(report["delete_files"], 1)

    def test_a_naive_timestamp_is_read_as_utc(self):
        self.add_run("naive", tetrahedron(0.0),
                     started_at=(self.NOW - timedelta(days=2)).replace(tzinfo=None).isoformat())
        report = plan_prune(self.db, self.base / "objects", keep_days=30, now=self.NOW)
        self.assertEqual(report["delete_files"], 0)
        self.assertEqual(report["runs_kept"], ["naive"])


class UnauditedStoreTests(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.base = Path(self._directory.name)
        self.objects = self.base / "objects"
        self.snapshots = Snapshots(self.objects)

    def tearDown(self):
        self._directory.cleanup()

    def test_a_store_without_an_audit_database_is_refused_by_default(self):
        artifact = self.snapshots.save(tetrahedron())
        report = plan_prune(None, self.objects, keep_runs=1)
        self.assertEqual(report["status"], "no_runs")
        self.assertEqual(report["delete_files"], 0)
        self.assertTrue((self.objects / f"{artifact}.npz").is_file())

    def test_an_explicit_opt_in_prunes_an_unaudited_store(self):
        self.snapshots.save(tetrahedron())
        report = plan_prune(None, self.objects, keep_days=1, allow_unaudited=True)
        self.assertEqual(report["status"], "unaudited")
        self.assertEqual(report["delete_files"], 1)
        apply_prune(report, self.objects)
        self.assertEqual(list(self.objects.glob("*.npz")), [])


class StoreScanTests(unittest.TestCase):
    def test_scan_finds_stores_and_prunes_each_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("alpha", "beta"):
                store = root / name
                snapshots = Snapshots(store / "objects")
                with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                    journal = Journal(db)
                    for index, run in enumerate(("old", "newest")):
                        db.execute("INSERT INTO runs (id,source,target,status) VALUES (?,?,?,?)",
                                   (run, "src", 2, "accepted"))
                        journal.node(run, None, snapshots.save(tetrahedron(float(index))), None, "input", {})
                    db.commit()
            (root / "not-a-store").mkdir()
            found = [path.name for path in discover_stores(root)]
            self.assertEqual(sorted(found), ["alpha", "beta"])

            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main(["--scan", str(root), "--keep-runs", "1", "--apply"])
            self.assertEqual(code, 0)
            summary = json.loads(buffer.getvalue())
            self.assertEqual(summary["mode"], "scan")
            self.assertEqual(summary["stores_found"], 2)
            self.assertEqual(summary["stores_with_deletions"], 2)
            self.assertEqual(summary["files_deleted"], 2)
            for name in ("alpha", "beta"):
                self.assertEqual(len(list((root / name / "objects").glob("*.npz"))), 1)


class RetentionCliTests(unittest.TestCase):
    def test_cli_resolves_the_store_layout_and_applies(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            snapshots = Snapshots(store / "objects")
            with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                journal = Journal(db)
                for index, name in enumerate(("old", "newest")):
                    db.execute("INSERT INTO runs (id,source,target,status) VALUES (?,?,?,?)",
                               (name, "src", 2, "accepted"))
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
