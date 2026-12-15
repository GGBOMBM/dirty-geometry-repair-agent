"""Resuming a stopped run from its best saved snapshot."""

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from geometry.mesh import Mesh, inspect
from mesh_repair import main
from storage.journal import Journal
from storage.snapshots import Snapshots

TETRA_POINTS = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
TETRA_FACES = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])


class JournalResumeHelpersTests(unittest.TestCase):
    def test_best_node_prefers_the_highest_tier_and_skips_exported_paths(self):
        with closing(sqlite3.connect(":memory:")) as db:
            journal = Journal(db)
            good = inspect(Mesh(TETRA_POINTS, TETRA_FACES)).report()
            open_mesh = inspect(Mesh(TETRA_POINTS, TETRA_FACES[:-1])).report()
            journal.node("run-1", None, "a", None, "input", {"geometry": open_mesh, "tier": 0})
            journal.node("run-1", 1, "b", "cleanup", "candidate", {"geometry": good, "tier": 2})
            journal.node("run-1", 2, "exported.obj", "export", "accepted", {"geometry": good, "tier": 2})
            self.assertEqual(journal.best_node("run-1"), (2, "b"))

    def test_best_node_is_none_without_snapshots(self):
        with closing(sqlite3.connect(":memory:")) as db:
            self.assertIsNone(Journal(db).best_node("missing"))

    def test_trace_for_walks_the_parent_chain(self):
        with closing(sqlite3.connect(":memory:")) as db:
            journal = Journal(db)
            root = journal.node("run-1", None, "a", None, "input", {"geometry": {}})
            second = journal.node("run-1", root, "b", "cleanup", "candidate",
                                  {"geometry": {}, "tool_version": "v1"})
            third = journal.node("run-1", second, "c", "orient", "candidate",
                                 {"geometry": {}, "tool_version": "v2"})
            self.assertEqual(journal.trace_for("run-1", third),
                             [{"name": "cleanup", "version": "v1"}, {"name": "orient", "version": "v2"}])


class CliResumeTests(unittest.TestCase):
    def test_resume_rejects_cumulative_drift_and_can_restore_a_sibling(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            store = base / "store"
            snapshots = Snapshots(store / "objects")
            original = Mesh(TETRA_POINTS, TETRA_FACES[:-1])
            faithful = Mesh(TETRA_POINTS, TETRA_FACES)
            drifted = Mesh(TETRA_POINTS + 2, TETRA_FACES)
            reference = snapshots.save(original)
            with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                journal = Journal(db)
                db.execute("INSERT INTO runs (id, source, target, status) VALUES (?,?,?,?)",
                           ("old", "input.obj", 2, "needs_review"))
                root = journal.node("old", None, reference, None, "candidate",
                                    {"geometry": inspect(original).report()})
                shifted = journal.node("old", root, snapshots.save(drifted), "cleanup", "candidate",
                                       {"geometry": inspect(drifted).report()})
                sibling = journal.node("old", root, snapshots.save(faithful), "fill_small_holes", "candidate",
                                       {"geometry": inspect(faithful).report()})
            config = base / "empty.toml"
            config.write_text("", encoding="utf-8")
            options = ["--store", str(store), "--config", str(config), "--log-dir", str(base / "logs"),
                       "--native-dir", str(base / "native"), "--budget", "1"]
            rejected = base / "shifted.obj"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--from-node", str(shifted), "--out", str(rejected), *options]), 2)
            self.assertFalse(rejected.exists())
            output = base / "restored.obj"
            with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--resume", "old", "--out", str(output), *options]), 0)
            summary = json.loads(stdout.getvalue())
            self.assertEqual(summary["tool_calls"], 0)
            self.assertTrue(output.is_file())
            with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                report = db.execute("SELECT report FROM nodes WHERE id=?", (summary["winner_node"],)).fetchone()[0]
                self.assertEqual(json.loads(report)["restored_from"], ["old", sibling])
                self.assertEqual(Journal(db).original_artifact(summary["run_id"]), reference)

    def test_resume_continues_from_the_best_saved_node(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            store = base / "store"
            snapshots = Snapshots(store / "objects")
            mesh = Mesh(TETRA_POINTS, TETRA_FACES)
            artifact = snapshots.save(mesh)
            diagnostics = inspect(mesh)
            opened = inspect(Mesh(TETRA_POINTS, TETRA_FACES[:-1]))
            with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                journal = Journal(db)
                db.execute("INSERT INTO runs (id, source, target, status) VALUES (?,?,?,?)",
                           ("old-run", "old.stl", 2, "needs_review"))
                root_id = journal.node("old-run", None, artifact, None, "input",
                                       {"geometry": opened.report(), "tier": 0})
                node_id = journal.node("old-run", root_id, artifact, "cleanup", "candidate",
                                       {"geometry": diagnostics.report(), "tier": 2,
                                        "tool_version": "1:cleanup:test"})
            config = base / "empty.toml"
            config.write_text('[repair_agent]\nbase_url = ""\nmodel = ""\napi_key = ""\n', encoding="utf-8")
            out = base / "repaired.obj"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["--resume", "old-run", "--out", str(out), "--store", str(store),
                             "--log-dir", str(base / "logs"), "--config", str(config)])
            self.assertEqual(code, 0, stderr.getvalue()[-500:])
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["status"], "accepted")
            self.assertEqual(result["resumed_from"], {"run_id": "old-run", "node_id": node_id})
            self.assertEqual(result["source"], "resume:old-run")
            self.assertIsNotNone(result["winner_node"])
            self.assertTrue(out.is_file())
            with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
                row = db.execute("SELECT source_run, source_node FROM runs WHERE id=?",
                                 (result["run_id"],)).fetchone()
            self.assertEqual(row, ("old-run", node_id))


if __name__ == "__main__":
    unittest.main()
