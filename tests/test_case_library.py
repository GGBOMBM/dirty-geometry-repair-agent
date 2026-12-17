"""Merging accepted cases from per-store databases into a shared case library."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from agents.workflow import RepairRun
from geometry.mesh import Diagnostics, inspect
from geometry.synthetic import remove_faces, sphere
from storage.case_library import import_cases, list_cases
from storage.embedding import DIMENSION, RagConfig
from storage.journal import VALIDATOR, Journal, fingerprint
from storage.snapshots import Snapshots


def geometry() -> Diagnostics:
    return Diagnostics(vertices=18, faces=32, degenerate_faces=0, duplicate_faces=0,
                       open_edges=3, reversed_edges=0, nonmanifold_edges=0,
                       self_intersections=0, nonmanifold_vertices=0)


def build_source(path: Path, *, run: str = "merged-run", validator: str = VALIDATOR, diagnosis=None) -> Diagnostics:
    d = geometry()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        journal = Journal(db)
        node = journal.node(run, None, "mesh-artifact", None, "candidate", {"geometry": d.report()})
        journal.analysis(run, node, diagnosis or {"findings": [{"cause": "missing_faces", "confidence": "supported"}]})
        db.execute("INSERT INTO cases VALUES (?,?,?,?,?)",
                   (run, 2, json.dumps(fingerprint(d).tolist()),
                    json.dumps([{"name": "fix", "version": "1"}]), validator))
        db.execute("INSERT INTO case_profiles VALUES (?,?,?,?)", (run, "sig", "traj", "summary"))
        db.execute("INSERT INTO case_embeddings VALUES (?,?,?,?)",
                   (run, "test-model", "summary", np.zeros(DIMENSION, dtype="<f4").tobytes()))
    return d


class FakeSemantic:
    config = RagConfig(Path("unused"), semantic_weight=.35)
    model_id = "test-model"

    def __init__(self):
        self.reranked = self.indexed = self.encoded = 0
        self.matches = []

    def encode(self, texts):
        self.encoded += len(texts)
        return np.ones((len(texts), DIMENSION), dtype="<f4")


class CaseLibraryTests(unittest.TestCase):
    def test_import_copies_case_rows_and_minimal_retrieval_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "store-a"
            d = build_source(source / "repair.sqlite3")
            summary = import_cases(root / "library" / "repair.sqlite3", [source])
            self.assertEqual(summary["imported"], ["merged-run"])
            self.assertEqual((summary["profiles"], summary["nodes"], summary["analyses"], summary["embeddings"]), (1, 1, 1, 1))
            again = import_cases(root / "library" / "repair.sqlite3", [source])
            self.assertEqual(again["imported"], [])
            self.assertEqual(again["existing"], ["merged-run"])

            with closing(sqlite3.connect(root / "library" / "repair.sqlite3")) as db:
                journal = Journal(db)
                found = journal.retrieve(d, 2, {"fix": "1"})
                self.assertEqual([case[1] for case in found], ["merged-run"])
                self.assertEqual(found[0][2], [{"name": "fix", "version": "1"}])
                semantic = FakeSemantic()
                ranked = journal.retrieve(d, 2, {"fix": "1"}, semantic=semantic)
                self.assertEqual([case[1] for case in ranked], ["merged-run"])
                self.assertEqual(semantic.reranked, 1)
                self.assertEqual(list_cases(root / "library")["cases"][0]["run_id"], "merged-run")

    def test_cases_from_an_older_validator_are_not_imported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "store-old"
            build_source(source / "repair.sqlite3", run="old-run", validator="surface-v2-libigl")
            summary = import_cases(root / "library" / "repair.sqlite3", [source])
            self.assertEqual(summary["imported"], [])
            self.assertEqual(summary["other_validator"], 1)
            with closing(sqlite3.connect(root / "library" / "repair.sqlite3")) as db:
                self.assertIsNone(db.execute("SELECT 1 FROM cases WHERE run_id='old-run'").fetchone())

    def test_non_portable_cases_are_available_only_as_advisory_hints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "store-a" / "repair.sqlite3"
            d = geometry()
            source.parent.mkdir(parents=True)
            with closing(sqlite3.connect(source)) as db, db:
                journal = Journal(db)
                trace = [{"name": "cleanup", "version": "1:trimesh:4.12.2"},
                         {"name": "ext_scoped000000000000", "version": "source-v1:abc", "snapshot_scoped": True}]
                db.execute("INSERT INTO cases VALUES (?,?,?,?,?)",
                           ("scoped-run", 2, json.dumps(fingerprint(d).tolist()), json.dumps(trace), VALIDATOR))
            with closing(sqlite3.connect(source)) as db:
                journal = Journal(db)
                self.assertEqual(journal.retrieve(d, 2, {"cleanup": "1:trimesh:4.12.2"}), [])
                found = journal.retrieve(d, 2, {"cleanup": "1:trimesh:4.12.2"}, portable=False)
                self.assertEqual([case[1] for case in found], ["scoped-run"])

    def test_case_hints_mark_snapshot_bound_steps_and_keep_portable_actions(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            root = Path(directory)
            snapshots = Snapshots(root / "objects")
            mesh = remove_faces(sphere(1), [0])
            d = inspect(mesh)
            journal = Journal(db)
            trace = [{"name": "cleanup", "version": "1:trimesh:4.12.2"},
                     {"name": "ext_scoped000000000000", "version": "source-v1:abc", "snapshot_scoped": True}]
            db.execute("INSERT INTO cases VALUES (?,?,?,?,?)",
                       ("scoped-run", 2, json.dumps(fingerprint(d).tolist()), json.dumps(trace), VALIDATOR))
            db.commit()
            engine = RepairRun(journal, snapshots, 2, 4, 5, "tetgen", native_dir=root / "no-native",
                               model_planner=object(), model_executor=object())
            node = engine.record(None, snapshots.save(mesh), None, "input", [])
            state = asyncio.run(engine.replay_cases({"root": node, "best": node, "frontier": []}))
            hint, = state["case_hints"]
            self.assertEqual(hint["run_id"], "scoped-run")
            self.assertIn("cleanup", hint["portable_actions"])
            self.assertNotIn("ext_scoped000000000000", hint["portable_actions"])
            self.assertEqual(hint["snapshot_scoped_steps"], ["ext_scoped000000000000"])
            self.assertEqual(hint["actions"], ["cleanup", "ext_scoped000000000000"])

    def test_missing_sources_are_reported_without_creating_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = import_cases(root / "library" / "repair.sqlite3", [root / "absent"])
            self.assertEqual(summary["imported"], [])
            self.assertEqual(summary["missing_sources"], [str(root / "absent")])


if __name__ == "__main__":
    unittest.main()
