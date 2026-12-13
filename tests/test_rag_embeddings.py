import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from geometry.mesh import Diagnostics
from storage.embedding import DIMENSION, RagConfig, weights_missing
from storage.journal import VALIDATOR, CaseCandidate, Journal, fingerprint


class FakeSemantic:
    config = RagConfig(Path("unused"), semantic_weight=.35)
    model_id = "test-model"

    def __init__(self):
        self.reranked = self.indexed = self.encoded = 0

    def encode(self, texts):
        self.encoded += len(texts)
        vectors = np.zeros((len(texts), DIMENSION), dtype="<f4")
        for index, text in enumerate(texts):
            vectors[index, 0 if "segmentation mismatch" in text else 1] = 1
        return vectors


class WeightsPreflightTests(unittest.TestCase):
    """A missing checkpoint silently degrades retrieval, so it is detected up front."""

    def test_a_missing_directory_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIn("not found", weights_missing(Path(directory) / "absent"))

    def test_a_directory_without_weights_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text("{}", encoding="utf-8")
            self.assertIn("weights not found", weights_missing(Path(directory)))

    def test_present_weights_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "pytorch_model.bin").write_bytes(b"x")
            self.assertIsNone(weights_missing(Path(directory)))


class SemanticRagTests(unittest.TestCase):
    def test_case_admission_skips_similar_runs_but_preserves_new_solutions(self):
        d = Diagnostics(40, 60, 0, 0, 6, 0, 0, 0)
        similar = Diagnostics(42, 62, 0, 0, 6, 0, 0, 0)
        a = {'findings': [{'cause': 'missing_faces', 'confidence': 'hypothesis'}]}
        b = {'findings': [{'cause': 'boundary_edge_segmentation_mismatch', 'confidence': 'supported'}]}
        trace = [{'name': 'fill_small_holes', 'version': '1'}]
        other_trace = [{'name': 'cgal_fill_holes', 'version': '1'}]
        semantic = FakeSemantic()
        with closing(sqlite3.connect(':memory:')) as db:
            journal = Journal(db)
            records = (
                ('first', d, 2, trace, a), ('duplicate', similar, 2, trace, a),
                ('different_cause', d, 2, trace, b), ('different_route', d, 2, other_trace, a),
                ('higher_tier', d, 3, trace, a),
            )
            for key, diagnosis, tier, tools, analysis in records:
                db.execute("INSERT INTO runs (id,source,target,status) VALUES (?,?,?,?)",
                           (key, key, tier, 'running'))
                db.commit()
                status = journal.finish_run(key, 'accepted', None, CaseCandidate(diagnosis, tier, tools, analysis))
                if key == 'duplicate':
                    self.assertEqual(status['status'], 'similar_case_skipped')
                    self.assertEqual(status['representative_run_id'], 'first')
                else:
                    self.assertEqual(status['status'], 'new_case_saved')
            journal.save_embedding('duplicate', semantic, 'must not be indexed', np.zeros(DIMENSION))
            self.assertEqual(db.execute('SELECT COUNT(*) FROM case_embeddings').fetchone()[0], 0)
            self.assertEqual(semantic.indexed, 0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM cases').fetchone()[0], 4)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM runs WHERE status='accepted'").fetchone()[0], 5)

    def test_backfills_and_ranks_compatible_cases(self):
        d = Diagnostics(40, 60, 0, 0, 6, 0, 0, 0)
        seam = {"findings": [{"cause": "boundary_edge_segmentation_mismatch", "confidence": "supported"}]}
        plain = {"findings": [{"cause": "missing_faces", "confidence": "hypothesis"}]}
        semantic = FakeSemantic()
        with closing(sqlite3.connect(":memory:")) as db:
            journal = Journal(db)
            for run, tier, version, analysis in (
                ("a_plain", 2, "1", plain), ("b_seam", 2, "1", seam),
                ("c_below_tier", 1, "1", seam), ("d_incompatible", 2, "0", seam),
            ):
                node = journal.node(run, None, "mesh", None, "candidate", {"geometry": d.report()})
                journal.analysis(run, node, analysis)
                db.execute("INSERT INTO cases VALUES (?,?,?,?,?)",
                           (run, tier, json.dumps(fingerprint(d).tolist()),
                            json.dumps([{"name": "fix", "version": version}]), VALIDATOR))
            db.commit()
            older = journal.retrieve(d, 2, {"fix": "1"})
            self.assertEqual([c[1] for c in older], ["a_plain", "b_seam"])
            ranked = journal.retrieve(d, 2, {"fix": "1"}, semantic=semantic, analysis=seam)
            self.assertEqual([c[1] for c in ranked], ["b_seam", "a_plain"])
            self.assertEqual((semantic.indexed, semantic.encoded, semantic.reranked), (2, 3, 2))
            journal.retrieve(d, 2, {"fix": "1"}, semantic=semantic, analysis=seam)
            self.assertEqual((semantic.indexed, semantic.encoded), (2, 4))
