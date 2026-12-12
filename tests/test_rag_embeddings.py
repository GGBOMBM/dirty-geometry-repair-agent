import sqlite3
from contextlib import closing
import json
from pathlib import Path
import unittest

import numpy as np

from geometry.mesh import Diagnostics
from storage.embedding import DIMENSION, RagConfig
from storage.journal import Journal, VALIDATOR, fingerprint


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


class SemanticRagTests(unittest.TestCase):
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
