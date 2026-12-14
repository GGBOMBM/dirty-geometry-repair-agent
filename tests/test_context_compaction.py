"""Context compaction: tool summaries must not carry inline source code."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agents.extensions import compact_extension, released_entry
from agents.workflow import RepairRun
from storage.journal import VALIDATOR, Journal
from storage.snapshots import Snapshots
from storage.tool_catalog import ToolCandidate

SOURCE = {"source_tool": {"language": "python",
                          "code": "def repair(points, faces):\n    return points, faces\n",
                          "purpose": "Test a repair"}}
RECIPE = {"steps": [{"op": "cleanup"}, {"op": "orient"}]}


class CompactExtensionTests(unittest.TestCase):
    def test_source_code_is_stripped_but_metadata_stays(self):
        compact = compact_extension(SOURCE)
        self.assertNotIn("code", compact["source_tool"])
        self.assertEqual(compact["source_tool"], {"language": "python", "purpose": "Test a repair"})
        self.assertIn("code", SOURCE["source_tool"])  # the stored payload is unchanged

    def test_recipe_and_program_payloads_are_unchanged(self):
        self.assertEqual(compact_extension(RECIPE), RECIPE)
        program = {"program": [{"id": "a", "op": "select_coplanar"}]}
        self.assertEqual(compact_extension(program), program)

    def test_a_released_entry_keeps_the_candidate_id_without_code(self):
        candidate = ToolCandidate(id="tool_1", family="f", scope="s", validator=VALIDATOR,
                                  name="ext_1", version="source-v1:x", extension=SOURCE)
        entry = released_entry(candidate)
        self.assertEqual((entry["candidate_id"], entry["name"]), ("tool_1", "ext_1"))
        self.assertNotIn("code", entry["extension"]["source_tool"])


class ReuseResolutionTests(unittest.TestCase):
    def engine(self, journal, directory):
        return RepairRun(journal, Snapshots(Path(directory) / "objects"), 2, 4, 5, "tetgen")

    def test_candidate_id_resolves_to_the_stored_payload(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            journal = Journal(db)
            engine = self.engine(journal, directory)
            candidate_id = journal.tools.propose({"name": "ext_1", "version": "recipe-v1:x",
                                                  "extension": RECIPE}, "scope", VALIDATOR, [], "run")
            self.assertEqual(engine.resolve_reuse({"candidate_id": candidate_id}), RECIPE)
            self.assertEqual(engine.resolve_reuse({"steps": [{"op": "cleanup"}]}),
                             {"steps": [{"op": "cleanup"}]})
            self.assertEqual(engine.candidate_id("ext_1", "recipe-v1:x"), candidate_id)
            self.assertIsNone(engine.candidate_id("ext_1", "recipe-v1:y"))

    def test_an_unknown_candidate_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            engine = self.engine(Journal(db), directory)
            with self.assertRaises(ValueError):
                engine.resolve_reuse({"candidate_id": "tool_missing"})


if __name__ == "__main__":
    unittest.main()
