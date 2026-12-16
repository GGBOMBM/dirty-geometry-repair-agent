"""Scoped local probes may register intermediate snapshots that are not yet better."""

import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from agents.executor import EXECUTOR_PROMPT
from agents.extensions import Recipe, StagedExtension, check_improvement
from agents.planner import InspectRegions, PlannerConfig
from agents.workflow import RepairRun
from geometry.mesh import Diagnostics, Mesh
from storage.journal import Journal
from storage.snapshots import Snapshots


def flat_fan() -> tuple[np.ndarray, np.ndarray]:
    ring_in = [[0.25, 0.25, 0], [0.75, 0.25, 0], [0.75, 0.75, 0], [0.25, 0.75, 0]]
    ring_out = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    points = np.array([[0.5, 0.5, 0], *ring_in, *ring_out])
    faces = [[0, 1 + i, 1 + (i + 1) % 4] for i in range(4)]
    for i in range(4):
        a, b = 1 + i, 1 + (i + 1) % 4
        c, d = 5 + i, 5 + (i + 1) % 4
        faces += [[a, c, d], [a, d, b]]
    return points, np.array(faces)


def diagnostics(**counts) -> Diagnostics:
    values = dict(vertices=4, faces=4, degenerate_faces=0, duplicate_faces=0, open_edges=0,
                  reversed_edges=0, nonmanifold_edges=0, self_intersections=0, nonmanifold_vertices=0)
    values.update(counts)
    return Diagnostics(**values)


class ImprovementRuleTests(unittest.TestCase):
    def test_scoped_regression_is_allowed_only_when_requested(self):
        before = diagnostics()
        worse = diagnostics(duplicate_faces=1, nonmanifold_edges=3)
        with self.assertRaisesRegex(ValueError, "increased defects"):
            check_improvement(before, worse)
        check_improvement(before, worse, allow_regression=True)

    def test_scoped_unchanged_result_is_allowed_only_when_requested(self):
        before = diagnostics()
        with self.assertRaisesRegex(ValueError, "did not improve"):
            check_improvement(before, diagnostics())
        check_improvement(before, diagnostics(), allow_regression=True)

    def test_regression_never_allows_losing_surface_triangles(self):
        with self.assertRaisesRegex(ValueError, "removed surface triangles"):
            check_improvement(diagnostics(), diagnostics(faces=1), allow_regression=True)


class IntermediateScopeTests(unittest.TestCase):
    def setUp(self):
        self.points, self.faces = flat_fan()

    def engine(self, base, db, **kwargs):
        self.snapshots = Snapshots(base / "snapshots")
        return RepairRun(Journal(db), self.snapshots, 2, 4, 5, "tetgen", native_dir=base / "no-native", **kwargs)

    def test_a_scoped_worse_probe_registers_as_intermediate(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            run = self.engine(base, db)
            parent = run.record(None, self.snapshots.save(Mesh(self.points, self.faces)), None, "input", [])
            analysis = run.analyze_node(parent, run.localize_node(parent))
            state = asyncio.run(run.observe_plan({
                "parent": parent, "analysis": analysis,
                "inspection_request": InspectRegions(face_ids=[0], rings=1),
            }))
            scope = state["observations"][0]["local_scope"]
            worse = self.snapshots.save(Mesh(self.points, np.vstack((self.faces, self.faces[0]))))
            proposal = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}]}
            recipe = Recipe.parse(proposal, {})

            async def probe(recipe_, artifact, source_image=None):
                return {"artifact": worse, "version": recipe_.version}

            run.executor.probe_extension = probe
            name = asyncio.run(run.stage_extension(parent, {"local_scope": scope, **proposal}))
            self.assertIsNotNone(name, run.feedback)
            extension = run.extensions[(parent.artifact, recipe.name)]
            self.assertTrue(extension.intermediate)
            self.assertEqual(extension.local_scope, scope)
            self.assertEqual(extension.after.duplicate_faces, 1)
            described = run.extension_descriptions(parent.artifact, [name])[name]
            self.assertIs(described.get("intermediate"), True)
            self.assertIs(described.get("local_scope"), scope)

    def test_an_unscoped_worse_probe_also_registers_as_intermediate(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            run = self.engine(base, db)
            parent = run.record(None, self.snapshots.save(Mesh(self.points, self.faces)), None, "input", [])
            worse = self.snapshots.save(Mesh(self.points, np.vstack((self.faces, self.faces[0]))))
            proposal = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}]}
            recipe = Recipe.parse(proposal, {})

            async def probe(recipe_, artifact, source_image=None):
                return {"artifact": worse, "version": recipe_.version}

            run.executor.probe_extension = probe
            name = asyncio.run(run.stage_extension(parent, proposal))
            self.assertIsNotNone(name, run.feedback)
            extension = run.extensions[(parent.artifact, recipe.name)]
            self.assertTrue(extension.intermediate)
            self.assertIsNone(extension.local_scope)

    def test_an_unchanged_probe_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            run = self.engine(base, db)
            parent = run.record(None, self.snapshots.save(Mesh(self.points, self.faces)), None, "input", [])

            async def probe(recipe_, artifact, source_image=None):
                return {"artifact": parent.artifact, "version": recipe_.version}

            run.executor.probe_extension = probe
            name = asyncio.run(run.stage_extension(
                parent, {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}]}))
            self.assertIsNone(name)
            self.assertIn("did not change the snapshot", run.feedback[-1]["reason"])

    def test_a_bounded_cut_is_accepted_as_an_intermediate_trial(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            run = self.engine(base, db)
            parent = run.record(None, self.snapshots.save(Mesh(self.points, self.faces)), None, "input", [])
            cut = self.snapshots.save(Mesh(self.points, self.faces[:-1]))

            async def probe(recipe_, artifact, source_image=None):
                return {"artifact": cut, "version": recipe_.version}

            run.executor.probe_extension = probe
            name = asyncio.run(run.stage_extension(
                parent, {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}]}))
            self.assertIsNotNone(name, run.feedback)
            self.assertEqual(run.extensions[(parent.artifact, name)].after.faces, len(self.faces) - 1)
            reports = [json.loads(report) for (report,) in run.journal.db.execute(
                "SELECT report FROM agent_events WHERE stage='extension_registered'")]
            self.assertEqual(reports[-1]["face_loss"], 1)

    def test_a_cut_beyond_the_face_loss_allowance_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            run = self.engine(base, db)
            parent = run.record(None, self.snapshots.save(Mesh(self.points, self.faces)), None, "input", [])
            cut = self.snapshots.save(Mesh(self.points, self.faces[:9]))

            async def probe(recipe_, artifact, source_image=None):
                return {"artifact": cut, "version": recipe_.version}

            run.executor.probe_extension = probe
            name = asyncio.run(run.stage_extension(
                parent, {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}]}))
            self.assertIsNone(name)
            self.assertIn("removed surface triangles", run.feedback[-1]["reason"])

    def test_the_intermediate_child_is_explored_before_the_better_parent(self):
        class StubPlanner:
            config = PlannerConfig("http://localhost:1/v1", "m", "k", max_calls=4)

            def make_plan(self, candidates, context):
                return ["cleanup"], "continue", "plan", None

        class StubExecutor:
            config = PlannerConfig("http://localhost:1/v1", "m", "k", max_calls=4)

            def dispatch(self, actions, context):
                return actions[0], "ok"

            def assess(self, feedback):
                return ""

            def clean_text(self, text):
                return text

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            run = self.engine(base, db, model_planner=StubPlanner(), model_executor=StubExecutor())
            parent = run.record(None, self.snapshots.save(Mesh(self.points, self.faces)), None, "input", [])
            worse_artifact = self.snapshots.save(Mesh(self.points, np.vstack((self.faces, self.faces[0]))))
            proposal = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}]}
            recipe = Recipe.parse(proposal, {})
            after, _, _ = run.validate(worse_artifact)
            run.extensions[(parent.artifact, recipe.name)] = StagedExtension(
                recipe, worse_artifact, 1, after, "scope", True)
            trace = [*parent.trace, {"name": recipe.name, "version": recipe.version}]
            node = run.record(parent.id, worse_artifact, recipe.name, "dual_agent", trace)
            analysis = run.analyze_node(parent, run.localize_node(parent))
            result = asyncio.run(run.return_feedback({
                "parent": parent, "dispatched_action": recipe.name, "result_node": node,
                "frontier": [], "best": parent, "analysis": analysis,
            }))
            ranks = {candidate.id: rank for rank, _, candidate in result["frontier"]}
            self.assertEqual(ranks[node.id], (-4,))
            self.assertEqual(result["best"].id, parent.id)

    def test_executor_context_marks_intermediate_actions(self):
        class StubPlanner:
            config = PlannerConfig("http://localhost:1/v1", "m", "k", max_calls=4)

        class StubExecutor:
            def __init__(self):
                self.config = PlannerConfig("http://localhost:1/v1", "m", "k", max_calls=4)
                self.context = None

            def dispatch(self, actions, context):
                self.context = context
                return actions[0], "ok"

            def assess(self, feedback):
                return ""

            def clean_text(self, text):
                return text

        self.assertIn("intermediate", EXECUTOR_PROMPT)
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            executor = StubExecutor()
            run = self.engine(base, db, model_planner=StubPlanner(), model_executor=executor)
            parent = run.record(None, self.snapshots.save(Mesh(self.points, self.faces)), None, "input", [])
            worse_artifact = self.snapshots.save(Mesh(self.points, np.vstack((self.faces, self.faces[0]))))
            proposal = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}]}
            recipe = Recipe.parse(proposal, {})
            after, _, _ = run.validate(worse_artifact)
            run.extensions[(parent.artifact, recipe.name)] = StagedExtension(
                recipe, worse_artifact, 1, after, "scope", True)
            analysis = run.analyze_node(parent, run.localize_node(parent))
            state = {"parent": parent, "pending_actions": [recipe.name], "analysis": analysis,
                     "plan_diagnosis": "cut", "plan_reason": "intermediate step", "best": parent}
            result = asyncio.run(run.dispatch_plan(state))
            self.assertEqual(result["dispatched_action"], recipe.name)
            self.assertEqual(executor.context["intermediate_actions"], [recipe.name])
            self.assertIs(executor.context["extension_tools"][recipe.name]["intermediate"], True)


if __name__ == "__main__":
    unittest.main()
