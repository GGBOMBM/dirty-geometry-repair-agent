"""The fidelity gate: a repair must stay the same object, not just a valid mesh."""

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from agents.workflow import RepairRun
from geometry.fidelity import DEFAULT_TOLERANCE, surface_deviation
from geometry.mesh import Mesh
from mcp_servers.tools import fill_small_holes, manifold_union_components, orient
from storage.journal import Journal
from storage.snapshots import Snapshots

POINTS = np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


class DeviationTests(unittest.TestCase):
    def test_an_identical_surface_has_no_deviation(self):
        report = surface_deviation(Mesh(POINTS, FACES), Mesh(POINTS, FACES))
        self.assertEqual(report["status"], "measured")
        self.assertLess(report["agreement_max"], 1e-12)

    def test_reconnecting_the_same_triangles_has_no_deviation(self):
        flipped = np.vstack((FACES[:1][:, ::-1], FACES[1:]))
        report = surface_deviation(Mesh(POINTS, flipped), orient(Mesh(POINTS, flipped)))
        self.assertLess(report["agreement_max"], 1e-12)

    def test_a_rescaled_surface_is_rejected(self):
        report = surface_deviation(Mesh(POINTS, FACES), Mesh(POINTS * 1.05, FACES))
        self.assertGreater(report["agreement_max"], DEFAULT_TOLERANCE)

    def test_jittered_vertices_are_rejected(self):
        generator = np.random.default_rng(3)
        drifted = POINTS * (1 + 0.02 * generator.standard_normal(POINTS.shape))
        report = surface_deviation(Mesh(POINTS, FACES), Mesh(drifted, FACES))
        self.assertGreater(report["agreement_max"], DEFAULT_TOLERANCE)

    def test_added_surface_is_tolerated(self):
        """Hole filling only grows the surface: the input is fully preserved."""
        open_mesh = Mesh(POINTS, FACES[:3])
        closed = fill_small_holes(open_mesh)
        self.assertEqual(len(closed.faces), 4)
        report = surface_deviation(open_mesh, closed)
        self.assertLess(report["agreement_max"], 1e-12)
        self.assertGreater(report["repaired_to_source_max"], 1e-2)

    def test_removed_surface_is_tolerated(self):
        """A component union drops interior surface: the remainder is preserved."""
        crossing = Mesh(np.vstack((POINTS, POINTS + 0.2)), np.vstack((FACES, FACES + 4)))
        merged = manifold_union_components(crossing)
        report = surface_deviation(crossing, merged)
        self.assertLess(report["agreement_max"], 1e-12)
        self.assertGreater(report["source_to_repaired_max"], 1e-2)

    def test_a_coarse_rebuild_is_rejected(self):
        # Coordinates must not already sit on the quantisation grid, or rounding
        # the unit tetrahedron would be an identity transform.
        base = Mesh(POINTS * np.array([0.137, 0.291, 0.413]), FACES)
        quantised = Mesh(np.round(base.points * 20) / 20, FACES)
        report = surface_deviation(base, quantised)
        self.assertGreater(report["agreement_max"], DEFAULT_TOLERANCE)


class GateTests(unittest.TestCase):
    def run_engine(self, drifted, max_deviation):
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            root = snapshots.save(Mesh(POINTS, FACES[:3]))
            target = snapshots.save(drifted)
            with closing(sqlite3.connect(":memory:")) as db:
                engine = RepairRun(Journal(db), snapshots, 2, 2, 5, "tetgen",
                                   native_dir=Path(directory) / "no-native",
                                   max_deviation=max_deviation)
                engine.planner.actions = lambda d: ["cleanup"]

                async def execute(action, artifact):
                    return {"artifact": target, "version": engine.versions[action]}

                engine.executor.execute = execute
                winner, best = asyncio.run(engine.search(root, "drift"))
                return engine, winner, best, target

    def test_a_valid_but_drifted_repair_does_not_win(self):
        engine, winner, best, target = self.run_engine(Mesh(POINTS * 1.05, FACES), DEFAULT_TOLERANCE)
        self.assertIsNone(winner)
        self.assertEqual(best.tier, 2)               # topology alone would have passed
        self.assertFalse(engine.within_fidelity(target))

    def test_disabling_the_gate_accepts_the_same_repair(self):
        _, winner, _, _ = self.run_engine(Mesh(POINTS * 1.05, FACES), None)
        self.assertIsNotNone(winner)
        self.assertEqual(winner.tier, 2)

    def test_a_preserving_repair_still_wins(self):
        _, winner, _, _ = self.run_engine(Mesh(POINTS, FACES), DEFAULT_TOLERANCE)
        self.assertIsNotNone(winner)


if __name__ == "__main__":
    unittest.main()
