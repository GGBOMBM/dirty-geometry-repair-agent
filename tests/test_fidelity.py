"""The fidelity gate: a repair must stay the same object, not just a valid mesh."""

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from agents.workflow import RESHAPING_TOLERANCE, Node, RepairRun
from geometry.fidelity import DEFAULT_TOLERANCE, dropped_source_shells, surface_deviation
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


class DroppedShellTests(unittest.TestCase):
    def test_hidden_surface_from_union_is_not_a_dropped_shell(self):
        crossing = Mesh(np.vstack((POINTS, POINTS + 0.2)), np.vstack((FACES, FACES + 4)))
        merged = manifold_union_components(crossing)
        self.assertEqual(dropped_source_shells(crossing, merged, tolerance=1e-4)["dropped_area_fraction"], 0)
        self.assertGreater(dropped_source_shells(crossing, Mesh(POINTS, FACES), tolerance=1e-4)["dropped_area_fraction"], 0.2)

    def test_a_partially_lost_shell_is_seen(self):
        # Indenting one side of a cube keeps the shell but removes a visible patch of
        # the original surface. The whole-shell metric stays zero; the outside-loss
        # metric must still report it so the gate can reject the result.
        corners = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
        faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])

        def cube(top):
            points = corners.copy()
            points[points[:, 2] > 0.5, 2] = top
            return Mesh(points, faces)

        report = dropped_source_shells(cube(1.0), cube(0.6), tolerance=1e-4)
        self.assertEqual(report["dropped_area_fraction"], 0.0)
        self.assertGreater(report["lost_outside_fraction"], 0.1)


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

    def test_a_reshaping_result_that_drops_surface_is_rejected(self):
        corners = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
        faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])

        def cube(top):
            points = corners.copy()
            points[points[:, 2] > 0.5, 2] = top
            return Mesh(points, faces)

        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            root = snapshots.save(cube(1.0))
            target = snapshots.save(cube(0.6))
            with closing(sqlite3.connect(":memory:")) as db:
                engine = RepairRun(Journal(db), snapshots, 2, 2, 5, "tetgen",
                                   native_dir=Path(directory) / "no-native",
                                   max_deviation=DEFAULT_TOLERANCE)
                engine.root_artifact = root
                # Pretend the sampled agreement is inside the relaxed bound: the gate
                # must still reject the lost surface on its own.
                engine.within_fidelity = lambda artifact, limit=None: True
                node = Node(1, target, None, [{"name": "voxel_rebuild", "version": 1}], 2)
                self.assertFalse(engine.acceptable(node))
                report = engine.dropped_source_report(target, RESHAPING_TOLERANCE)
                self.assertEqual(report["dropped_area_fraction"], 0.0)
                self.assertGreater(report["lost_outside_fraction"], 0.1)

    def test_a_rejected_target_tier_snapshot_ranks_below_ordinary_progress(self):
        corners = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
        faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])

        def cube(top, keep=12):
            points = corners.copy()
            points[points[:, 2] > 0.5, 2] = top
            return Mesh(points, faces[:keep])

        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            root = snapshots.save(cube(1.0))
            bad_artifact = snapshots.save(cube(0.6))
            alt_artifact = snapshots.save(cube(1.0, keep=10))
            with closing(sqlite3.connect(":memory:")) as db:
                engine = RepairRun(Journal(db), snapshots, 2, 2, 5, "tetgen",
                                   native_dir=Path(directory) / "no-native",
                                   max_deviation=DEFAULT_TOLERANCE)
                engine.root_artifact = root
                d_bad, tier_bad, _ = engine.validate(bad_artifact)
                d_alt, tier_alt, _ = engine.validate(alt_artifact)
                bad = Node(1, bad_artifact, d_bad, [{"name": "voxel_rebuild", "version": 1}], tier_bad)
                alt = Node(2, alt_artifact, d_alt, [], tier_alt)
                self.assertEqual(tier_bad, 2)
                self.assertLess(tier_alt, 2)
                self.assertFalse(engine.acceptable(bad))
                self.assertLess(engine.priority(alt), engine.priority(bad))

    def test_a_valid_but_drifted_repair_does_not_win(self):
        engine, winner, best, target = self.run_engine(Mesh(POINTS * 1.05, FACES), DEFAULT_TOLERANCE)
        self.assertIsNone(winner)
        self.assertLess(best.tier, 2)                # a rejected drifted target is not progress
        self.assertFalse(engine.within_fidelity(target))

    def test_disabling_the_gate_accepts_the_same_repair(self):
        _, winner, _, _ = self.run_engine(Mesh(POINTS * 1.05, FACES), None)
        self.assertIsNotNone(winner)
        self.assertEqual(winner.tier, 2)

    def test_a_preserving_repair_still_wins(self):
        _, winner, _, _ = self.run_engine(Mesh(POINTS, FACES), DEFAULT_TOLERANCE)
        self.assertIsNotNone(winner)

    def test_dropping_a_whole_shell_does_not_win(self):
        flipped = FACES.copy()
        flipped[0] = flipped[0, ::-1]
        source = Mesh(np.vstack((POINTS, POINTS + np.array([2.0, 0.0, 0.0]))),
                      np.vstack((FACES, flipped + 4)))
        kept = Mesh(POINTS, FACES)
        with tempfile.TemporaryDirectory() as directory:
            snapshots = Snapshots(Path(directory))
            root = snapshots.save(source)
            target = snapshots.save(kept)
            with closing(sqlite3.connect(":memory:")) as db:
                engine = RepairRun(Journal(db), snapshots, 2, 2, 5, "tetgen",
                                   native_dir=Path(directory) / "no-native",
                                   max_deviation=DEFAULT_TOLERANCE)

                async def execute(action, artifact):
                    return {"artifact": target, "version": engine.versions[action]}

                engine.executor.execute = execute
                winner, best = asyncio.run(engine.search(root, "dropped shell"))
            self.assertIsNone(winner)
            self.assertTrue(engine.within_fidelity(target))
            self.assertGreater(engine.dropped_source_report(target, DEFAULT_TOLERANCE)["dropped_area_fraction"], 0.1)


class ReshapingToleranceTests(unittest.TestCase):
    """A chain that reshaped the surface keeps the looser bound for the whole run."""

    def limit_for(self, trace):
        with tempfile.TemporaryDirectory() as directory:
            engine = RepairRun(Journal(sqlite3.connect(":memory:")), Snapshots(Path(directory)),
                               2, 2, 5, "tetgen", max_deviation=DEFAULT_TOLERANCE)
            return engine.fidelity_limit(Node(1, "artifact", None, trace, 2))

    def test_an_ordinary_chain_uses_the_strict_limit(self):
        self.assertEqual(self.limit_for([{"name": "cleanup", "version": "v"}]), DEFAULT_TOLERANCE)

    def test_a_reshaping_step_relaxes_the_limit(self):
        limit = self.limit_for([{"name": "cgal_remove_self_intersections", "version": "v"}])
        self.assertEqual(limit, RESHAPING_TOLERANCE)

    def test_a_reshaping_operator_inside_a_recipe_relaxes_the_limit(self):
        trace = [{"name": "ext_abc", "version": "v",
                  "extension": {"steps": [{"op": "close_boundary_loops"},
                                          {"op": "cgal_remove_self_intersections"}]}}]
        self.assertEqual(self.limit_for(trace), RESHAPING_TOLERANCE)

    def test_the_relaxation_survives_later_steps(self):
        """A cleanup after the repair must not be judged as an untouched surface."""
        limit = self.limit_for([{"name": "cgal_remove_self_intersections", "version": "v"},
                                {"name": "cleanup", "version": "v"}])
        self.assertEqual(limit, RESHAPING_TOLERANCE)


if __name__ == "__main__":
    unittest.main()
