"""Synthetic defect corpus: known signatures and kernel property tests."""

import unittest

import numpy as np

from geometry.localize import boundary_regions, face_normals, localize
from geometry.mesh import Mesh, edges, inspect
from geometry.root_cause import root_cause_summary
from geometry.synthetic import (
    DEFECT_FAMILIES,
    build_family,
    cube,
    duplicate_faces,
    flip_faces,
    mobius,
    octahedron,
    remove_faces,
    sphere,
    tetrahedron,
    torus,
    two_disjoint_shells,
)
from mcp_servers.native_backend import _repeat_remove_self_intersections
from mcp_servers.tools import (
    WindingConflict,
    cap_openings,
    cleanup,
    close_boundary_loops,
    fill_small_holes,
    manifold_union_components,
    orient,
    orient_components,
    orient_min_conflict,
    remove_flat_shells,
    voxel_rebuild,
)

DEFECT_FIELDS = ("open_edges", "reversed_edges", "nonmanifold_edges", "nonmanifold_vertices",
                 "degenerate_faces", "duplicate_faces", "self_intersections")


def defects(mesh):
    report = inspect(mesh).report()
    return tuple(report[name] for name in DEFECT_FIELDS)


def components(mesh):
    return localize(mesh, [], 0).get("face_components")


class SyntheticCorpusTests(unittest.TestCase):
    def test_clean_primitives_are_closed_manifold(self):
        for name, mesh in (("cube", cube()), ("tetrahedron", tetrahedron()),
                           ("octahedron", octahedron()), ("sphere-1", sphere(1)),
                           ("sphere-2", sphere(2)), ("torus", torus())):
            with self.subTest(name=name):
                diagnostics = inspect(mesh)
                self.assertEqual(diagnostics.tier, 2)
                self.assertTrue(diagnostics.report()["watertight"])
                self.assertEqual(defects(mesh), (0,) * len(DEFECT_FIELDS))
                self.assertEqual(components(mesh), 1)

    def test_every_family_carries_its_expected_defect(self):
        self.assertEqual(components(two_disjoint_shells()), 2)
        removed = build_family("hole_removed_face")
        self.assertEqual(inspect(removed).open_edges, 3)
        flipped = build_family("flipped_faces")
        self.assertGreater(inspect(flipped).reversed_edges, 0)
        self.assertEqual(inspect(flipped).open_edges, 0)
        self.assertGreater(inspect(build_family("duplicate_faces")).duplicate_faces, 0)
        self.assertGreater(inspect(build_family("nonmanifold_edge")).nonmanifold_edges, 0)
        self.assertGreater(inspect(build_family("nonmanifold_vertex")).nonmanifold_vertices, 0)
        self.assertGreater(inspect(build_family("detached_patch")).open_edges, 0)
        self.assertGreater(inspect(build_family("crossing_sheets")).self_intersections, 0)
        self.assertGreater(inspect(build_family("overlapping_shells")).self_intersections, 0)
        mobius_mesh = build_family("mobius")
        self.assertGreater(inspect(mobius_mesh).open_edges, 0)
        self.assertGreaterEqual(inspect(mobius_mesh).reversed_edges, 1)

    def test_diagnostics_are_invariant_to_rigid_motion_and_reindex(self):
        mesh = build_family("flipped_faces")
        baseline = defects(mesh)
        angle = np.deg2rad(37.0)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                             [np.sin(angle), np.cos(angle), 0.0],
                             [0.0, 0.0, 1.0]])
        moved = Mesh(mesh.points @ rotation.T * 2.5 + np.array([4.0, -3.0, 1.0]), mesh.faces)
        self.assertEqual(defects(moved), baseline)

        # Reindex vertices/faces and rotate each winding cyclically (same orientation).
        rng = np.random.default_rng(7)
        vertex_order = rng.permutation(len(mesh.points))
        inverse = np.argsort(vertex_order)
        face_order = rng.permutation(len(mesh.faces))
        faces = inverse[mesh.faces[face_order]]
        shifts = rng.integers(0, 3, size=len(faces))
        rows = np.arange(len(faces))[:, None]
        faces = faces[rows, (np.arange(3)[None, :] + shifts[:, None]) % 3]
        reindexed = Mesh(mesh.points[vertex_order], faces)
        self.assertEqual(defects(reindexed), baseline)


class SyntheticOperatorTests(unittest.TestCase):
    def test_cleanup_removes_duplicates_and_restores_face_count(self):
        clean = sphere(1)
        repaired = cleanup(duplicate_faces(clean, [0, 1]))
        self.assertEqual(inspect(repaired).duplicate_faces, 0)
        self.assertEqual(len(repaired.faces), len(clean.faces))

    def test_orient_restores_consistently_flipped_faces(self):
        mesh = flip_faces(sphere(1), [0, 5, 9])
        repaired = orient(mesh)
        self.assertEqual(inspect(repaired).reversed_edges, 0)
        self.assertEqual(inspect(repaired).tier, 2)

    def test_orient_components_keeps_other_components(self):
        mesh = two_disjoint_shells()
        damaged = flip_faces(mesh, [0, 1, 3])
        self.assertGreater(inspect(damaged).reversed_edges, 0)
        repaired = orient_components(damaged)
        self.assertEqual(inspect(repaired).reversed_edges, 0)
        self.assertEqual(inspect(repaired).tier, 2)
        np.testing.assert_array_equal(repaired.points, damaged.points)

    def test_fill_small_holes_closes_a_single_removed_triangle(self):
        mesh = remove_faces(sphere(1), [0])
        self.assertEqual(inspect(mesh).open_edges, 3)
        repaired = fill_small_holes(mesh)
        self.assertEqual(inspect(repaired).open_edges, 0)
        self.assertEqual(inspect(repaired).tier, 2)

    def test_orient_min_conflict_never_raises_on_nonorientable_input(self):
        mesh = mobius()
        with self.assertRaises(WindingConflict):
            orient(mesh)
        repaired = orient_min_conflict(mesh)
        smaller = flip_faces(mobius(), [0, 2, 4])
        self.assertGreater(inspect(smaller).reversed_edges, inspect(mesh).reversed_edges)
        repaired = orient_min_conflict(smaller)
        self.assertLess(inspect(repaired).reversed_edges, inspect(smaller).reversed_edges)
        self.assertGreaterEqual(inspect(repaired).reversed_edges, 1)
        self.assertEqual(inspect(repaired).open_edges, inspect(smaller).open_edges)
        np.testing.assert_array_equal(repaired.points, smaller.points)
        self.assertEqual(len(repaired.faces), len(smaller.faces))
        again = orient_min_conflict(repaired)
        np.testing.assert_array_equal(again.faces, repaired.faces)

    def test_orient_min_conflict_clears_orientable_winding(self):
        mesh = flip_faces(sphere(1), [0, 5, 9])
        repaired = orient_min_conflict(mesh)
        self.assertEqual(inspect(repaired).reversed_edges, 0)
        self.assertEqual(inspect(repaired).tier, 2)

    def test_union_flips_inward_shells_and_skips_flat_shells(self):
        overlapping = build_family("overlapping_shells")
        self.assertGreater(inspect(overlapping).self_intersections, 0)
        self.assertEqual(components(overlapping), 2)
        # second cube (12 faces) is wound inward: union must flip it instead of failing
        inward = flip_faces(overlapping, list(range(12, 24)))
        union = manifold_union_components(inward)
        self.assertEqual(inspect(union).tier, 2)
        self.assertEqual(components(union), 1)
        # a zero-volume doubled flat shell and a single flat triangle are skipped
        base = len(inward.points)
        extra_points = np.array([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]])
        mixed = Mesh(np.vstack((inward.points, extra_points)),
                     np.vstack((inward.faces, [[base, base + 1, base + 2]],
                                [[base, base + 2, base + 1]])))
        with_flat = manifold_union_components(mixed)
        self.assertEqual(inspect(with_flat).tier, 2)
        self.assertEqual(inspect(with_flat).self_intersections, inspect(union).self_intersections)
        self.assertEqual(len(with_flat.faces), len(union.faces))

    def test_union_rejects_an_open_nonflat_shell_instead_of_dropping_it(self):
        closed = build_family("two_shells")
        faces = np.delete(closed.faces, len(closed.faces) - 1, axis=0)
        with self.assertRaisesRegex(ValueError, "closed, consistently wound"):
            manifold_union_components(Mesh(closed.points, faces))

    def test_root_cause_summary_counts_every_pair_by_shell(self):
        overlapping = build_family("overlapping_shells")
        pairs = []
        inspect(overlapping, intersection_evidence=lambda points, all_pairs: pairs.append(np.asarray(all_pairs)))
        summary = root_cause_summary(overlapping, pairs[0], inspect(overlapping))
        self.assertEqual(summary["dominant"], "cross_shell_overlap")
        self.assertEqual(summary["intersection_pairs"]["same_shell"], 0)
        self.assertEqual(summary["intersection_pairs"]["cross_shell"], summary["intersection_pairs"]["total"])
        self.assertEqual(summary["shells"]["closed_outward"], 2)
        self.assertGreater(summary["intersection_pairs"]["cross_shell_share"], 0.99)
        self.assertEqual(summary["intersection_pairs"]["top_shell_pairs"][0]["shell_faces"], [12, 12])
        inward = flip_faces(overlapping, list(range(12, 24)))
        summary = root_cause_summary(inward, [], inspect(inward))
        self.assertEqual(summary["shells"]["closed_inward"], 1)
        self.assertIn("closed_inward", {item["state"] for item in summary["shells"]["largest"]})
        hole = build_family("hole_removed_face")
        self.assertEqual(root_cause_summary(hole, [], inspect(hole))["dominant"], "open_boundary")
        self.assertEqual(root_cause_summary(build_family("clean"), [], inspect(build_family("clean")))["dominant"],
                         "no_dominant_defect")

    def test_voxel_rebuild_returns_a_closed_manifold(self):
        cube = build_family("clean")
        rebuilt = voxel_rebuild(cube)
        d = inspect(rebuilt)
        self.assertEqual(d.tier, 2)
        self.assertEqual(d.open_edges, 0)
        self.assertEqual(d.self_intersections, 0)
        self.assertEqual(inspect(voxel_rebuild(build_family("overlapping_shells"))).tier, 2)
        again = voxel_rebuild(cube)
        np.testing.assert_allclose(again.points, rebuilt.points)
        np.testing.assert_array_equal(again.faces, rebuilt.faces)

    def test_close_boundary_loops_caps_simple_loops_and_leaves_bad_ones(self):
        hole = build_family("hole_removed_face")
        self.assertEqual(inspect(hole).open_edges, 3)
        closed = close_boundary_loops(hole)
        self.assertEqual(inspect(closed).open_edges, 0)
        self.assertEqual(inspect(closed).tier, 2)
        self.assertEqual(len(closed.faces), len(hole.faces) + 1)
        mobius = build_family("mobius")
        same = close_boundary_loops(mobius)
        self.assertEqual(len(same.faces), len(mobius.faces))
        self.assertEqual(inspect(same).open_edges, inspect(mobius).open_edges)

    def test_boundary_normal_evidence_and_the_folded_cap_gate(self):
        points = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
                           [.5, .5, 0], [1.5, .5, 0], [1.5, 1.5, 0], [.5, 1.5, 0]], float)
        faces = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                          [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        frame = Mesh(points, faces)
        evidence = [item[2] for item in boundary_regions(
            edges(frame.faces), frame.points, face_normals=face_normals(frame.points, frame.faces),
            faces=frame.faces)]
        agreements = sorted(round(item["normal_agreement_mean"], 3) for item in evidence)
        self.assertEqual(agreements, [-1.0, 1.0])
        # Both loops sit in a flat sheet with coplanar surroundings: designed-looking
        # openings are protected instead of being closed.
        self.assertTrue(all(item["design_like"] for item in evidence))
        self.assertTrue(all("normal_spread_deg" in item for item in evidence))
        self.assertTrue(all(item["normal_trend_residual_deg"] >= 0 for item in evidence))
        closed = close_boundary_loops(frame)
        self.assertEqual(len(closed.faces), len(frame.faces))
        self.assertEqual(inspect(closed).open_edges, inspect(frame).open_edges)
        self.assertEqual(len(fill_small_holes(frame).faces), len(frame.faces))

    def test_curved_hole_keeps_normal_trend_evidence_and_is_filled(self):
        hole = build_family("hole_removed_face")
        evidence = [item[2] for item in boundary_regions(
            edges(hole.faces), hole.points, face_normals=face_normals(hole.points, hole.faces),
            faces=hole.faces)]
        self.assertEqual(len(evidence), 1)
        self.assertFalse(evidence[0]["design_like"])
        self.assertGreater(evidence[0]["normal_spread_deg"], 0.0)
        self.assertIn("normal_trend_slope_deg", evidence[0])
        closed = close_boundary_loops(hole)
        self.assertEqual(inspect(closed).open_edges, 0)

    def test_cap_openings_follows_surface_normals_and_protects_windows(self):
        from geometry.mesh import edges as mesh_edges
        from geometry.synthetic import sphere
        surface = sphere(2)
        counts = np.bincount(surface.faces.ravel())
        centre = int(np.argmax(counts))
        open_mesh = Mesh(surface.points, surface.faces[~np.any(surface.faces == centre, axis=1)])
        self.assertEqual(inspect(open_mesh).open_edges, int(counts[centre]))
        capped = cap_openings(open_mesh)
        diagnostics = inspect(capped)
        self.assertEqual(diagnostics.open_edges, 0)
        self.assertEqual(diagnostics.tier, 2)
        new_faces = capped.faces[len(open_mesh.faces):]
        self.assertGreater(len(new_faces), 0)
        triangles = capped.points[new_faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        centres = triangles.mean(axis=1)
        radial = centres / np.linalg.norm(centres, axis=1)[:, None]
        self.assertGreater(float(np.mean(np.sum(normals * radial, axis=1))), 0.5)
        # A designed planar opening (frame) is left untouched.
        points = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0],
                           [.5, .5, 0], [1.5, .5, 0], [1.5, 1.5, 0], [.5, 1.5, 0]], float)
        frames = np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                           [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
        frame = Mesh(points, frames)
        self.assertEqual(len(cap_openings(frame).faces), len(frame.faces))
        self.assertEqual(len(mesh_edges(frame.faces)), len(mesh_edges(frames)))

    def test_remove_flat_shells_drops_only_sliver_debris(self):
        cube = build_family("clean")
        base = len(cube.points)
        triangle = np.array([[0.2, 0.2, 0.2], [0.24, 0.2, 0.2], [0.2, 0.24, 0.2]])
        flat_points = np.vstack((triangle, triangle + [0.004, 0.0, 0.0]))
        flat_faces = np.array([[base, base + 1, base + 2], [base, base + 2, base + 1],
                               [base + 3, base + 4, base + 5], [base + 3, base + 5, base + 4]])
        debris = Mesh(np.vstack((cube.points, flat_points)), np.vstack((cube.faces, flat_faces)))
        self.assertGreater(inspect(debris).self_intersections, 0)
        cleaned = remove_flat_shells(debris)
        self.assertEqual(len(cleaned.faces), len(cube.faces))
        self.assertEqual(inspect(cleaned).self_intersections, 0)
        self.assertEqual(inspect(cleaned).tier, 2)
        # flat-only sheet models are left untouched
        sheets = build_family("crossing_sheets")
        self.assertEqual(len(remove_flat_shells(sheets).faces), len(sheets.faces))
        # a flat shell above 1% of the area is real surface and must stay
        larger = np.array([[5.0, 0.0, 0.0], [5.7, 0.0, 0.0], [5.0, 0.9, 0.0]])
        keep_points = np.vstack((cube.points, larger))
        keep_faces = np.vstack((cube.faces, [[base, base + 1, base + 2], [base, base + 2, base + 1]]))
        kept = remove_flat_shells(Mesh(keep_points, keep_faces))
        self.assertEqual(len(kept.faces), len(cube.faces) + 2)

    def test_root_cause_names_open_shells_that_block_shell_union(self):
        overlapping = build_family("overlapping_shells")
        # open both cubes so the overlap remains but no closed shell exists
        open_shells = remove_faces(overlapping, [0, 12])
        pairs = []
        inspect(open_shells, intersection_evidence=lambda points, all_pairs: pairs.append(np.asarray(all_pairs)))
        summary = root_cause_summary(open_shells, pairs[0], inspect(open_shells))
        self.assertEqual(summary["dominant"], "cross_shell_overlap")
        self.assertEqual(summary["shells"]["open"], 2)
        self.assertEqual(summary["shells"]["closed_outward"], 0)
        self.assertEqual(summary["shells"]["largest_open"][0]["open_edges"], 3)
        self.assertIn("open shells", summary["summary"])
        self.assertIn("cannot be removed in bulk", summary["summary"])
        cube_debris_faces = build_family("clean").faces
        mesh = build_family("clean")
        base = len(mesh.points)
        tri = np.array([[0.2, 0.2, 0.2], [0.24, 0.2, 0.2], [0.2, 0.24, 0.2]])
        pts = np.vstack((mesh.points, tri, tri + [0.004, 0.0, 0.0]))
        extra = np.array([[base, base + 1, base + 2], [base, base + 2, base + 1],
                          [base + 3, base + 4, base + 5], [base + 3, base + 5, base + 4]])
        debris = Mesh(pts, np.vstack((cube_debris_faces, extra)))
        pairs = []
        inspect(debris, intersection_evidence=lambda points, all_pairs: pairs.append(np.asarray(all_pairs)))
        summary = root_cause_summary(debris, pairs[0], inspect(debris))
        self.assertGreater(summary["intersection_pairs"]["flat_shell_pairs"], 0)
        self.assertIn("remove_flat_shells", summary["summary"])

    def test_repeated_removal_stops_when_intersections_stop_falling(self):
        start = build_family("overlapping_shells")
        sequence = [build_family("crossing_sheets"), sphere(1), sphere(1)]
        calls = []

        def run(mesh):
            calls.append(mesh)
            return sequence[len(calls) - 1]

        result = _repeat_remove_self_intersections(run, start)
        self.assertEqual(inspect(result).self_intersections, 0)
        self.assertEqual(len(calls), 3)

        calls.clear()
        start = build_family("overlapping_shells")
        sequence[:] = [build_family("crossing_sheets"), build_family("overlapping_shells")]

        def worse(mesh):
            calls.append(mesh)
            return sequence[len(calls) - 1]

        result = _repeat_remove_self_intersections(worse, start)
        self.assertEqual(inspect(result).self_intersections, 4)
        self.assertEqual(len(calls), 2)

    def test_orient_min_conflict_never_worsens_any_corpus_family(self):
        for name in DEFECT_FAMILIES:
            with self.subTest(family=name):
                mesh = build_family(name)
                before = inspect(mesh)
                if not before.reversed_edges:
                    self.assertEqual(defects(orient_min_conflict(mesh)), defects(mesh))
                    continue
                repaired = orient_min_conflict(mesh)
                after = inspect(repaired)
                self.assertLessEqual(after.reversed_edges, before.reversed_edges)
                self.assertEqual(after.open_edges, before.open_edges)
                self.assertEqual(after.self_intersections, before.self_intersections)
                self.assertEqual(len(repaired.faces), len(mesh.faces))
                np.testing.assert_array_equal(repaired.points, mesh.points)


if __name__ == "__main__":
    unittest.main()
