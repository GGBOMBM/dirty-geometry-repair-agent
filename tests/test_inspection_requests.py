"""A valid inspection request must be accepted and a refused one must say why."""

import asyncio
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from agents.executor import ChatExecutor
from agents.extensions import MAX_PROPOSALS
from agents.observations import inspect_snapshot
from agents.planner import MAX_INSPECTED_REGIONS, ChatPlanner, InspectRegions, PlannerConfig, PlannerError
from agents.workflow import RepairRun
from geometry.localize import localize
from geometry.mesh import Mesh
from geometry.neighborhood import neighborhood, verify_patch
from storage.journal import Journal
from storage.snapshots import Snapshots

REGIONS = [{"region_id": f"R{index}", "kind": "intersection", "face_count": 2} for index in range(1, 11)]
CONTEXT = {
    "inspection_available": ["intersection"],
    "observations_left": 1,
    "remaining_model_calls": 3,
    "local_analysis": {"regions": REGIONS},
}


def plan_request(reply, context=None):
    planner = ChatPlanner(PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=4))
    with patch.object(planner, "complete", return_value=reply):
        return planner.make_plan([], {**CONTEXT, **(context or {})})


class InspectionRequestTests(unittest.TestCase):
    def test_an_inspection_may_accompany_reason_and_diagnosis(self):
        """A reply that carries a reason next to the request is still a request."""
        actions, reason, diagnosis, request = plan_request({
            "inspect": {"kind": "intersection"},
            "actions": [],
            "root_cause": "Test scenario root cause", "diagnosis": "Need the crossing regions",
            "reason": "Look at the remaining pairs before choosing a repair.",
        })
        self.assertEqual((actions, reason, diagnosis), ([], "", ""))
        self.assertEqual(request.kind, "intersection")

    def test_kind_and_region_ids_may_be_combined(self):
        request = plan_request({"inspect": {"kind": "intersection", "region_ids": ["R1", "R2"]}})[3]
        self.assertEqual((request.kind, request.region_ids), ("intersection", ["R1", "R2"]))

    def test_kind_with_an_empty_id_list_is_not_a_conflict(self):
        request = plan_request({"inspect": {"kind": "intersection", "region_ids": []}})[3]
        self.assertEqual(request.kind, "intersection")
        self.assertEqual(request.region_ids, [])

    def test_an_unknown_kind_lists_the_available_ones(self):
        with self.assertRaises(PlannerError) as caught:
            plan_request({"inspect": {"kind": "self_intersection"}})
        self.assertIn("intersection", str(caught.exception))
        self.assertIn("available kinds", str(caught.exception))

    def test_a_used_up_observation_budget_is_named(self):
        with self.assertRaises(PlannerError) as caught:
            plan_request({"inspect": {"kind": "intersection"}},
                         {"observations_left": 0, "inspection_available": None})
        self.assertIn("observation budget", str(caught.exception))
        self.assertIn("evidence", str(caught.exception))

    def test_the_last_model_call_cannot_request_an_observation(self):
        with self.assertRaises(PlannerError) as caught:
            plan_request({"inspect": {"kind": "intersection"}},
                         {"remaining_model_calls": 1, "inspection_available": None})
        self.assertIn("model call budget", str(caught.exception))

    def test_too_many_region_ids_say_the_limit(self):
        too_many = [f"R{index}" for index in range(1, MAX_INSPECTED_REGIONS + 2)]
        with self.assertRaises(PlannerError) as caught:
            plan_request({"inspect": {"region_ids": too_many}})
        self.assertIn(str(MAX_INSPECTED_REGIONS), str(caught.exception))

    def test_a_malformed_inspection_is_rejected_with_the_expected_shape(self):
        with self.assertRaises(PlannerError) as caught:
            plan_request({"inspect": {"region_ids": ["not-an-id"]}})
        self.assertIn('{"inspect"', str(caught.exception))

    def test_a_malformed_inspection_names_the_rejected_field(self):
        with self.assertRaises(PlannerError) as caught:
            plan_request({"inspect": {"face_ids": [1, 2, 3, 4, 5]}})
        self.assertIn("face_ids:", str(caught.exception))


class ObservationToolTests(unittest.TestCase):
    def test_snapshot_queries_reach_regions_beyond_the_preview(self):
        points = np.array([[3 * i + x, y, 0.] for i in range(28) for x, y in ((0, 0), (1, 0), (0, 1))])
        mesh = Mesh(points, np.arange(84).reshape(-1, 3))
        pairs = [(0, 1)]
        analysis = localize(mesh, pairs, 1)
        self.assertEqual(analysis["regions"][-1]["region_id"], "R24")
        request = InspectRegions(kind="intersection")
        observation = asyncio.run(inspect_snapshot(request, analysis, mesh, pairs))
        self.assertEqual([region["region_id"] for region in observation["regions"]], ["R29"])
        request = InspectRegions(kind="boundary", offset=24)
        observation = asyncio.run(inspect_snapshot(request, analysis, mesh, pairs))
        self.assertEqual(observation["matching_regions"], 28)
        self.assertEqual(len(observation["regions"]), 4)
        self.assertIsNone(observation["next_offset"])

    def test_patch_guard_rejects_outside_edits_and_accepts_local_edits(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.],
                           [3., 0., 0.], [4., 0., 0.], [3., 1., 0.]])
        faces = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [5, 6, 7]])
        mesh = Mesh(points, faces)
        patch = neighborhood(mesh, [(0, 2)], [], [0, 1], 0)
        self.assertEqual(patch["face_ids"], [0, 1, 2])
        self.assertEqual(patch["sampled_intersections"], [[0, 2]])
        verify_patch(mesh, Mesh(points, faces[[0, 1, 3]]), patch)
        moved = points.copy()
        moved[5, 0] += .1
        with self.assertRaisesRegex(ValueError, "protected vertex"):
            verify_patch(mesh, Mesh(moved, faces), patch)
        with self.assertRaisesRegex(ValueError, "outside the observed neighborhood"):
            verify_patch(mesh, Mesh(points, faces[:-1]), patch)

    def test_an_observation_returns_every_requested_region_up_to_the_cap(self):
        request = InspectRegions(kind="intersection")
        observation = asyncio.run(inspect_snapshot(request, {"regions": REGIONS}))
        self.assertEqual(len(observation["regions"]), MAX_INSPECTED_REGIONS)
        self.assertEqual(observation["matching_regions"], len(REGIONS))

    def test_region_ids_select_the_requested_subset(self):
        request = InspectRegions(region_ids=["R9", "R10"])
        observation = asyncio.run(inspect_snapshot(request, {"regions": REGIONS}))
        self.assertEqual([region["region_id"] for region in observation["regions"]], ["R9", "R10"])


class PlannerContextTests(unittest.TestCase):
    def test_the_planner_sees_every_region_and_its_remaining_budgets(self):
        points, faces = [], []
        for index in range(8):
            base = 4.0 * index
            points += [[base, 0, .5], [base + 1, 0, .5], [base, 1, .5],
                       [base + .2, .2, 0], [base + .2, .2, 1], [base + .7, .1, .5]]
            faces += [[6 * index, 6 * index + 1, 6 * index + 2],
                      [6 * index + 3, 6 * index + 4, 6 * index + 5]]
        mesh = Mesh(np.array(points), np.array(faces))
        contexts = []
        planner = ChatPlanner(PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=4))
        executor = ChatExecutor(planner.config)

        def plan(_prompt, context):
            contexts.append(dict(context))
            return {"root_cause": "Test scenario root cause", "diagnosis": "Several crossing pairs", "actions": [], "reason": "Stop for the test"}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "snapshots")
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                            model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan):
                asyncio.run(run.search(snapshots.save(mesh), "many crossings"))
        first = contexts[0]
        self.assertEqual(len(first["local_analysis"]["regions"]), 24)
        self.assertEqual(first["remaining_model_calls"], 4)
        self.assertEqual(first["observations_left"], 2)
        self.assertEqual(first["extension_proposals_left"], MAX_PROPOSALS)


if __name__ == "__main__":
    unittest.main()
