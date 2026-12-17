import asyncio
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import meshio
import numpy as np
from test_mesh_repair import FACES, POINTS

from agents.executor import ChatExecutor, ExecutionAgent
from agents.planner import ChatPlanner, InspectRegions, PlannerConfig, PlannerError
from agents.workflow import RepairRun
from geometry.mesh import Mesh, inspect
from geometry.planar_caps import horizontal_patch_replacements, planar_cap_replacements
from mcp_servers.extensions import Recipe, boundary_matches
from storage.journal import Journal
from storage.snapshots import Snapshots
from storage.tool_trials import evaluate, evaluate_pending


def split_seam() -> Mesh:
    points = np.vstack((POINTS, POINTS[FACES[-1]] + 1e-7))
    return Mesh(points, np.vstack((FACES[:-1], [[4, 5, 6]])))


def overlapping_base() -> Mesh:
    xy = np.array([[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]])
    points = np.vstack((np.column_stack((xy, np.zeros(6))), np.column_stack((xy, np.ones(6)))))
    base = [(1, (j + 1) % 6, j % 6) for j in range(2, 6)]
    top = np.array([[0, 1, 3], [1, 2, 3], [0, 3, 5], [3, 4, 5]]) + 6
    wall = [(i, (i + 1) % 6, (i + 1) % 6 + 6) for i in range(6)]
    wall += [(i, (i + 1) % 6 + 6, i + 6) for i in range(6)]
    return Mesh(points, np.vstack((base, top, wall)))


class ToolExtensionTests(unittest.TestCase):
    def test_observed_scope_binds_a_real_mcp_trial_without_publishing_it(self):
        mesh = Mesh(np.vstack((POINTS, POINTS[FACES[-1]])), np.vstack((FACES[:-1], [[4, 5, 6]])))
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "snapshots")
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / "no-native")

            async def exercise():
                parent = run.record(None, snapshots.save(mesh), None, "input", [])
                analysis = run.analyze_node(parent, run.localize_node(parent))
                state = await run.observe_plan({"parent": parent, "analysis": analysis,
                                                "inspection_request": InspectRegions(face_ids=[0, 1, 2, 3], rings=0)})
                scope = state["observations"][0]["local_scope"]
                name = await run.stage_extension(parent, {
                    "local_scope": scope, "steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}],
                })
                self.assertIsNotNone(name, run.feedback)
                node = await run.step(parent, name, "test")
                self.assertEqual(node.tier, 2)
                self.assertTrue(node.trace[-1]["snapshot_scoped"])
                self.assertEqual(run.journal.tools.list(), [])

            asyncio.run(exercise())

    def test_planner_composes_five_steps_with_flap_removal_and_manifold(self):
        faces = FACES[:-1].copy()
        faces[-1] = faces[-1, ::-1]
        points = np.vstack((POINTS, [[.5, -1e-5, 0.], [.50001, .50001, 0.]]))
        mesh = Mesh(points, np.vstack((faces, [[1, 0, 4], [2, 1, 5]])))
        ops = ["cleanup", "remove_flaps", "orient", "fill_small_holes", "manifold_merge"]
        proposal = {"steps": [{"op": op} for op in ops]}
        recipe = Recipe.parse(proposal, {})
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)

        def plan(_prompt, context):
            self.assertEqual(context["extension_max_steps"], 5)
            self.assertTrue(set(ops) <= context["extension_operators"].keys())
            self.assertNotIn("occ_shape_fix", context["extension_operators"])
            return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "A shell with attached flaps, a missing face and winding conflicts",
                    "reason": "Remove flaps, orient the remaining faces and close the hole.", "extension": proposal}

        def dispatch(_prompt, context):
            self.assertEqual(context["proposed_tools"][recipe.name]["verified_geometry"]["tier"], 2)
            return {"action": recipe.name, "reason": "Verified a closed shell after removal"}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "snapshots")
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                            model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan), patch.object(executor, "complete", side_effect=dispatch):
                winner, root = asyncio.run(run.search(snapshots.save(mesh), "tetrahedron with a flap"))
            self.assertIsNotNone(winner)
            self.assertEqual(root.diagnostics.faces, 5)
            self.assertEqual((winner.tier, winner.diagnostics.faces), (2, 4))
            self.assertEqual(winner.trace[-1]["extension"], proposal)
            report, = db.execute("SELECT report FROM agent_events WHERE stage = 'extension_registered'").fetchone()
            self.assertEqual(json.loads(report)["step_face_losses"], {"remove_flaps": 2})

    def test_recipe_unions_crossing_components_but_refuses_disjoint_shells(self):
        recipe = Recipe.parse({"steps": [{"op": "orient"}, {"op": "manifold_union_components"}]}, {})
        faces = np.vstack((FACES, FACES + len(POINTS)))
        crossing = Mesh(np.vstack((POINTS, POINTS + .2)), faces)
        self.assertGreater(inspect(crossing).self_intersections, 0)
        self.assertEqual(inspect(recipe.apply(crossing, {})).tier, 2)
        disjoint = Mesh(np.vstack((POINTS, POINTS + 2)), faces)
        with self.assertRaisesRegex(ValueError, r"Recipe step 2 .*crossing between closed shells"):
            recipe.apply(disjoint, {})

    def test_planner_synthesizes_an_oblique_patch_program(self):
        original = overlapping_base()
        points = original.points.copy()
        points[:, 2] += 0.5 * points[:, 0]
        mesh = Mesh(points, original.faces)
        self.assertGreater(inspect(mesh).self_intersections, 0)
        self.assertEqual(list(planar_cap_replacements(mesh)), [])
        self.assertEqual(list(horizontal_patch_replacements(mesh)), [])
        proposal = {'program': [
            {'id': 'patches', 'op': 'select_coplanar', 'direction': 'oblique', 'max_patches': 2},
            {'id': 'rims', 'op': 'extract_rims', 'source': 'patches'},
            {'id': 'patch', 'op': 'triangulate', 'source': 'rims'},
            {'id': 'result', 'op': 'replace_faces', 'source': 'patch'},
        ]}
        recipe = Recipe.parse(proposal)
        config = PlannerConfig('http://localhost:1/v1', 'test-model', 'test-key', max_calls=3)
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        first_program = {'program': [{**proposal['program'][0], 'direction': 'horizontal'}, *proposal['program'][1:]]}

        def plan(_prompt, context):
            self.assertIn('select_coplanar', context['program_operators'])
            self.assertEqual(context['extension_evidence']['surface_program_patches'][0]['orientation'], 'oblique')
            feedback = context['feedback']
            if feedback:
                self.assertEqual(feedback[-1]['failure_code'], 'no_selected_patches')
            return {'actions': [], 'reason': 'Compose a patch-selection and retriangulation program',
                    'root_cause': 'Test scenario root cause', 'diagnosis': 'An oblique patch overlaps itself', 'extension': proposal if feedback else first_program}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            base = Path(directory)
            snapshots = Snapshots(base / 'snapshots')
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / 'no-native',
                            model_planner=planner, model_executor=executor, economy=True)
            with patch.object(planner, 'complete', side_effect=plan), patch.object(
                executor, 'complete', return_value={'action': recipe.name, 'reason': 'Verified program'}
            ):
                winner, root = asyncio.run(run.search(snapshots.save(mesh), 'oblique overlap'))
            self.assertEqual(winner.tier, 2)
            self.assertEqual(winner.trace[-1]['extension'], recipe.payload())
            self.assertEqual(run.extension_proposals, 2)
            exported = snapshots.load(winner.artifact)
            np.testing.assert_array_equal(exported.points, mesh.points)
            np.testing.assert_array_equal(exported.faces[4:], mesh.faces[4:])
            run.finish('accepted', winner, root)
            log = json.loads(db.execute('SELECT trace FROM cases').fetchone()[0])
            self.assertEqual(Recipe.parse(log[-1]['extension']).version, recipe.version)

    def test_planner_reconsiders_verified_upper_patch_and_creates_tool(self):
        base_mesh = overlapping_base()
        points = base_mesh.points.copy()
        points[:, 2] = 1 - points[:, 2]
        mesh = Mesh(points, base_mesh.faces[:, ::-1].copy())
        self.assertGreater(inspect(mesh).self_intersections, 0)
        self.assertEqual(list(planar_cap_replacements(mesh)), [])
        self.assertEqual([ids for ids, _ in horizontal_patch_replacements(mesh)], [[0, 1, 2, 3]])
        proposal = {'steps': [{'op': 'retriangulate_horizontal_patch'}]}
        recipe = Recipe.parse(proposal)
        config = PlannerConfig('http://localhost:1/v1', 'test-model', 'test-key', max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        contexts = []

        def plan(_prompt, context):
            contexts.append(context)
            expected = mesh.normalized()[mesh.faces[0, 0], 2]
            self.assertAlmostEqual(context['extension_evidence']['horizontal_overlap_patches'][0]['normalized_height'], expected)
            reply = {'actions': [], 'reason': 'Assess the remaining defect', 'root_cause': 'Test scenario root cause', 'diagnosis': 'Overlapping roof'}
            if len(contexts) == 2:
                self.assertEqual(context['feedback'][-1]['status'], 'untried_supported_extension')
                reply['extension'] = proposal
            return reply

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            base = Path(directory)
            snapshots = Snapshots(base / 'snapshots')
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / 'no-native',
                            model_planner=planner, model_executor=executor, economy=True)
            with patch.object(planner, 'complete', side_effect=plan), patch.object(
                executor, 'complete', return_value={'action': recipe.name, 'reason': 'Verified patch'}
            ):
                winner, _ = asyncio.run(run.search(snapshots.save(mesh), 'overlapping roof'))
            self.assertEqual(winner.tier, 2)
            self.assertEqual(winner.trace[-1]['extension'], proposal)
            self.assertEqual(run.extension_proposals, 1)
            np.testing.assert_array_equal(snapshots.load(winner.artifact).points, mesh.points)

    def test_planar_cap_is_local_and_a_malformed_plan_can_retry(self):
        mesh = overlapping_base()
        self.assertGreater(inspect(mesh).self_intersections, 0)
        self.assertEqual([ids for ids, _ in planar_cap_replacements(mesh)], [[0, 1, 2, 3]])
        proposal = {"steps": [{"op": "retriangulate_planar_base"}]}
        recipe = Recipe.parse(proposal)
        repaired = recipe.apply(mesh)
        self.assertEqual(inspect(repaired).tier, 2)
        np.testing.assert_array_equal(repaired.points, mesh.points)
        np.testing.assert_array_equal(repaired.faces[4:], mesh.faces[4:])
        self.assertEqual(list(planar_cap_replacements(repaired)), [])
        planner = ChatPlanner(PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=3))
        executor = ChatExecutor(planner.config)
        contexts = []

        def plan(_prompt, context):
            contexts.append(context.copy())
            if len(contexts) == 1:
                raise PlannerError("model returned an invalid JSON response")
            if len(contexts) == 2:
                return {"inspect": {"kind": "intersection"}}
            return {"root_cause": "Test scenario root cause", "diagnosis": "Overlapping lowest horizontal cap", "actions": [],
                    "reason": "Use the evidence for the cap rim", "extension": proposal}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "snapshots")
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                            model_planner=planner, model_executor=executor)
            with patch.object(planner, "complete", side_effect=plan), patch.object(
                executor, "complete", return_value={"action": recipe.name, "reason": "Verified local cap"}
            ):
                winner, _ = asyncio.run(run.search(snapshots.save(mesh), "overlapping base"))
            self.assertEqual(contexts[0]["extension_evidence"]["planar_base_caps"], 1)
            self.assertIn("invalid JSON", contexts[1]["previous_request_error"])
            self.assertEqual((run.model_calls, run.planner_replies), (3, 2))
            self.assertTrue(contexts[2]['observations'][0]['regions'])
            self.assertEqual(contexts[2]['observations'][0]['regions'][0]['kind'], 'intersection')
            self.assertEqual(winner.tier, 2)

    def test_economy_validates_cap_without_model_calls(self):
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key")
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / 'snapshots')
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / 'no-native',
                            model_planner=planner, model_executor=executor, economy=True)
            with patch.object(planner, 'complete', side_effect=AssertionError('Planner called')), patch.object(
                executor, 'complete', side_effect=AssertionError('Executor called')
            ):
                winner, _ = asyncio.run(run.search(snapshots.save(overlapping_base()), 'overlapping base'))
            self.assertEqual(winner.tier, 2)
            self.assertEqual((run.model_calls, run.executor_model_calls), (0, 0))
            self.assertEqual(run.usage.report()['cost_usd'], 0)

    def test_economy_miss_uses_react_with_a_shared_model_config(self):
        config = PlannerConfig('http://localhost:1/v1', 'test-model', 'test-key')
        planner = ChatPlanner(config)
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            base = Path(directory)
            snapshots = Snapshots(base / 'snapshots')
            run = RepairRun(Journal(db), snapshots, 2, 3, 30, None, native_dir=base / 'no-native',
                            model_planner=planner, economy=True)

            def plan(_prompt, context):
                self.assertEqual(context['economy_result']['route'], 'react')
                self.assertEqual(context['economy_result']['after']['open_edges'], 3)
                if not context.get('observations'):
                    return {'inspect': {'kind': 'boundary'}}
                self.assertEqual(context['observations'][0]['regions'][0]['kind'], 'boundary')
                return {'root_cause': 'Test scenario root cause', 'diagnosis': 'Open triangular boundary', 'actions': ['fill_small_holes'],
                        'reason': 'The inspection confirms a fillable loop'}

            with patch.object(planner, 'complete', side_effect=plan), patch.object(
                run.model_executor, 'complete', return_value={'action': 'fill_small_holes', 'reason': 'Verified loop'}
            ), patch.object(planner, 'rank', side_effect=AssertionError('Legacy planner called')):
                original = snapshots.save(Mesh(POINTS, FACES[:-1]))
                winner, _ = asyncio.run(run.search(original, 'open tetrahedron'))
            self.assertIs(run.model_executor.config, config)
            self.assertEqual(winner.tier, 2)
            self.assertEqual((run.model_calls, run.executor_model_calls), (2, 1))
            self.assertEqual([stage for stage, in db.execute('SELECT stage FROM agent_events ORDER BY id')],
                             ['economy', 'economy_fallback', 'case_hints', 'context_size',
                              'planner_observation', 'context_size', 'planner', 'context_size',
                              'executor_dispatch', 'executor_feedback'])

    def test_economy_miss_without_planner_preserves_the_input(self):
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            base = Path(directory)
            snapshots = Snapshots(base / 'snapshots')
            journal = Journal(db)
            run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / 'no-native', economy=True)
            with patch.object(journal, 'retrieve', side_effect=AssertionError('Case replay called')):
                original = snapshots.save(Mesh(POINTS, FACES[:-1]))
                winner, best = asyncio.run(run.search(original, 'open tetrahedron'))
            self.assertIsNone(winner)
            self.assertEqual(best.artifact, original)
            self.assertEqual(run.economy_fallback['route'], 'planner_unconfigured')
            self.assertFalse(run.attempts)

    def test_economy_spent_tool_budget_preserves_partial_repair(self):
        config = PlannerConfig('http://localhost:1/v1', 'test-model', 'test-key')
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        base_mesh = overlapping_base()
        faces = base_mesh.faces.copy()
        faces[4] = faces[4, ::-1]
        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(':memory:')) as db:
            base = Path(directory)
            snapshots = Snapshots(base / 'snapshots')
            run = RepairRun(Journal(db), snapshots, 2, 1, 30, None, native_dir=base / 'no-native',
                            model_planner=planner, model_executor=executor, economy=True)
            original = snapshots.save(Mesh(base_mesh.points, faces))
            with patch.object(planner, 'complete', side_effect=AssertionError('Planner called')):
                winner, best = asyncio.run(run.search(original, 'cap and winding conflicts'))
            self.assertIsNone(winner)
            self.assertNotEqual(best.artifact, original)
            self.assertEqual(best.diagnostics.reversed_edges, 0)
            self.assertEqual(run.economy_fallback['route'], 'tool_budget_exhausted')
            self.assertEqual(run.economy_fallback['steps'][0]['action'], 'orient')

    def test_recipe_rejects_builtin_alias_and_untrusted_parameters(self):
        proposals = (
            {"steps": [{"op": "cleanup"}]},
            {"name": "cleanup", "steps": [{"op": "orient"}]},
            {"steps": [{"op": "shell", "cmd": "anything"}]},
            {"steps": [{"op": "weld_boundary_vertices", "tolerance": True}]},
            {"steps": [{"op": "weld_boundary_vertices", "tolerance": 0.001}]},
            {"steps": [{"op": "orient", "script": "anything"}, {"op": "cleanup"}]},
        )
        for proposal in proposals:
            with self.subTest(proposal=proposal), self.assertRaises(ValueError):
                Recipe.parse(proposal)

    def test_weld_requires_opposed_edges_and_unique_neighbors(self):
        mesh = split_seam()
        self.assertEqual(boundary_matches(mesh, 1e-6)[1], 6)
        exact = Mesh(np.vstack((POINTS, POINTS[FACES[-1]])), mesh.faces)
        self.assertEqual(boundary_matches(exact, 1e-6)[1], 6)
        reversed_patch = Mesh(mesh.points, np.vstack((FACES[:-1], [[6, 5, 4]])))
        self.assertEqual(boundary_matches(reversed_patch, 1e-6)[1], 0)
        ambiguous = Mesh(np.vstack((mesh.points, mesh.points[4:] + 1e-8)),
                         np.vstack((mesh.faces, [[7, 8, 9]])))
        self.assertEqual(boundary_matches(ambiguous, 1e-6)[1], 0)

    def test_a_recipe_may_repeat_an_operator_twice_but_not_three_times(self):
        recipe = Recipe.parse({"steps": [{"op": "cleanup"}, {"op": "cleanup"}]}, {})
        self.assertEqual([op for op, _ in recipe.steps], ["cleanup", "cleanup"])
        with self.assertRaisesRegex(ValueError, "at most twice"):
            Recipe.parse({"steps": [{"op": "cleanup"}] * 3}, {})

    def test_validation_feedback_registers_real_mcp_tool_and_executor_adopts_it(self):
        mesh = split_seam()
        self.assertEqual(inspect(mesh).open_edges, 6)
        bad = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-9}]}
        good = {"steps": [{"op": "weld_boundary_vertices", "tolerance": 1e-6}, {"op": "cleanup"}]}
        recipe = Recipe.parse(good)
        self.assertEqual(Recipe.parse(recipe.payload()), recipe)
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=2)
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        calls = []

        def plan(_prompt, context):
            calls.append(context)
            proposal = bad if len(calls) == 1 else good
            return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "A narrow detached seam", "reason": "Weld the matching edges",
                    "extension": proposal}

        def dispatch(_prompt, context):
            self.assertEqual(list(context["proposed_tools"]), [recipe.name])
            proposed = context["proposed_tools"][recipe.name]
            self.assertEqual(proposed["steps"], good["steps"])
            self.assertEqual(proposed["version"], recipe.version)
            self.assertEqual(proposed["verified_geometry"]["open_edges"], 0)
            return {"action": recipe.name, "reason": "Adopt the preflight-validated repair"}

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            snapshots = Snapshots(base / "snapshots")
            with closing(sqlite3.connect(base / "audit.sqlite3")) as connection:
                journal = Journal(connection)
                with patch.object(planner, "complete", side_effect=plan), patch.object(
                    executor, "complete", side_effect=dispatch
                ), patch.object(ExecutionAgent, "execute", side_effect=AssertionError("Unexpected legacy call")):
                    run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                                    model_planner=planner, model_executor=executor)
                    artifact = snapshots.save(mesh)
                    winner, root = asyncio.run(run.search(artifact, "split seam"))
                self.assertEqual(calls[0]["extension_evidence"]["opposite_near_boundary_edges"], 6)
                self.assertIn("did not change the snapshot", calls[1]["feedback"][-1]["reason"])
                self.assertEqual((run.extension_proposals, len(run.attempts)), (2, 1))
                self.assertEqual(winner.tier, 2)
                self.assertEqual(winner.trace, [{"name": recipe.name, "version": recipe.version, "extension": good}])
                self.assertEqual(run.extension_descriptions(winner.artifact, [recipe.name]), {})
                self.assertEqual(root.artifact, artifact)
                self.assertEqual(connection.execute(
                    "SELECT stage FROM agent_events WHERE stage LIKE 'extension_%' ORDER BY id"
                ).fetchall(), [("extension_rejected",), ("extension_registered",)])
                run.finish("accepted", winner, root)
                next_run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                                     model_planner=planner, model_executor=executor)

                def replay_plan(_prompt, context):
                    self.assertNotIn(recipe.name, context["candidate_tools"])
                    hint, = context["case_hints"]
                    self.assertEqual(hint["actions"], [recipe.name])
                    self.assertIn(recipe.name, hint["extension_recipes"])
                    self.assertEqual(hint["portable_actions"], [])
                    self.assertEqual(context["validated_tool_versions"], [])
                    return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "Similar seam", "reason": "Propose a seam repair independently",
                            "extension": good}

                with patch.object(planner, "complete", side_effect=replay_plan), patch.object(
                    executor, "complete", side_effect=dispatch
                ):
                    next_winner, _ = asyncio.run(next_run.search(artifact, "similar seam"))
                self.assertEqual(next_winner.trace, winner.trace)
                self.assertEqual(next_run.extension_proposals, 1)

                candidate, = journal.tools.list()
                self.assertFalse(candidate["active"])
                inputs = []
                pool = base / "held-out"
                pool.mkdir()
                for index in range(3):
                    points = mesh.points.copy()
                    points[4:] += (index + 1) * 3e-8
                    path = pool / f"holdout-{index}.ply"
                    meshio.write(path, meshio.Mesh(points, [("triangle", mesh.faces)]))
                    inputs.append(path)
                config_path = base / "test.toml"
                config_path.write_text("", encoding="utf-8")
                options = SimpleNamespace(candidate=candidate["id"], inputs=inputs, config=config_path,
                                          budget=1, timeout=30, native_dir=base / "no-native", native_wsl=None,
                                          pool=pool, limit=1)
                report, = evaluate_pending(journal.tools, options)["evaluations"]
                self.assertEqual((report["decision"], report["gained"], report["lost"]), ("promoted", 3, 0))
                self.assertTrue(journal.tools.list()[0]["active"])
                self.assertEqual(journal.tools.pending(candidate["validator"]), [])
                self.assertTrue(all(not row["trial"]["model_usage"]["requests"] for row in report["trials"]))
                with self.assertRaisesRegex(ValueError, "duplicates"):
                    evaluate(journal.tools, options)

                def use_released(_prompt, context):
                    self.assertNotIn(recipe.name, context["candidate_tools"])
                    self.assertEqual(context["case_hints"][0]["run_id"], run.id)
                    released, = context["validated_tool_versions"]
                    self.assertEqual(released["candidate_id"], candidate["id"])
                    return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "Similar seam", "reason": "Reuse the released recipe",
                            "extension": released["extension"]}

                released_run = RepairRun(journal, snapshots, 2, 3, 30, None, native_dir=base / "no-native",
                                         model_planner=planner, model_executor=executor)
                with patch.object(planner, "complete", side_effect=use_released), patch.object(
                    executor, "complete", side_effect=dispatch
                ):
                    released_winner, _ = asyncio.run(released_run.search(artifact, "released recipe"))
                self.assertEqual(released_winner.trace, winner.trace)
                self.assertIsNone(journal.tools.rollback(candidate["id"])["restored"])
                self.assertEqual(released_run.released_tools(root, None), [])
                self.assertFalse(journal.tools.list()[0]["active"])


if __name__ == "__main__":
    unittest.main()
