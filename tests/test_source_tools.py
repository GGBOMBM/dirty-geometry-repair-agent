import asyncio
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, patch

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_mesh_repair import FACES, POINTS

from agents.executor import ChatExecutor
from agents.planner import ChatPlanner, PlannerConfig
from agents.workflow import RepairRun
from geometry.mesh import Mesh, inspect
from mcp_servers.extensions import Recipe
from mcp_servers.source_tools import SourceSandbox, _decode_mesh, _run_bounded
from storage.journal import Journal
from storage.snapshots import Snapshots

IMAGE = "sha256:" + "a" * 64
SOURCE = {
    "language": "python",
    "purpose": "Close a convex tetrahedron using its hull",
    "code": """from scipy.spatial import ConvexHull
import trimesh
def repair(points, faces):
    hull = trimesh.Trimesh(points, ConvexHull(points).simplices, process=False)
    hull.fix_normals()
    return hull.vertices, hull.faces
""",
}


class SourceToolTests(unittest.TestCase):
    def test_source_shape_is_versioned_and_available_only_with_an_image(self):
        proposal = {"source_tool": SOURCE}
        with self.assertRaisesRegex(ValueError, "sandbox image"):
            Recipe.parse(proposal)
        recipe = Recipe.parse(proposal, source_image=IMAGE)
        self.assertEqual(recipe.payload(), proposal)
        self.assertNotIn("code", recipe.description()["source_tool"])
        self.assertNotEqual(recipe.name, Recipe.parse(proposal, source_image="sha256:" + "b" * 64).name)

    def test_invalid_proposal_names_the_fields_and_limits_without_echoing_source(self):
        proposal = {"source_tool": {**SOURCE, "language": "C++", "code": "marker" * 2100,
                                    "purpose": "a" * 251}}
        with self.assertRaises(ValueError) as caught:
            Recipe.parse(proposal, source_image=IMAGE)
        message = str(caught.exception)
        for expected in ("source_tool.language", "source_tool.code", "12000", "source_tool.purpose", "250"):
            self.assertIn(expected, message)
        self.assertNotIn("marker", message)

    def test_python_runner_can_use_unregistered_dependency_functions(self):
        request = {**SOURCE, "points": POINTS.tolist(), "faces": FACES[:-1].tolist()}
        response = subprocess.run([sys.executable, "-m", "mcp_servers.source_sandbox.runner"],
                                  input=json.dumps(request).encode(), capture_output=True, check=True, timeout=20)
        self.assertEqual(inspect(_decode_mesh(response.stdout)).tier, 2)

    def test_host_only_sends_source_and_mesh_into_a_restricted_container(self):
        sandbox = SourceSandbox(("docker", "--context", "default"), IMAGE)
        recipe = Recipe.parse({"source_tool": SOURCE}, source_image=IMAGE)
        result = json.dumps({"points": POINTS.tolist(), "faces": FACES.tolist()}).encode()
        with patch("mcp_servers.source_tools._run_bounded", return_value=result) as launch:
            self.assertEqual(inspect(sandbox.run(recipe, Mesh(POINTS, FACES[:-1]), 8)).tier, 2)
        command, incoming, _ = launch.call_args.args
        self.assertTrue({"--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                         "--user=65534:65534", "--pull=never"} <= set(command))
        self.assertNotIn("--volume", command)
        self.assertNotIn("--mount", command)
        self.assertNotIn("--env", command)
        self.assertEqual(set(json.loads(incoming)), {"language", "code", "points", "faces"})

    def test_host_rejects_bad_mesh_and_limits_output(self):
        for face in ([0, 1, 4], [0, 1, -1], [0, 1, 2.5]):
            with self.subTest(face=face), self.assertRaisesRegex(ValueError, "invalid triangle mesh"):
                _decode_mesh(json.dumps({"points": POINTS.tolist(), "faces": [face]}).encode())
        with patch("mcp_servers.source_tools.MAX_WIRE", 128), self.assertRaisesRegex(RuntimeError, "output limit"):
            _run_bounded([sys.executable, "-c", "print('x' * 20000)"], b"", 10)

    def test_source_extension_is_a_snapshot_scoped_mcp_tool(self):
        async def list_and_reject(params, recipe_name):
            async with asyncio.timeout(20), stdio_client(params) as (recv, send), ClientSession(recv, send) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                self.assertEqual([tool.name for tool in tools], [recipe_name])
                self.assertIn("artifact", tools[0].inputSchema["properties"])
                result = await session.call_tool(recipe_name, {"artifact": "another-snapshot"})
                self.assertTrue(result.isError)
                self.assertIn("approved input snapshot", result.content[0].text)

        proposal = {"source_tool": SOURCE}
        recipe = Recipe.parse(proposal, source_image=IMAGE)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            snapshots = Snapshots(path / "objects")
            artifact = snapshots.save(Mesh(POINTS, FACES[:-1]))
            recipe_file = path / "recipe.json"
            recipe_file.write_text(json.dumps(proposal), encoding="utf-8")
            params = StdioServerParameters(command=sys.executable, args=[
                "-m", "mcp_servers.extension_worker", str(snapshots.root), artifact,
                "--recipe-file", str(recipe_file), "--source-image", IMAGE,
                "--native-dir", str(path / "no-native"),
            ])
            asyncio.run(list_and_reject(params, recipe.name))

    def test_planner_source_tool_is_registered_only_after_probe_and_review(self):
        sandbox = SourceSandbox(("docker", "--context", "default"), IMAGE, "SciPy and Trimesh")
        config = PlannerConfig("http://localhost:1/v1", "test-model", "test-key", max_calls=1)
        planner, executor = ChatPlanner(config), ChatExecutor(config)
        proposal = {"source_tool": SOURCE}
        recipe = Recipe.parse(proposal, source_image=IMAGE)

        def plan(_prompt, context):
            self.assertEqual(context["source_tool_environment"]["libraries"], "SciPy and Trimesh")
            return {"actions": [], "root_cause": "Test scenario root cause", "diagnosis": "A missing triangular face", "reason": "Reconstruct the hull",
                    "extension": proposal}

        def dispatch(_prompt, context):
            tool = context["proposed_tools"][recipe.name]
            self.assertNotIn("code", tool["source_tool"])
            self.assertEqual(tool["verified_geometry"]["tier"], 2)
            return {"action": recipe.name, "reason": "The independently checked candidate closes the hull"}

        with tempfile.TemporaryDirectory() as directory, closing(sqlite3.connect(":memory:")) as db:
            base = Path(directory)
            snapshots = Snapshots(base / "objects")
            closed = snapshots.save(Mesh(POINTS, FACES))
            source = snapshots.save(Mesh(POINTS, FACES[:-1]))
            run = RepairRun(Journal(db), snapshots, 2, 4, 30, None, native_dir=base / "no-native",
                            model_planner=planner, model_executor=executor, source_sandbox=sandbox)
            probe = AsyncMock(return_value={"artifact": closed, "version": recipe.version})
            with patch.object(run.executor, "probe_extension", probe), patch.object(
                planner, "complete", side_effect=plan
            ), patch.object(executor, "complete", side_effect=dispatch):
                winner, _ = asyncio.run(run.search(source, "open tetrahedron"))
            probe.assert_awaited_once_with(recipe, source, source_image=IMAGE)
            self.assertIsNotNone(winner)
            self.assertEqual(winner.trace[-1]["extension"], proposal)
