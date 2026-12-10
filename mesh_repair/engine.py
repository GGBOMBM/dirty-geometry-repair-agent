from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import uuid

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import numpy as np

from .geometry import Diagnostics, Mesh, Snapshots, inspect
from .tools import tool_versions


VALIDATOR = "surface-v1"


def run_tetgen(mesh: Mesh, executable: str, timeout: float) -> dict:
    command = shutil.which(executable)
    if command is None:
        return {"status": "unavailable", "error": f"TetGen executable not found: {executable}"}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.smesh"
        with path.open("w", encoding="ascii") as file:
            file.write(f"{len(mesh.points)} 3 0 0\n")
            for index, point in enumerate(mesh.points, 1):
                file.write(f"{index} " + " ".join(format(x, ".17g") for x in point) + "\n")
            file.write(f"{len(mesh.faces)} 0\n")
            for face in mesh.faces:
                file.write("3 " + " ".join(str(i + 1) for i in face) + "\n")
            file.write("0\n0\n")
        try:
            result = subprocess.run([command, "-p", path.name], cwd=directory, capture_output=True,
                                    text=True, errors="replace", timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"status": "error", "error": str(exc)}
        tetrahedra = 0
        element_file = path.with_suffix(".1.ele")
        if result.returncode == 0 and element_file.is_file():
            try:
                with element_file.open(encoding="ascii") as file:
                    tetrahedra = int(file.readline().split()[0])
            except (IndexError, ValueError):
                pass
        with Path(command).open("rb") as file:
            binary_hash = hashlib.file_digest(file, "sha256").hexdigest()
        return {
            "status": "passed" if result.returncode == 0 and tetrahedra > 0 else "rejected",
            "arguments": ["-p"], "binary": command, "binary_sha256": binary_hash,
            "returncode": result.returncode, "tetrahedra": tetrahedra,
            "stdout": result.stdout[-12000:], "stderr": result.stderr[-12000:],
        }


def fingerprint(d: Diagnostics) -> np.ndarray:
    defects = np.array([d.degenerate_faces, d.duplicate_faces, d.open_edges, d.reversed_edges,
                        d.nonmanifold_edges, d.self_intersections], dtype=float)
    vector = np.r_[(defects > 0) * 2, np.log1p(defects * 100 / max(d.faces, 1)),
                   np.log1p(d.faces) / 5]
    return vector / np.linalg.norm(vector)


class Journal:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, source TEXT, target INTEGER,
                status TEXT, winner INTEGER, source_run TEXT, source_node INTEGER
            );
            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY, run_id TEXT, parent INTEGER, artifact TEXT,
                action TEXT, status TEXT, report TEXT
            );
            CREATE TABLE IF NOT EXISTS cases (
                run_id TEXT PRIMARY KEY, tier INTEGER, vector TEXT, trace TEXT, validator TEXT
            );
        """)

    def node(self, run, parent, artifact, action, status, report) -> int:
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO nodes (run_id,parent,artifact,action,status,report) VALUES (?,?,?,?,?,?)",
                (run, parent, artifact, action, status, json.dumps(report)),
            )
        return cursor.lastrowid

    def retrieve(self, root, tier, versions) -> list:
        vector = fingerprint(root)
        candidates = []
        for run, stored, trace in self.db.execute(
            "SELECT run_id, vector, trace FROM cases WHERE tier>=? AND validator=?", (tier, VALIDATOR)
        ):
            actions = json.loads(trace)
            if not actions or any(versions.get(a["name"]) != a["version"] for a in actions):
                continue
            previous = np.array(json.loads(stored))
            if not np.array_equal(previous[:6] > 0, vector[:6] > 0):
                continue
            similarity = float(previous @ vector)
            if similarity >= 0.85:
                candidates.append((similarity, run, actions))
        return sorted(candidates, key=lambda case: (-case[0], case[1]))[:3]


class ExecutionAgent:
    def __init__(self, snapshots: Snapshots, timeout: float):
        self.snapshots = snapshots
        self.timeout = timeout

    async def execute(self, action: str, artifact: str) -> dict:
        parameters = StdioServerParameters(
            command=sys.executable, args=["-m", "mesh_repair.worker", str(self.snapshots.root)],
        )
        async with asyncio.timeout(self.timeout):
            async with stdio_client(parameters) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    response = await session.call_tool(action, {"artifact": artifact})
        if response.isError or not response.structuredContent:
            raise RuntimeError(str(response.content))
        return response.structuredContent


@dataclass
class Node:
    id: int
    artifact: str
    diagnostics: Diagnostics
    trace: list[dict]
    tier: int


class PlanningAgent:
    def actions(self, d: Diagnostics) -> list[str]:
        actions = []
        if d.degenerate_faces or d.duplicate_faces or d.open_edges or d.self_intersections:
            actions.append("cleanup")
        if d.reversed_edges:
            actions.append("orient")
        if d.nonmanifold_edges and d.open_edges:
            actions.append("remove_flaps")
        if d.open_edges:
            actions.append("fill_small_holes")
        if d.self_intersections and not (d.open_edges or d.reversed_edges or d.nonmanifold_edges):
            actions.append("manifold_union_components")
        actions.append("manifold_merge")
        return actions

    def priority(self, node: Node) -> tuple:
        d = node.diagnostics
        return (-node.tier, d.self_intersections, d.nonmanifold_edges, d.open_edges,
                d.reversed_edges, d.degenerate_faces + d.duplicate_faces, len(node.trace))


class RepairRun:
    def __init__(self, journal, snapshots, target, budget, timeout, tetgen, max_depth=8):
        self.journal = journal
        self.snapshots = snapshots
        self.target = target
        self.budget = budget
        self.timeout = timeout
        self.tetgen = tetgen
        self.max_depth = max_depth
        self.id = uuid.uuid4().hex
        self.executor = ExecutionAgent(snapshots, timeout)
        self.planner = PlanningAgent()
        self.attempts = {}
        self.versions = tool_versions()
        self.diagnostics = {}
        self.replayed_case = None

    def validate(self, artifact: str) -> tuple[Diagnostics, int, dict | None]:
        if artifact not in self.diagnostics:
            mesh = self.snapshots.load(artifact)
            diagnostics = inspect(mesh)
            tier, tetgen = diagnostics.tier, None
            if tier == 2 and self.target == 3:
                tetgen = run_tetgen(mesh, self.tetgen, self.timeout)
                tier = 3 if tetgen["status"] == "passed" else 2
            self.diagnostics[artifact] = diagnostics, tier, tetgen
        return self.diagnostics[artifact]

    def record(self, parent, artifact, action, source, trace) -> Node:
        d, tier, tetgen = self.validate(artifact)
        status = "accepted" if tier >= self.target else "candidate"
        node_id = self.journal.node(self.id, parent, artifact, action, status,
                                    {"geometry": d.report(), "tetgen": tetgen, "tier": tier,
                                     "source": source, "validator": VALIDATOR,
                                     "tool_version": trace[-1]["version"] if action else None})
        return Node(node_id, artifact, d, trace, tier)

    async def step(self, parent: Node, action: str, source: str) -> Node | None:
        key = (parent.artifact, action)
        if key in self.attempts:
            cached = self.attempts[key]
            if cached and cached.id != parent.id:
                new_trace = [*parent.trace, {"name": action, "version": self.versions[action]}]
                return self.record(parent.id, cached.artifact, action, source, new_trace)
            return None
        if len(self.attempts) >= self.budget:
            return None
        self.attempts[key] = None
        try:
            result = await self.executor.execute(action, parent.artifact)
            version = result["version"]
            if version != self.versions[action]:
                raise RuntimeError(f"Unexpected tool version: {version}")
            artifact = result["artifact"]
            if artifact == parent.artifact:
                self.journal.node(self.id, parent.id, artifact, action, "no_change",
                                  {"source": source, "tool_version": version})
                return None
            trace = [*parent.trace, {"name": action, "version": version}]
            node = self.record(parent.id, artifact, action, source, trace)
        except Exception as exc:
            self.journal.node(self.id, parent.id, None, action, "failed",
                              {"source": source, "tool_version": self.versions[action],
                               "error": f"{type(exc).__name__}: {exc}"})
            return None
        self.attempts[key] = node
        return node

    async def search(self, artifact: str, source: str, origin=None) -> tuple[Node | None, Node]:
        with self.journal.db:
            self.journal.db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                                    (self.id, source, self.target, "running", None, *(origin or (None, None))))
        root = self.record(None, artifact, None, "input", [])
        if root.tier >= self.target:
            return root, root
        frontier = [(self.planner.priority(root), root.id, root)]
        best = root

        def enqueue(node):
            nonlocal best
            rank = self.planner.priority(node)
            if rank < self.planner.priority(best):
                best = node
            heapq.heappush(frontier, (rank, node.id, node))

        for _, case_id, actions in self.journal.retrieve(root.diagnostics, self.target, self.versions):
            current = root
            for action in actions[:self.max_depth]:
                node = await self.step(current, action["name"], f"case:{case_id}")
                if node is None:
                    break
                if node.tier >= self.target:
                    self.replayed_case = case_id
                    return node, root
                enqueue(node)
                current = node
        explored = {}
        while frontier and len(self.attempts) < self.budget:
            _, _, parent = heapq.heappop(frontier)
            depth = len(parent.trace)
            if depth >= self.max_depth or explored.get(parent.artifact, self.max_depth) <= depth:
                continue
            explored[parent.artifact] = depth
            children = []
            for action in self.planner.actions(parent.diagnostics):
                node = await self.step(parent, action, "planner")
                if node is not None:
                    if node.tier >= self.target:
                        return node, root
                    children.append(node)
                    enqueue(node)
            # Explore the best child immediately while retaining alternative ancestors/children.
            if children:
                child = min(children, key=self.planner.priority)
                if self.planner.priority(child) < self.planner.priority(parent):
                    heapq.heappush(frontier, ((-4,), child.id, child))
        return None, best

    def finish(self, status: str, winner: Node | None = None, root: Node | None = None):
        with self.journal.db:
            self.journal.db.execute("UPDATE runs SET status=?, winner=? WHERE id=?",
                                    (status, winner.id if winner else None, self.id))
            if status == "accepted" and winner.trace:
                self.journal.db.execute("INSERT INTO cases VALUES (?,?,?,?,?)",
                                        (self.id, winner.tier, json.dumps(fingerprint(root.diagnostics).tolist()),
                                         json.dumps(winner.trace), VALIDATOR))
