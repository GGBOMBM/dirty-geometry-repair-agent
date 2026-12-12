"""LangGraph workflow for auditable mesh repair."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import heapq
import json
from pathlib import Path
from time import perf_counter
from typing import TypedDict
import uuid

from langgraph.graph import END, START, StateGraph

from geometry.localize import localize
from geometry.mesh import Diagnostics, inspect
from geometry.tetgen import run_tetgen
from mcp_servers.native_backend import DEFAULT_NATIVE_DIR, discover_native
from storage.embedding import BgeM3, diagnosis_text
from mcp_servers.tools import tool_versions
from storage.journal import VALIDATOR, Journal, fingerprint
from storage.snapshots import Snapshots

from .diagnosis import analyze_causes
from .executor import ChatExecutor, ExecutionAgent
from .planner import ChatPlanner, PlannerError


@dataclass
class Node:
    id: int
    artifact: str
    diagnostics: Diagnostics
    trace: list[dict]
    tier: int


class SearchState(TypedDict, total=False):
    root: Node
    best: Node
    winner: Node
    frontier: list[tuple[tuple, int, Node]]
    explored: dict[str, int]
    parent: Node | None
    pending_actions: list[str]
    plan_source: str
    preferred_child: Node | None
    localized: dict
    analysis: dict
    case_hints: list[dict]
    plan_diagnosis: str
    plan_reason: str
    dispatched_action: str | None
    dispatch_reason: str
    result_node: Node | None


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
    def __init__(self, journal: Journal, snapshots: Snapshots, target, budget, timeout, tetgen, max_depth=8,
                 *, model_planner: ChatPlanner | None = None, native_dir: Path = DEFAULT_NATIVE_DIR,
                 native_wsl: str | None = None, semantic: BgeM3 | None = None,
                 model_executor: ChatExecutor | None = None):
        self.journal = journal
        self.snapshots = snapshots
        self.target = target
        self.budget = budget
        self.timeout = timeout
        self.tetgen = tetgen
        self.max_depth = max_depth
        self.id = uuid.uuid4().hex
        self.executor = ExecutionAgent(snapshots, timeout, native_dir, native_wsl)
        self.planner = PlanningAgent()
        self.model_planner = model_planner
        self.model_executor = model_executor
        self.dual_agents = model_planner is not None and model_executor is not None
        self.semantic = semantic
        self.model_calls = 0
        self.planner_replies = 0
        self.executor_model_calls = 0
        self.executor_replies = 0
        self.feedback = []
        self.rejections = {}
        self.attempts = {}
        self.versions = tool_versions()
        self.native_tools = discover_native(native_dir, native_wsl, self.executor.native_timeout)
        self.versions.update({name: tool.version for name, tool in self.native_tools.items()})
        self.diagnostics = {}
        self.intersection_pairs = {}
        self.localizations = {}
        self.replayed_case = None

    def validate(self, artifact: str) -> tuple[Diagnostics, int, dict | None]:
        if artifact not in self.diagnostics:
            mesh = self.snapshots.load(artifact)
            pairs = []
            diagnostics = inspect(mesh, intersection_pairs=pairs)
            self.intersection_pairs[artifact] = pairs
            tier, tetgen = diagnostics.tier, None
            if tier == 2 and self.target == 3:
                tetgen = run_tetgen(mesh, self.tetgen, self.timeout)
                tier = 3 if tetgen["status"] == "passed" else 2
            self.diagnostics[artifact] = diagnostics, tier, tetgen
        return self.diagnostics[artifact]

    def record(self, parent, artifact, action, source, trace, **details) -> Node:
        d, tier, tetgen = self.validate(artifact)
        status = "accepted" if tier >= self.target else "candidate"
        node_id = self.journal.node(self.id, parent, artifact, action, status,
                                    {"geometry": d.report(), "tetgen": tetgen, "tier": tier,
                                     "source": source, "validator": VALIDATOR,
                                     "tool_version": trace[-1]["version"] if action else None, **details})
        return Node(node_id, artifact, d, trace, tier)

    async def step(self, parent: Node, action: str, source: str) -> Node | None:
        key = (parent.artifact, action)
        if key in self.attempts:
            cached = self.attempts[key]
            if cached and cached.id != parent.id:
                new_trace = [*parent.trace, {"name": action, "version": self.versions[action]}]
                return self.record(parent.id, cached.artifact, action, source, new_trace,
                                   reused_node=cached.id)
            return None
        if len(self.attempts) >= self.budget:
            return None
        self.attempts[key] = None
        started = perf_counter()
        try:
            result = await self.executor.execute(action, parent.artifact)
            elapsed_ms = round((perf_counter() - started) * 1000)
            version = result["version"]
            if version != self.versions[action]:
                raise RuntimeError(f"Unexpected tool version: {version}")
            artifact = result["artifact"]
            if artifact == parent.artifact:
                self.journal.node(self.id, parent.id, artifact, action, "no_change",
                                  {"source": source, "tool_version": version, "tool_ms": elapsed_ms})
                return None
            trace = [*parent.trace, {"name": action, "version": version}]
            node = self.record(parent.id, artifact, action, source, trace, tool_ms=elapsed_ms)
        except Exception as exc:
            self.journal.node(self.id, parent.id, None, action, "failed",
                              {"source": source, "tool_version": self.versions[action],
                               "elapsed_ms": round((perf_counter() - started) * 1000),
                               "error": f"{type(exc).__name__}: {exc}"})
            return None
        self.attempts[key] = node
        return node

    def localize_node(self, node: Node) -> dict:
        if node.artifact not in self.localizations:
            self.localizations[node.artifact] = localize(
                self.snapshots.load(node.artifact), self.intersection_pairs[node.artifact],
                node.diagnostics.self_intersections,
            )
        return self.localizations[node.artifact]

    def analyze_node(self, node: Node, localized: dict) -> dict:
        analysis = analyze_causes(localized)
        self.journal.analysis(self.id, node.id, analysis)
        return analysis

    def eligible_actions(self, parent: Node, analysis: dict) -> list[str]:
        d = parent.diagnostics
        actions = self.planner.actions(d)
        seams = analysis["seam_split_count"]
        if not analysis["fillable_boundary_count"] or seams:
            actions = [action for action in actions if action != "fill_small_holes"]
        if seams:
            actions.insert(0, "align_t_junction_seams")
        if not analysis["cross_component_pairs"]:
            actions = [name for name in actions if name != "manifold_union_components"]
        native = []
        if d.tier < 2:
            if d.open_edges and not (d.nonmanifold_edges or d.reversed_edges or d.degenerate_faces):
                if not seams and analysis["boundary_count"] == analysis["cgal_fillable_boundary_count"]:
                    native.append("cgal_fill_holes")
                native.append("occ_sew_faces")
            native.extend(("cgal_repair_soup", "geogram_repair"))
        # Try targeted native tools before the general Manifold fallback.
        index = actions.index("manifold_merge") if "manifold_merge" in actions else len(actions)
        actions[index:index] = [name for name in native if name in self.native_tools]
        return actions

    async def plan_actions(self, parent: Node, analysis: dict) -> tuple[list[str], str]:
        actions = self.eligible_actions(parent, analysis)
        seams = analysis["seam_split_count"]
        model = self.model_planner
        source = "rules"
        reason = (f"{seams} boundary segmentation mismatches: align long and short edges before filling"
                  if seams else "Ordered by localized evidence and tool preconditions")
        if model is not None and actions and self.model_calls < model.config.max_calls:
            self.model_calls += 1
            tetgen = self.validate(parent.artifact)[2]
            context = {
                "target_tier": self.target, "snapshot_node": parent.id,
                "geometry": parent.diagnostics.report(),
                "local_analysis": analysis,
                "tetgen_status": tetgen["status"] if tetgen else None,
                "remaining_tool_calls": self.budget - len(self.attempts),
                "current_trace": [step["name"] for step in parent.trace],
                "recent_steps": self.journal.recent_steps(self.id),
            }
            try:
                ranked, reason = await asyncio.to_thread(model.rank, actions, context)
                actions = [*ranked, *(name for name in actions if name not in ranked)]
                source = "model"
                self.planner_replies += 1
            except PlannerError as exc:
                source, reason = "rules_fallback", str(exc)
        elif model is not None:
            reason = "Model call budget exhausted"
        self.journal.plan(self.id, parent.id, source, actions, reason)
        return actions, source

    async def replay_cases(self, state: SearchState) -> SearchState:
        root, best = state["root"], state["best"]
        frontier = state["frontier"].copy()
        analysis = self.analyze_node(root, self.localize_node(root)) if self.semantic or self.dual_agents else None
        cases = self.journal.retrieve(
            root.diagnostics, self.target, self.versions, semantic=self.semantic, analysis=analysis,
        )
        if self.dual_agents:
            allowed = set(self.eligible_actions(root, analysis))
            hints = [{"run_id": case_id, "similarity": score,
                      "actions": [step["name"] for step in trace]}
                     for score, case_id, trace in cases if trace[0]["name"] in allowed]
            self.journal.agent_event(self.id, root.id, "case_hints", {"cases": hints})
            return {"case_hints": hints}
        for _, case_id, actions in cases:
            current = root
            for action in actions[:self.max_depth]:
                analysis = self.analyze_node(current, self.localize_node(current))
                name = action["name"]
                seams = analysis["seam_split_count"]
                if name == "align_t_junction_seams" and not seams:
                    break
                if seams and name != "align_t_junction_seams":
                    break
                if name == "fill_small_holes" and not analysis["fillable_boundary_count"]:
                    break
                if name == "manifold_union_components" and name not in self.eligible_actions(current, analysis):
                    break
                node = await self.step(current, name, f"case:{case_id}")
                if node is None:
                    break
                if node.tier >= self.target:
                    self.replayed_case = case_id
                    return {"winner": node}
                rank = self.planner.priority(node)
                heapq.heappush(frontier, (rank, node.id, node))
                if rank < self.planner.priority(best):
                    best = node
                current = node
        return {"frontier": frontier, "best": best}

    async def select_snapshot(self, state: SearchState) -> SearchState:
        frontier = state["frontier"].copy()
        explored = state["explored"].copy()
        while frontier and len(self.attempts) < self.budget:
            _, _, parent = heapq.heappop(frontier)
            depth = len(parent.trace)
            if depth >= self.max_depth or (
                not self.dual_agents and explored.get(parent.artifact, self.max_depth) <= depth
            ):
                continue
            explored[parent.artifact] = depth
            return {"frontier": frontier, "explored": explored, "parent": parent}
        return {"frontier": frontier, "parent": None}

    async def locate_defects(self, state: SearchState) -> SearchState:
        return {"localized": self.localize_node(state["parent"])}

    async def analyze_defects(self, state: SearchState) -> SearchState:
        return {"analysis": self.analyze_node(state["parent"], state["localized"])}

    async def plan_snapshot(self, state: SearchState) -> SearchState:
        actions, source = await self.plan_actions(state["parent"], state["analysis"])
        return {"pending_actions": actions, "plan_source": source, "preferred_child": None}

    def remaining_actions(self, parent: Node, analysis: dict) -> list[str]:
        rejected = self.rejections.get(parent.artifact, set())
        return [name for name in self.eligible_actions(parent, analysis)
                if name not in rejected and (parent.artifact, name) not in self.attempts]

    async def plan_with_feedback(self, state: SearchState) -> SearchState:
        parent, analysis = state["parent"], state["analysis"]
        actions = self.remaining_actions(parent, analysis)
        model = self.model_planner
        reason, diagnosis, source = "No untried applicable tool", "", "controller"
        if actions and self.model_calls < model.config.max_calls:
            self.model_calls += 1
            tetgen = self.validate(parent.artifact)[2]
            try:
                actions, reason, diagnosis = await asyncio.to_thread(model.make_plan, actions, {
                    "target_tier": self.target, "snapshot_node": parent.id,
                    "geometry": parent.diagnostics.report(), "local_analysis": analysis,
                    "tetgen_status": tetgen["status"] if tetgen else None,
                    "remaining_tool_calls": self.budget - len(self.attempts),
                    "current_trace": [step["name"] for step in parent.trace],
                    "feedback": self.feedback[-8:], "case_hints": state.get("case_hints", []),
                })
                source = "model"
                self.planner_replies += 1
            except PlannerError as exc:
                self.journal.agent_event(self.id, parent.id, "planner", {
                    "source": "model_error", "error": str(exc),
                })
                raise PlannerError(f"Planner model unavailable: {exc}") from exc
        elif actions:
            reason = "Planner model call budget exhausted"
            actions = []
        self.journal.plan(self.id, parent.id, source, actions, reason)
        self.journal.agent_event(self.id, parent.id, "planner", {
            "source": source, "diagnosis": diagnosis, "actions": actions, "reason": reason,
            "feedback_count": len(self.feedback),
        })
        return {"pending_actions": actions, "plan_source": source,
                "plan_diagnosis": diagnosis, "plan_reason": reason}

    async def dispatch_plan(self, state: SearchState) -> SearchState:
        parent, actions = state["parent"], state["pending_actions"]
        model = self.model_executor
        if self.executor_model_calls >= model.config.max_calls:
            self.journal.agent_event(self.id, parent.id, "executor_dispatch", {
                "source": "controller", "error": "Executor model call budget exhausted",
            })
            raise PlannerError("Executor model call budget exhausted")
        self.executor_model_calls += 1
        try:
            action, reason = await asyncio.to_thread(model.dispatch, actions, {
                "snapshot_node": parent.id, "target_tier": self.target,
                "geometry": parent.diagnostics.report(), "local_analysis": state["analysis"],
                "plan": {"diagnosis": state["plan_diagnosis"], "reason": state["plan_reason"],
                         "actions": actions},
                "latest_feedback": self.feedback[-1] if self.feedback else None,
            })
        except PlannerError as exc:
            self.journal.agent_event(self.id, parent.id, "executor_dispatch", {
                "source": "model_error", "error": str(exc),
            })
            raise PlannerError(f"Executor model unavailable: {exc}") from exc
        self.executor_replies += 1
        self.journal.agent_event(self.id, parent.id, "executor_dispatch", {
            "source": "model", "action": action, "reason": reason,
        })
        return {"dispatched_action": action, "dispatch_reason": reason}

    async def execute_dispatch(self, state: SearchState) -> SearchState:
        action = state["dispatched_action"]
        if action is None:
            return {"result_node": None}
        return {"result_node": await self.step(state["parent"], action, "dual_agent")}

    async def return_feedback(self, state: SearchState) -> SearchState:
        parent, action, result = state["parent"], state["dispatched_action"], state["result_node"]
        if action is None:
            self.rejections.setdefault(parent.artifact, set()).update(state["pending_actions"])
            status, issue, reason = "executor_rejected", "plan_rejected", state["dispatch_reason"]
        else:
            status, report = self.journal.action_outcome(self.id, parent.id, action)
            issue, reason = None, None
            if status == "failed":
                error = report.get("error", "").lower()
                issue = next((tag for text, tag in (
                    ("requires multiple components", "requires_multiple_components"),
                    ("notmanifold", "input_not_manifold"),
                    ("timeout", "tool_timeout"),
                    ("changed the triangular face topology", "triangle_topology_changed"),
                ) if text in error), "tool_error")
            elif status == "no_change":
                issue = "unchanged_snapshot"
            elif result is not None and result.tier < self.target:
                issue = "target_not_met"
        feedback = {"snapshot_node": parent.id, "action": action, "status": status,
                    "issue": issue, "reason": reason, "before": parent.diagnostics.report(),
                    "after": result.diagnostics.report() if result is not None else None,
                    "achieved_tier": result.tier if result is not None else parent.tier}
        model = self.model_executor
        if issue is not None and action is not None and (
            self.executor_model_calls < model.config.max_calls
        ):
            self.executor_model_calls += 1
            try:
                feedback["executor_feedback"] = await asyncio.to_thread(model.assess, feedback)
                self.executor_replies += 1
            except PlannerError as exc:
                feedback["feedback_model_error"] = str(exc)
        self.feedback.append(feedback)
        self.journal.agent_event(self.id, parent.id, "executor_feedback", feedback)
        if result is not None and result.tier >= self.target:
            return {"winner": result}

        frontier, best = state["frontier"].copy(), state["best"]
        if result is not None:
            rank = self.planner.priority(result)
            heapq.heappush(frontier, (rank, result.id, result))
            if rank < self.planner.priority(best):
                best = result
        if self.remaining_actions(parent, state["analysis"]):
            heapq.heappush(frontier, (self.planner.priority(parent), parent.id, parent))
        return {"frontier": frontier, "best": best}

    async def execute_action(self, state: SearchState) -> SearchState:
        parent = state["parent"]
        action, *remaining = state["pending_actions"]
        node = await self.step(parent, action, state["plan_source"])
        if node is not None and node.tier >= self.target:
            return {"winner": node}

        frontier = state["frontier"].copy()
        best, preferred = state["best"], state["preferred_child"]
        if node is not None:
            rank = self.planner.priority(node)
            heapq.heappush(frontier, (rank, node.id, node))
            if rank < self.planner.priority(best):
                best = node
            if rank < self.planner.priority(parent) and (
                preferred is None or rank < self.planner.priority(preferred)
            ):
                preferred = node
        if len(self.attempts) >= self.budget:
            remaining = []
        if not remaining and preferred is not None:
            heapq.heappush(frontier, ((-4,), preferred.id, preferred))
        return {"frontier": frontier, "best": best, "pending_actions": remaining,
                "preferred_child": preferred}

    def build_graph(self):
        graph = StateGraph(SearchState)
        graph.add_node("replay_cases", self.replay_cases)
        graph.add_node("select_snapshot", self.select_snapshot)
        graph.add_node("locate_defects", self.locate_defects)
        graph.add_node("analyze_defects", self.analyze_defects)
        graph.add_node("plan_snapshot", self.plan_with_feedback if self.dual_agents else self.plan_snapshot)
        graph.add_edge(START, "replay_cases")
        graph.add_conditional_edges(
            "replay_cases", lambda state: END if "winner" in state else "select_snapshot",
            [END, "select_snapshot"],
        )
        graph.add_conditional_edges(
            "select_snapshot", lambda state: "locate_defects" if state["parent"] else END,
            ["locate_defects", END],
        )
        graph.add_edge("locate_defects", "analyze_defects")
        graph.add_edge("analyze_defects", "plan_snapshot")
        if self.dual_agents:
            graph.add_node("dispatch_plan", self.dispatch_plan)
            graph.add_node("execute_dispatch", self.execute_dispatch)
            graph.add_node("return_feedback", self.return_feedback)
            graph.add_conditional_edges(
                "plan_snapshot", lambda state: "dispatch_plan" if state["pending_actions"] else "select_snapshot",
                ["dispatch_plan", "select_snapshot"],
            )
            graph.add_edge("dispatch_plan", "execute_dispatch")
            graph.add_edge("execute_dispatch", "return_feedback")
            graph.add_conditional_edges(
                "return_feedback", lambda state: END if "winner" in state else "select_snapshot",
                [END, "select_snapshot"],
            )
            return graph.compile()

        graph.add_node("execute_action", self.execute_action)
        graph.add_conditional_edges(
            "plan_snapshot", lambda state: "execute_action" if state["pending_actions"] else "select_snapshot",
            ["execute_action", "select_snapshot"],
        )

        def next_action(state: SearchState):
            if "winner" in state:
                return END
            if state["pending_actions"]:
                return "execute_action"
            return "select_snapshot"

        graph.add_conditional_edges("execute_action", next_action, [END, "execute_action", "select_snapshot"])
        return graph.compile()

    async def search(self, artifact: str, source: str, origin=None) -> tuple[Node | None, Node]:
        with self.journal.db:
            self.journal.db.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
                                    (self.id, source, self.target, "running", None, *(origin or (None, None))))
        root = self.record(None, artifact, None, "input", [])
        if root.tier >= self.target:
            return root, root
        state = await self.build_graph().ainvoke(
            {"root": root, "best": root, "explored": {},
             "frontier": [(self.planner.priority(root), root.id, root)]},
            config={"recursion_limit": (len(self.versions) + 5) * (self.budget + 1) * self.max_depth + 8},
        )
        winner = state.get("winner")
        return winner, root if winner else state["best"]

    def finish(self, status: str, winner: Node | None = None, root: Node | None = None):
        with self.journal.db:
            self.journal.db.execute("UPDATE runs SET status=?, winner=? WHERE id=?",
                                    (status, winner.id if winner else None, self.id))
            if status == "accepted" and winner.trace:
                self.journal.db.execute("INSERT INTO cases VALUES (?,?,?,?,?)",
                                        (self.id, winner.tier, json.dumps(fingerprint(root.diagnostics).tolist()),
                                         json.dumps(winner.trace), VALIDATOR))
        if status == "accepted" and winner.trace and self.semantic:
            analysis = self.analyze_node(root, self.localize_node(root))
            text = diagnosis_text(root.diagnostics.report(), analysis)
            vector = self.semantic.encode([text])
            if vector is not None:
                self.journal.save_embedding(self.id, self.semantic, text, vector[0])
