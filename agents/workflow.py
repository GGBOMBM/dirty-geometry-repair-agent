"""LangGraph workflow for auditable mesh repair."""

from __future__ import annotations

import asyncio
import heapq
import json
import re
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from geometry.diff import changed_face_regions
from geometry.fidelity import (
    DEFAULT_TOLERANCE,
    DROPPED_SHELL_AREA_LIMIT,
    dropped_source_shells,
    surface_deviation,
)
from geometry.localize import localize
from geometry.mesh import INTERSECTION_SAMPLE_LIMIT, Diagnostics, inspect
from geometry.neighborhood import verify_patch, zone_scope_summary
from geometry.planar_caps import horizontal_patch_replacements, planar_cap_replacements
from geometry.repair_evidence import intersection_partitions
from geometry.root_cause import root_cause_summary
from geometry.surface_patches import patch_evidence
from geometry.tetgen import run_tetgen
from geometry.thin_shell import thin_shell_evidence
from geometry.transplant import transplant_regions
from mcp_servers.extensions import (
    MAX_STEPS,
    MAX_TOLERANCE,
    NATIVE_OPERATORS,
    OPERATORS,
    IsolatedRecipe,
    Recipe,
    boundary_matches,
)
from mcp_servers.native_backend import (
    DEFAULT_NATIVE_DIR,
    PATCH_ISOLATED,
    PATCH_MAX_PAIRS,
    PATCH_REBUILD,
    PATCH_SEED_FACE,
    discover_native,
    patch_protection_counts,
)
from mcp_servers.source_tools import MAX_SOURCE, MAX_SOURCE_PURPOSE, SourceRecipe, SourceSandbox
from mcp_servers.surface_program import PROGRAM_FAILURES, PROGRAM_OPERATORS, SurfaceProgram
from mcp_servers.tools import tool_versions
from storage.embedding import BgeM3, diagnosis_text
from storage.journal import VALIDATOR, CaseCandidate, Journal
from storage.snapshots import Snapshots
from storage.tool_catalog import mesh_identity

from .diagnosis import analyze_causes, tool_profile
from .executor import ChatExecutor, ExecutionAgent
from .extensions import (
    DEFECTS,
    MAX_PROPOSALS,
    StagedExtension,
    check_improvement,
    compact_extension,
    compatible_extension,
    released_entry,
)
from .observations import inspect_snapshot
from .planner import ChatPlanner, InspectRegions, PlannerError, RestoreRequest
from .usage import ACTIVE_USAGE, ModelUsage

FEEDBACK_BUDGET_BYTES = 24_000
CASE_HINT_BUDGET_BYTES = 8_000
RESUME_BRANCHES = 4
REGION_ATTEMPTS = 2

# Resolving a real overlap moves the surface where two sheets crossed, so an honest
# self-intersection repair needs a looser bound than a tool that only reconnects what
# was already there. Measured on print models: 2.5e-6 when the overlap is shallow,
# 4.2e-2 when it is deep.
RESHAPING_ACTIONS = frozenset({"cgal_remove_self_intersections", "voxel_rebuild"})
VOXEL_REBUILD_MIN_FACES = 100
RESHAPING_TOLERANCE = 5e-2


def trace_reshapes(trace: list[dict]) -> bool:
    """Whether any step, including an operator inside an extension recipe, reshaped the surface.

    A recipe such as close_boundary_loops + cgal_remove_self_intersections is a
    reshaping just as much as the same operator used as a direct action; the
    relaxation must follow the operators, not only the action name.
    """
    for step in trace:
        if step.get("name") in RESHAPING_ACTIONS:
            return True
        extension = step.get("extension") or {}
        for op in extension.get("steps") or []:
            if isinstance(op, dict) and op.get("op") in RESHAPING_ACTIONS:
                return True
    return False

# A trial probe may discard at most this fraction of the snapshot's triangles.
# A bounded cut is a legitimate repair step; the final export still checks the
# cumulative surface against the original input.
MAX_PROBE_FACE_LOSS = 0.2


def bounded_entries(entries: list[dict], limit: int, max_items: int | None = None) -> list[dict]:
    """Keep the newest entries that fit a serialized byte budget.

    Feedback accumulates for the whole run, so a long repair would otherwise grow
    the planner prompt without bound. The oldest entries are dropped first.
    """
    kept, total = [], 0
    for entry in reversed(entries):
        if max_items is not None and len(kept) >= max_items:
            break
        size = len(json.dumps(entry, ensure_ascii=False, default=str))
        if kept and total + size > limit:
            break
        kept.append(entry)
        total += size
    return list(reversed(kept))


@dataclass
class Node:
    id: int
    artifact: str
    diagnostics: Diagnostics
    trace: list[dict]
    tier: int
    depth: int = 0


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
    inspection_request: InspectRegions | None
    restore_request: object | None
    observations: list[dict]
    economy_route: str
    resume_branches: list[Node]
    focus_region: str | None
    halt: bool


class PlanningAgent:
    def actions(self, d: Diagnostics) -> list[str]:
        """Built-in candidates, gated only by each operator's own precondition.

        No sequencing opinions: whether orient must precede filling, or whether a
        non-manifold edge has to be split first, is the planner's call. The order is a
        default, and a tool that refuses reports why through the feedback channel.
        """
        actions = []
        if d.degenerate_faces or d.duplicate_faces or d.open_edges or d.self_intersections:
            actions.append("cleanup")
        if d.reversed_edges:
            actions.extend(("orient", "orient_min_conflict"))
        if d.nonmanifold_edges and d.open_edges:
            actions.append("remove_flaps")
        if d.open_edges:
            actions.append("fill_small_holes")
        if d.open_edges or d.nonmanifold_edges or d.nonmanifold_vertices or not actions:
            actions.append("manifold_merge")
        if d.open_edges:
            actions.append("cap_openings")
        if d.open_edges:
            actions.append("close_boundary_loops")
        # A voxel rebuild is a reshaping fallback for substantial surfaces; a tiny
        # fragment (a couple of triangles) must not be inflated into a solid.
        if d.tier < 2 and d.faces >= VOXEL_REBUILD_MIN_FACES:
            actions.append("voxel_rebuild")
        return actions

    def priority(self, node: Node) -> tuple:
        d = node.diagnostics
        # Watertight, oriented, and manifold everywhere except for self-intersections:
        # the state cgal_remove_self_intersections is designed to finish. Explore it
        # before another tier-0 snapshot that merely has fewer crossings.
        finishable = (not (d.open_edges or d.nonmanifold_edges or d.nonmanifold_vertices
                           or d.reversed_edges or d.degenerate_faces or d.duplicate_faces)
                      and bool(d.self_intersections))
        return (-node.tier, 0 if finishable else 1, d.self_intersections, d.nonmanifold_edges,
                d.nonmanifold_vertices, d.open_edges, d.reversed_edges,
                d.degenerate_faces + d.duplicate_faces, len(node.trace))


class RepairRun:
    def __init__(self, journal: Journal, snapshots: Snapshots, target, budget, timeout, tetgen, max_depth=8,
                 *, model_planner: ChatPlanner | None = None, native_dir: Path = DEFAULT_NATIVE_DIR,
                 native_wsl: str | None = None, semantic: BgeM3 | None = None,
                 model_executor: ChatExecutor | None = None, economy: bool = False,
                 max_deviation: float | None = DEFAULT_TOLERANCE, source_sandbox: SourceSandbox | None = None,
                 extension_budget: int = MAX_PROPOSALS, frontier_order: str = "standard",
                 executor_assess: bool = True, visual_review: bool = False):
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
        self.frontier_order = frontier_order
        self.executor_assess = executor_assess
        self.model_planner = model_planner
        self.economy = economy
        self.executor_uses_planner = economy and model_planner is not None and model_executor is None
        self.model_executor = ChatExecutor(model_planner.config) if self.executor_uses_planner else model_executor
        self.dual_agents = model_planner is not None and self.model_executor is not None
        self.economy_fallback: dict | None = None
        self.case_admission: dict | None = None
        self.usage = ModelUsage()
        self.semantic = semantic
        self.model_calls = 0
        self.planner_replies = 0
        self.executor_model_calls = 0
        self.executor_replies = 0
        # Model-call budget extensions: a role whose budget is used up earns
        # extra_calls more when the best snapshot improved since its previous
        # checkpoint, at most extra_grants times (see grant_budget).
        self.planner_grants = 0
        self.executor_grants = 0
        self.budget_markers: dict[str, tuple | None] = {"planner": None, "executor": None}
        # Accepted intermediate snapshots are progress too: they let a multi-step
        # plan earn another grant without the reported best snapshot changing.
        self.intermediate_progress = 0
        self.budget_stop: str | None = None
        self.start_priority: tuple | None = None
        self.progress_marks: dict[str, int] = {"planner": 0, "executor": 0}
        # (priority of the best snapshot at this role's previous model call, consecutive calls without improvement)
        self.stall: dict[str, tuple] = {"planner": (None, 0), "executor": (None, 0)}
        self.feedback = []
        self.rejections = {}
        self.attempts = {}
        # Tool versions already tried by the lineage this run continues.
        self.seen_versions: dict[tuple[str, str], set[str | None]] = {}
        self.region_attempts: Counter[str] = Counter()
        self.extension_proposals = 0
        self.extension_budget = extension_budget
        self.extensions: dict[tuple[str, str], StagedExtension] = {}
        self.probed_extensions: set[tuple[str, str]] = set()
        self.extension_evidence: dict[str, dict] = {}
        self.horizontal_plan_reviews: set[str] = set()
        self.program_plan_reviews: set[str] = set()
        self.junction_reviews: set[str] = set()
        self.local_evidence_reviews: set[str] = set()
        self.observed_patches: dict[tuple[str, str], dict] = {}
        self.observation_cache: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self.visual_inspections: set[str] = set()
        self.visual_followups: dict[str, int] = {}
        self.visual_review = visual_review
        self.visual_verdicts: dict[str, dict] = {}
        self.visual_failures: set[str] = set()
        self.visual_gate_observations: dict[str, dict] = {}
        self.visual_regions: dict[str, dict[str, dict]] = {}
        self.visual_views: dict[str, dict[str, dict]] = {}
        self.resume_origin = None
        self.versions = tool_versions()
        self.native_tools = discover_native(native_dir, native_wsl, self.executor.native_timeout)
        self.native_registry = {name: (tool, tool.version) for name, tool in self.native_tools.items()}
        self.source_sandbox = source_sandbox
        self.source_image = source_sandbox.image_id if source_sandbox else None
        self.versions.update({name: tool.version for name, tool in self.native_tools.items()})
        self.diagnostics = {}
        self.intersection_pairs = {}
        self.intersection_zones: dict[str, list[dict]] = {}
        self.localizations = {}
        self.replayed_case = None
        self.root_artifact: str | None = None
        self.mesh_identities: dict[str, str] = {}
        self.tool_trial: dict | None = None
        self.deviations: dict[str, dict] = {}
        self.root_causes: dict[str, dict] = {}
        self.dropped_shells: dict[tuple[str, float], dict] = {}
        self.dropped_shell_area_limit = DROPPED_SHELL_AREA_LIMIT
        # The tiers judge topology only, so a rebuild can reach tier 2 while no
        # longer describing the input. None disables the gate.
        self.max_deviation = max_deviation

    def fidelity(self, artifact: str) -> dict:
        """How far a snapshot moved from the run's original input."""
        if self.root_artifact is None or artifact == self.root_artifact:
            return {"status": "reference"}
        if artifact not in self.deviations:
            self.deviations[artifact] = surface_deviation(
                self.snapshots.load(self.root_artifact), self.snapshots.load(artifact))
        return self.deviations[artifact]

    def within_fidelity(self, artifact: str, limit: float | None = None) -> bool:
        limit = self.max_deviation if limit is None else limit
        if limit is None:
            return True
        report = self.fidelity(artifact)
        if report.get("status") != "measured":
            return True
        return report["agreement_max"] <= limit

    def dropped_source_report(self, artifact: str, limit: float) -> dict:
        """Source shells that vanished from this snapshot and are outside it."""
        key = (artifact, limit)
        if key not in self.dropped_shells:
            try:
                self.dropped_shells[key] = dropped_source_shells(
                    self.snapshots.load(self.root_artifact), self.snapshots.load(artifact), tolerance=limit)
            except Exception as exc:
                self.dropped_shells[key] = {"status": "error", "error": type(exc).__name__,
                                            "dropped_area_fraction": 0.0,
                                            "lost_outside_fraction": 0.0, "shells": []}
        return self.dropped_shells[key]

    def acceptable(self, node: Node) -> bool:
        """A snapshot counts only when it is both valid and still the same object.

        The one-sided agreement score lets a component union drop hidden interior
        surface; this extra check rejects results that also dropped source shells
        which are not inside the repaired solid.
        """
        if node.tier < self.target:
            return False
        if node.artifact in self.visual_failures:
            return False
        limit = self.fidelity_limit(node)
        if not self.within_fidelity(node.artifact, limit):
            return False
        if limit is not None and self.root_artifact is not None and node.artifact != self.root_artifact:
            report = self.dropped_source_report(node.artifact, limit)
            if report.get("dropped_area_fraction", 0.0) > self.dropped_shell_area_limit:
                return False
            # A shell that mostly survives can still have a large visible patch cut off.
            # That is the failure mode of a reshaping rebuild whose solid misses thin or
            # folded sheets; ordinary patch replacement is expected to move a patch and
            # keeps its strict 1e-4 bound, so only apply this to a relaxed limit.
            if (limit > self.max_deviation
                    and report.get("lost_outside_fraction", 0.0) > self.dropped_shell_area_limit):
                return False
        return True

    def fidelity_limit(self, node: Node) -> float | None:
        """The deviation this snapshot may have, given the action that produced it."""
        if self.max_deviation is None:
            return None
        # Any reshaping step in the chain relaxes the bound, not only the last one: a
        # cleanup that follows a self-intersection repair must not be judged as though
        # the surface had never been reshaped.
        if trace_reshapes(node.trace):
            return max(self.max_deviation, RESHAPING_TOLERANCE)
        return self.max_deviation

    def priority(self, node: Node) -> tuple:
        """Rank snapshots for search, progress grants and the reported best node.

        A snapshot at or above the target tier that still fails acceptance (for
        example a volume rebuild that lost much of the surface) is a dead end, not
        progress. Ranking it below ordinary candidates keeps the geometry-preserving
        branch selected and lets its improvements count for budget grants instead of
        treating the rejected rebuild as the best snapshot.
        """
        base = self.planner.priority(node)
        if node.tier >= self.target and not self.acceptable(node):
            # Same tuple shape as the ordinary ranking (so stored markers stay
            # comparable), but below every node still below the target tier.
            return (self.target, *base[1:])
        return base

    def validate(self, artifact: str) -> tuple[Diagnostics, int, dict | None]:
        if artifact not in self.diagnostics:
            mesh = self.snapshots.load(artifact)
            pairs = []
            evidence = []

            def measure_zones(points, all_pairs):
                evidence.append(all_pairs)
                if len(all_pairs) > INTERSECTION_SAMPLE_LIMIT:
                    self.intersection_zones[artifact] = intersection_partitions(points, mesh.faces, all_pairs)

            diagnostics = inspect(mesh, intersection_pairs=pairs,
                                  intersection_evidence=measure_zones if self.dual_agents else None)
            self.intersection_pairs[artifact] = pairs
            if self.dual_agents and evidence:
                self.root_causes[artifact] = root_cause_summary(mesh, evidence[0], diagnostics)
            tier, tetgen = diagnostics.tier, None
            if tier == 2 and self.target == 3:
                tetgen = run_tetgen(mesh, self.tetgen, self.timeout)
                tier = 3 if tetgen["status"] == "passed" else 2
            self.diagnostics[artifact] = diagnostics, tier, tetgen
        return self.diagnostics[artifact]

    def record(self, parent, artifact, action, source, trace, *, depth=0, **details) -> Node:
        d, tier, tetgen = self.validate(artifact)
        fidelity = self.fidelity(artifact)
        node = Node(0, artifact, d, trace, tier, depth)
        accepted = self.acceptable(node)
        status = "accepted" if accepted else "candidate"
        node_id = self.journal.node(self.id, parent, artifact, action, status,
                                    {"geometry": d.report(), "tetgen": tetgen, "tier": tier,
                                     "source": source, "validator": VALIDATOR,
                                     "fidelity": fidelity,
                                     "tool_version": trace[-1]["version"] if action else None, **details})
        node.id = node_id
        return node

    async def step(self, parent: Node, action: str, source: str) -> Node | None:
        key = (parent.artifact, action)
        if key in self.attempts:
            cached = self.attempts[key]
            if cached and cached.id != parent.id:
                new_trace = [*parent.trace, cached.trace[-1]]
                return self.record(parent.id, cached.artifact, action, source, new_trace,
                                   depth=parent.depth + 1, reused_node=cached.id, trace_step=cached.trace[-1])
            return None
        if self.seen_tool(parent.artifact, action, self.versions.get(action)):
            return None
        if len(self.attempts) >= self.budget:
            return None
        self.attempts[key] = None
        started = perf_counter()
        try:
            extension = self.extensions.get(key)
            if extension:
                result = {"artifact": extension.output, "version": extension.recipe.version}
            elif action.startswith("ext_"):
                raise ValueError("Extension is not registered for this snapshot")
            else:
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
            trace_step = {"name": action, "version": version}
            if extension:
                trace_step["extension"] = extension.recipe.payload()
                if extension.local_scope:
                    trace_step["snapshot_scoped"] = True
            trace = [*parent.trace, trace_step]
            details = {"extension_probe_ms": extension.probe_ms} if extension else {}
            node = self.record(parent.id, artifact, action, source, trace, depth=parent.depth + 1,
                               trace_step=trace_step, tool_ms=elapsed_ms, **details)
        except Exception as exc:
            self.journal.node(self.id, parent.id, None, action, "failed",
                              {"source": source, "tool_version": self.versions.get(action),
                               "elapsed_ms": round((perf_counter() - started) * 1000),
                               "error": f"{type(exc).__name__}: {exc}"})
            return None
        self.attempts[key] = node
        return node

    def localize_node(self, node: Node) -> dict:
        if node.artifact not in self.localizations:
            mesh = self.snapshots.load(node.artifact)
            self.localizations[node.artifact] = localize(
                mesh, self.intersection_pairs[node.artifact],
                node.diagnostics.self_intersections,
            )
            self.localizations[node.artifact]["intersection_zones"] = zone_scope_summary(
                mesh, self.intersection_zones.get(node.artifact, []))
        return self.localizations[node.artifact]

    def analyze_node(self, node: Node, localized: dict) -> dict:
        analysis = analyze_causes(localized)
        self.journal.analysis(self.id, node.id, analysis)
        return analysis

    def tool_scope(self, node: Node, analysis: dict | None = None, *, legacy: bool = False) -> str:
        if analysis is None:
            analysis = analyze_causes(self.localize_node(node))
        return tool_profile(node.diagnostics, analysis, legacy=legacy)

    def released_tools(self, node: Node, analysis: dict | None = None):
        if analysis is None:
            analysis = analyze_causes(self.localize_node(node))
        scopes = [self.tool_scope(node, analysis), self.tool_scope(node, analysis, legacy=True)]
        compatible = {}
        for scope in scopes:
            for candidate in self.journal.tools.active_for(scope, VALIDATOR):
                if self.is_compatible_extension(candidate.action()):
                    compatible.setdefault(candidate.name, candidate)
        return list(compatible.values())

    def resolve_reuse(self, proposal: object, parent: Node | None = None) -> object:
        """Resolve the compact {"candidate_id": ...} form to the stored payload."""
        if isinstance(proposal, dict) and set(proposal) == {"reuse"} and parent is not None:
            name = proposal["reuse"]
            extension = self.reusable_extensions(parent).get(name) if isinstance(name, str) else None
            if extension is None:
                raise ValueError("Tool reuse requires an available unscoped extension used on a different snapshot")
            return extension.recipe.payload()
        if isinstance(proposal, dict) and set(proposal) == {"candidate_id"}:
            candidate = self.journal.tools.get(str(proposal["candidate_id"]))
            if parent is not None and not any(item.id == candidate.id for item in self.released_tools(parent)):
                raise ValueError("Tool candidate is not released for this snapshot's defect profile")
            return candidate.action()["extension"]
        return proposal

    def reusable_extensions(self, parent: Node) -> dict[str, StagedExtension]:
        reusable = {}
        for key, extension in reversed(self.extensions.items()):
            artifact, name = key
            if (artifact == parent.artifact or extension.local_scope or self.attempts.get(key) is None
                    or (parent.artifact, name) in self.probed_extensions
                    or self.seen_tool(parent.artifact, name, extension.recipe.version)):
                continue
            recipe = extension.recipe
            if isinstance(recipe, Recipe) and any(op == PATCH_REBUILD and len(options) == 3
                                                  for op, options in recipe.steps):
                continue
            reusable.setdefault(name, extension)
        return reusable

    def remember_recipe(self, parent: Node, recipe: Recipe | SurfaceProgram | SourceRecipe) -> str | None:
        if isinstance(recipe, Recipe) and any(op == PATCH_REBUILD and len(options) == 3
                                             for op, options in recipe.steps):
            return None
        origins = {self.root_artifact or parent.artifact, parent.artifact}
        for artifact in origins - self.mesh_identities.keys():
            self.mesh_identities[artifact] = mesh_identity(self.snapshots.load(artifact))
        return self.journal.tools.propose(
            {"name": recipe.name, "version": recipe.version, "extension": recipe.payload()},
            self.tool_scope(parent), VALIDATOR, (self.mesh_identities[artifact] for artifact in origins), self.id,
        )

    def eligible_actions(self, parent: Node, analysis: dict) -> list[str]:
        """Every tool whose own precondition can hold on this snapshot.

        Deliberately free of sequencing opinions. Whether to orient before filling, or
        to split non-manifold edges before removing intersections, is the planner's
        decision: a tool that refuses reports why through the feedback channel, so the
        planner chooses the prerequisite itself on the next round instead of being
        handed a pipeline.
        """
        d = parent.diagnostics
        actions = self.planner.actions(d)
        if d.reversed_edges and analysis.get("face_components", 0) > 1:
            actions.insert(actions.index("orient"), "orient_components")
        if analysis["seam_split_count"]:
            actions.insert(0, "align_t_junction_seams")
        if analysis.get("face_components", 0) > 1:
            index = actions.index("manifold_merge") if "manifold_merge" in actions else len(actions)
            actions.insert(index, "remove_flat_shells")
        if analysis["cross_component_pairs"]:
            index = actions.index("manifold_merge") if "manifold_merge" in actions else len(actions)
            actions.insert(index, "manifold_union_components")
        native = []
        if d.tier < 2:
            if d.open_edges:
                if (analysis.get("cgal_fillable_boundary_count", 0) == analysis.get("boundary_count", 0) > 0
                        and not analysis.get("design_like_boundary_count", 0)):
                    native.append("cgal_fill_holes")
                native.extend(("occ_sew_faces", "occ_shape_fix"))
            if d.nonmanifold_edges or d.nonmanifold_vertices:
                native.append("cgal_duplicate_nonmanifold")
                if d.nonmanifold_edges and not d.open_edges:
                    native.append("occ_shape_fix")
            if d.self_intersections:
                native.append("cgal_remove_self_intersections")
                if (self.model_planner is not None and analysis["same_component_pairs"]
                        and d.self_intersections <= PATCH_MAX_PAIRS
                        and not (d.reversed_edges or d.nonmanifold_edges or d.nonmanifold_vertices
                                 or d.degenerate_faces or d.duplicate_faces)):
                    native.append(PATCH_REBUILD)
            native.extend(("cgal_repair_soup", "geogram_repair"))
            if self.model_planner is not None:
                if d.reversed_edges:
                    native.append("cgal_orient_soup")
                if d.open_edges and any(region.get("coincident_boundary_edges") for region in analysis["regions"]):
                    native.append("cgal_stitch_borders")
        # Native tools act before the general Manifold fallback.
        index = actions.index("manifold_merge") if "manifold_merge" in actions else len(actions)
        actions[index:index] = [name for name in native if name in self.native_tools]
        return actions

    def frontier_priority(self, node: Node) -> tuple:
        rank = self.priority(node)
        if self.frontier_order == "open-edges":
            return (*rank[:2], node.diagnostics.open_edges, *rank[2:])
        return rank

    def call_limit(self, role: str) -> int:
        """The model calls a role may spend: its configured limit plus granted extras."""
        model = self.model_planner if role == "planner" else self.model_executor
        if model is None:
            return 0
        grants = self.planner_grants if role == "planner" else self.executor_grants
        return model.config.max_calls + grants * getattr(model.config, "extra_calls", 0)

    def grant_budget(self, role: str, state: SearchState) -> bool:
        """Grant more model calls when the budget just spent made progress.

        Progress is either a strictly better best snapshot than at this role's
        previous grant, or a newly accepted intermediate snapshot: the latter is a
        deliberate step of a longer plan even though best itself does not move.
        Each grant adds extra_calls calls, at most extra_grants times.
        """
        model = self.model_planner if role == "planner" else self.model_executor
        if model is None:
            return False
        extra_calls = getattr(model.config, "extra_calls", 0)
        extra_grants = getattr(model.config, "extra_grants", 0)
        grants = self.planner_grants if role == "planner" else self.executor_grants
        marker = self.budget_markers.get(role)
        best = state.get("best")
        if extra_calls <= 0 or grants >= extra_grants or marker is None or best is None:
            return False
        progressed = self.intermediate_progress > self.progress_marks.get(role, 0)
        priority = self.priority(best)
        better = priority < marker
        if not (better or progressed):
            return False
        if role == "planner":
            self.planner_grants += 1
        else:
            self.executor_grants += 1
        if better:
            self.budget_markers[role] = priority
        self.progress_marks[role] = self.intermediate_progress
        self.journal.agent_event(self.id, best.id, "budget_grant", {
            "role": role, "grant": grants + 1, "grants_allowed": extra_grants,
            "extra_calls": extra_calls, "limit": self.call_limit(role),
            "baseline_priority": list(marker), "best_priority": list(priority),
            "intermediate_progress": self.intermediate_progress,
        })
        return True

    def stall_exceeded(self, role: str, state: SearchState | None) -> bool:
        """True when this role made stall_calls consecutive calls without a better snapshot."""
        model = self.model_planner if role == "planner" else self.model_executor
        limit = getattr(model.config, "stall_calls", 0) if model is not None else 0
        best = state.get("best") if state is not None else None
        if limit <= 0 or best is None:
            return False
        priority = self.priority(best)
        marker, count = self.stall.get(role, (None, 0))
        count = count + 1 if marker is not None and priority >= marker else 0
        self.stall[role] = (priority, count)
        if count < limit:
            return False
        self.journal.agent_event(self.id, best.id, "stall", {
            "role": role, "stall_calls": limit, "best_priority": list(priority),
        })
        return True

    def record_context(self, parent: Node, role: str, context: dict) -> None:
        """Journal the serialized size of every context field for later trimming."""
        sizes = {key: len(json.dumps(value, ensure_ascii=False)) for key, value in context.items()}
        self.journal.agent_event(self.id, parent.id, "context_size", {
            "role": role, "fields": sizes, "total": sum(sizes.values()),
        })

    async def plan_actions(self, parent: Node, analysis: dict,
                           state: SearchState | None = None) -> tuple[list[str], str]:
        actions = self.eligible_actions(parent, analysis)
        seams = analysis["seam_split_count"]
        model = self.model_planner
        source = "rules"
        reason = (f"{seams} boundary segmentation mismatches: align long and short edges before filling"
                  if seams else "Ordered by localized evidence and tool preconditions")
        if model is not None and actions and self.model_calls >= self.call_limit("planner") and state is not None:
            self.grant_budget("planner", state)
        stalled = model is not None and actions and self.stall_exceeded("planner", state)
        if model is not None and actions and self.model_calls < self.call_limit("planner") and not stalled:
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
            self.record_context(parent, "planner", context)
            try:
                ranked, reason = await asyncio.to_thread(model.rank, actions, context)
                actions = [*ranked, *(name for name in actions if name not in ranked)]
                source = "model"
                self.planner_replies += 1
            except PlannerError as exc:
                source, reason = "rules_fallback", str(exc)
        elif model is not None and actions and stalled:
            reason = f"Model stalled: no better snapshot after {getattr(model.config, 'stall_calls', 0)} calls"
        elif model is not None:
            reason = "Model call budget exhausted"
        self.journal.plan(self.id, parent.id, source, actions, reason)
        return actions, source

    async def try_economy(self, state: SearchState) -> SearchState:
        result = {}
        for root in (state["root"], *state.get("resume_branches", [])):
            if len(self.attempts) >= self.budget:
                break
            result.update(await self.economy_candidate({**state, **result}, root))
            if "winner" in result:
                break
        return result

    async def economy_candidate(self, state: SearchState, root: Node) -> SearchState:
        d = root.diagnostics
        if any((d.open_edges, d.nonmanifold_edges, d.nonmanifold_vertices, d.duplicate_faces, d.degenerate_faces)):
            self.journal.agent_event(self.id, root.id, 'economy', {
                'actions': [], 'candidate_node': root.id, 'passed': False,
                'reason': 'input_outside_economy_preconditions',
            })
            return {}
        current = root
        if d.reversed_edges and current.depth < self.max_depth:
            current = await self.step(root, 'orient', 'economy') or root
        if (current.tier < self.target and current.diagnostics.self_intersections
                and not current.diagnostics.reversed_edges and len(self.attempts) < self.budget
                and current.depth < self.max_depth):
            local = self.localize_node(current)
            evidence = {}
            if local['face_components'] == 1:
                try:
                    evidence = await asyncio.to_thread(self.find_extension_evidence, current)
                except Exception as exc:
                    self.journal.agent_event(self.id, current.id, 'economy_probe_failed', {
                        'error_type': type(exc).__name__,
                    })
            if evidence.get('planar_base_caps'):
                proposal = {'steps': [{'op': 'retriangulate_planar_base'}]}
                name = await self.stage_extension(current, proposal, automatic=True)
                if name:
                    current = await self.step(current, name, 'economy') or current
        self.journal.agent_event(self.id, root.id, 'economy', {
            'actions': [step['name'] for step in current.trace], 'candidate_node': current.id,
            'passed': self.acceptable(current),
        })
        if self.acceptable(current) and await self.visual_gate(current):
            return {'winner': current}
        if current.id != root.id:
            frontier = state['frontier'].copy()
            heapq.heappush(frontier, (self.frontier_priority(current), current.id, current))
            best = min((state["best"], current), key=self.planner.priority)
            return {'frontier': frontier, 'best': best}
        return {}

    async def enter_react(self, state: SearchState) -> SearchState:
        root, best = state['root'], state['best']
        route = 'react'
        if not self.dual_agents:
            route = 'planner_unconfigured'
        elif len(self.attempts) >= self.budget:
            route = 'tool_budget_exhausted'
        self.economy_fallback = {
            'route': route, 'snapshot_node': best.id,
            'status': 'economy_did_not_pass', 'target_tier': self.target,
            'before': root.diagnostics.report(), 'after': best.diagnostics.report(),
            'steps': self.journal.recent_steps(self.id),
            'remaining_tool_calls': self.budget - len(self.attempts),
            'executor_uses_planner': self.executor_uses_planner,
        }
        self.journal.agent_event(self.id, best.id, 'economy_fallback', self.economy_fallback)
        return {'economy_route': route}

    async def replay_cases(self, state: SearchState) -> SearchState:
        root, best = state["root"], state["best"]
        frontier = state["frontier"].copy()
        if self.tool_trial:
            name = await self.stage_extension(root, self.tool_trial["extension"], automatic=True)
            if name is None:
                self.attempts[(root.artifact, self.tool_trial["name"])] = None
            else:
                node = await self.step(root, name, "tool_trial")
                if node is not None:
                    if self.acceptable(node) and await self.visual_gate(node):
                        return {"winner": node}
                    rank = self.priority(node)
                    heapq.heappush(frontier, (self.frontier_priority(node), node.id, node))
                    if rank < self.priority(best):
                        best = node
        analysis = self.analyze_node(root, self.localize_node(root)) if self.semantic or self.dual_agents else None
        released = self.released_tools(root, analysis) if self.dual_agents else []

        def reusable(action):
            return any(candidate.matches(action) for candidate in released)

        cases = self.journal.retrieve(
            root.diagnostics, self.target, {name: version for name, version in self.versions.items()
                                            if not name.startswith("ext_")},
            semantic=self.semantic, analysis=analysis,
            compatible_extension=reusable if self.dual_agents else None,
            portable=not self.dual_agents,
        )
        if self.dual_agents:
            allowed = set(self.eligible_actions(root, analysis))
            hints = []
            for score, case_id, trace in cases:
                portable_actions = [step["name"] for step in trace if step["name"] in allowed]
                scoped_steps = [step["name"] for step in trace if step.get("snapshot_scoped")]
                recipes = {}
                for step in trace:
                    if "extension" not in step or step.get("snapshot_scoped"):
                        continue
                    extension = step["extension"]
                    if compact_extension(extension) != extension:
                        candidate_id = next((item.id for item in released if item.matches(step)), None)
                        if candidate_id is None:
                            continue
                        recipes[step["name"]] = {"candidate_id": candidate_id}
                    else:
                        recipes[step["name"]] = extension
                if not portable_actions and not recipes:
                    continue
                hint = {"run_id": case_id, "similarity": score,
                        "actions": [step["name"] for step in trace],
                        "portable_actions": portable_actions}
                if scoped_steps:
                    hint["snapshot_scoped_steps"] = scoped_steps
                if recipes:
                    hint["extension_recipes"] = recipes
                hints.append(hint)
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
                if self.acceptable(node) and await self.visual_gate(node):
                    self.replayed_case = case_id
                    return {"winner": node}
                rank = self.priority(node)
                heapq.heappush(frontier, (self.frontier_priority(node), node.id, node))
                if rank < self.priority(best):
                    best = node
                current = node
        return {"frontier": frontier, "best": best}

    async def select_snapshot(self, state: SearchState) -> SearchState:
        frontier = state["frontier"].copy()
        explored = state["explored"].copy()
        deferred = []
        parent = None
        while frontier and len(self.attempts) < self.budget:
            item = heapq.heappop(frontier)
            _, _, candidate = item
            depth = candidate.depth
            if depth >= self.max_depth or (
                not self.dual_agents and explored.get(candidate.artifact, self.max_depth) <= depth
            ):
                continue
            if self.dual_agents and self.region_attempts[candidate.artifact] >= REGION_ATTEMPTS:
                deferred.append(item)
                continue
            parent = candidate
            break
        if parent is None and deferred:
            _, _, parent = deferred.pop(0)
        for item in deferred:
            heapq.heappush(frontier, item)
        if parent is not None:
            explored[parent.artifact] = parent.depth
            return {"frontier": frontier, "explored": explored, "parent": parent, "observations": []}
        return {"frontier": frontier, "parent": None}

    async def locate_defects(self, state: SearchState) -> SearchState:
        return {"localized": self.localize_node(state["parent"])}

    async def analyze_defects(self, state: SearchState) -> SearchState:
        return {"analysis": self.analyze_node(state["parent"], state["localized"])}

    async def plan_snapshot(self, state: SearchState) -> SearchState:
        actions, source = await self.plan_actions(state["parent"], state["analysis"], state)
        return {"pending_actions": actions, "plan_source": source, "preferred_child": None}

    def remaining_actions(self, parent: Node, analysis: dict) -> list[str]:
        rejected = self.rejections.get(parent.artifact, set())
        actions = self.eligible_actions(parent, analysis)
        actions.extend(name for artifact, name in self.extensions if artifact == parent.artifact)
        return [name for name in actions
                if name not in rejected and (parent.artifact, name) not in self.attempts
                and not self.seen_tool(parent.artifact, name, self.versions.get(name))]

    def seed_attempts(self, origin: tuple[str, int] | None, resume_artifact: str | None = None) -> None:
        if origin is None:
            return
        lineage = json.dumps(self.journal.lineage(origin[0]))
        for artifact, action, report in self.journal.db.execute(
            "SELECT p.artifact,n.action,n.report FROM nodes n JOIN nodes p ON n.parent=p.id "
            "WHERE n.run_id IN (SELECT value FROM json_each(?)) AND n.action IS NOT NULL "
            "AND n.action!='export' AND n.status IN ('accepted','candidate','no_change')", (lineage,),
        ):
            key = (artifact, action)
            self.seen_versions.setdefault(key, set()).add(json.loads(report).get("tool_version"))
        history = list(self.journal.db.execute(
            "SELECT n.artifact,e.report FROM agent_events e JOIN nodes n ON n.id=e.node_id "
            "WHERE e.run_id IN (SELECT value FROM json_each(?)) AND e.stage IN "
            "('executor_feedback','extension_rejected') ORDER BY e.id DESC LIMIT 24", (lineage,),
        ))
        for artifact, report in reversed(history):
            feedback = json.loads(report)
            if feedback.get("executor_feedback_conflict"):
                feedback.pop("executor_feedback", None)
            if "source_tool" in feedback:
                feedback["source_tool"].pop("code", None)
            self.feedback.append({**feedback, "snapshot_artifact": artifact})
            if feedback.get("region_attempts") is not None:
                self.region_attempts[artifact] = feedback["region_attempts"]
            if feedback.get("status") == "extension_rejected" and (
                feedback.get("after") or feedback.get("failure_code")
            ):
                self.seen_versions.setdefault((artifact, feedback["action"]), set()).add(feedback["version"])
        if resume_artifact is not None:
            # The caller (--from-node / --resume) picked this snapshot as the start;
            # do not let the old run's region-attempt counter defer it again.
            self.region_attempts.pop(resume_artifact, None)

    def seen_tool(self, artifact: str, action: str, version: str | None) -> bool:
        versions = self.seen_versions.get((artifact, action), ())
        return version in versions or None in versions

    def extension_descriptions(self, artifact: str, actions: list[str]) -> dict:
        return {name: self.extensions[(artifact, name)].description() for name in actions
                if (artifact, name) in self.extensions}

    def is_compatible_extension(self, action: dict) -> bool:
        return compatible_extension(action, self.native_registry, source_image=self.source_image)

    def find_extension_evidence(self, parent: Node, include_horizontal: bool = False) -> dict:
        diagnostics = parent.diagnostics
        if parent.artifact not in self.extension_evidence:
            evidence = {}
            mesh = None
            if diagnostics.open_edges or diagnostics.self_intersections:
                mesh = self.snapshots.load(parent.artifact)
            if diagnostics.open_edges:
                _, count, gap = boundary_matches(mesh, MAX_TOLERANCE)
                evidence = {"opposite_near_boundary_edges": count, "max_relative_gap": gap if count else None}
            if diagnostics.self_intersections:
                patches = [ids for ids, _ in planar_cap_replacements(mesh)]
                evidence["planar_base_caps"] = len(patches)
                evidence["planar_base_cap_face_ids"] = [ids[:12] for ids in patches[:4]]
            try:
                evidence["thin_shell"] = thin_shell_evidence(
                    mesh if mesh is not None else self.snapshots.load(parent.artifact))
            except Exception as exc:
                evidence["thin_shell"] = {"status": "unavailable", "error": type(exc).__name__}
            self.extension_evidence[parent.artifact] = evidence
        evidence = self.extension_evidence[parent.artifact]
        if include_horizontal and parent.diagnostics.self_intersections and 'horizontal_overlap_patches' not in evidence:
            mesh = self.snapshots.load(parent.artifact)
            points = mesh.normalized()
            patches = (horizontal_patch_replacements(mesh) if not parent.diagnostics.reversed_edges else ())
            evidence['horizontal_overlap_patches'] = [
                {'face_ids': ids[:16], 'face_count': len(ids), 'normalized_height': float(points[mesh.faces[ids[0], 0], 2])}
                for ids, _ in islice(patches, 4)
            ]
            if (not diagnostics.open_edges and not diagnostics.reversed_edges and not diagnostics.nonmanifold_edges
                    and not diagnostics.nonmanifold_vertices
                    and not evidence.get('planar_base_caps') and not evidence['horizontal_overlap_patches']
                    and diagnostics.faces <= 100_000):
                evidence['surface_program_patches'] = patch_evidence(mesh, self.intersection_pairs[parent.artifact])
        return evidence if include_horizontal else {key: value for key, value in evidence.items()
                                                    if key not in ('horizontal_overlap_patches', 'surface_program_patches')}

    async def stage_extension(self, parent: Node, proposal: object, *, automatic: bool = False) -> str | None:
        details = {"snapshot_node": parent.id, "attempt": self.extension_proposals,
                   "source": "tool_trial" if self.tool_trial else "economy" if automatic else "planner",
                   "snapshot_artifact": parent.artifact}
        started = perf_counter()
        validated_output = False
        if not automatic and self.extension_proposals >= self.extension_budget:
            # Nothing was attempted, so this is not a recipe failure and must not
            # be reported back to the planner as one.
            self.journal.agent_event(self.id, parent.id, "extension_skipped", {
                "snapshot_node": parent.id, "status": "budget_exhausted"})
            return None
        try:
            if not automatic:
                self.extension_proposals += 1
            details["attempt"] = self.extension_proposals
            local_scope = None
            patch = None
            isolated = False
            if isinstance(proposal, dict):
                if "isolated_scope" in proposal:
                    raise ValueError("Only the controller can bind isolated face IDs")
                if "isolate_patch" in proposal:
                    isolated = proposal["isolate_patch"]
                    if type(isolated) is not bool:
                        raise ValueError("isolate_patch must be a boolean")
                    proposal = {key: value for key, value in proposal.items() if key != "isolate_patch"}
            if isinstance(proposal, dict) and "local_scope" in proposal:
                local_scope = proposal["local_scope"]
                if isinstance(local_scope, str):
                    patch = self.observed_patches.get((parent.artifact, local_scope))
                if patch is None:
                    raise ValueError("Local scope must identify a neighborhood observed on this snapshot")
                details["local_scope"] = local_scope
                proposal = {key: value for key, value in proposal.items() if key != "local_scope"}
            proposal = self.resolve_reuse(proposal, parent)
            if isolated:
                if patch is None:
                    raise ValueError("Isolated repair needs an observed local_scope on this snapshot")
                if not patch.get("isolated_face_ids"):
                    raise ValueError("No editable faces remain in this scope after freezing sharp-edge incident faces")
                proposal = {**proposal, "isolated_scope": {"face_ids": patch["isolated_face_ids"]}}
            recipe = Recipe.parse(proposal, self.native_registry, source_image=self.source_image)
            details.update({"action": recipe.name, **recipe.payload(), "version": recipe.version})
            uses_source = isinstance(recipe, SourceRecipe) or isinstance(recipe, IsolatedRecipe) and recipe.uses_source
            if isinstance(recipe, IsolatedRecipe) and not uses_source and (blockers := patch["isolated_native_blockers"]):
                details["isolated_native_blockers"] = blockers
                raise ValueError("Isolated CGAL input blockers: " + ", ".join(blockers))
            if isinstance(recipe, Recipe):
                op, options = recipe.steps[0]
                if op == PATCH_REBUILD and parent.diagnostics.self_intersections > PATCH_MAX_PAIRS:
                    raise ValueError(f"Local reconstruction limit is {PATCH_MAX_PAIRS} intersection pairs on its input")
                if op == "cgal_fill_holes":
                    analysis = self.localize_node(parent)
                    if analysis["cgal_fillable_boundary_count"] != analysis["boundary_count"] or not analysis["boundary_count"]:
                        raise ValueError("CGAL hole filling requires every boundary region to be a fillable loop")
                if op == PATCH_REBUILD and len(options) == 3 and not any(
                    options[2] in pair for pair in self.intersection_pairs[parent.artifact]
                ):
                    raise ValueError("Seed face must occur in the measured intersection samples of this snapshot")
            key = (parent.artifact, recipe.name)
            existing_version = self.versions.get(recipe.name)
            if existing_version is not None and existing_version != recipe.version:
                raise ValueError("Extension name conflicts with a registered tool")
            if key in self.probed_extensions:
                raise ValueError("This recipe has already been proposed for the snapshot")
            if self.seen_tool(*key, recipe.version):
                raise ValueError("This version of the recipe was already used on the snapshot")
            self.probed_extensions.add(key)
            if uses_source:
                result = await self.executor.probe_extension(recipe, parent.artifact, source_image=self.source_image)
            else:
                result = await self.executor.probe_extension(recipe, parent.artifact)
            if result.get("version") != recipe.version:
                raise ValueError("Unexpected extension worker version")
            if 'failure' in result:
                failure = result['failure']
                if not isinstance(failure, str) or failure not in PROGRAM_FAILURES:
                    raise ValueError('Unexpected surface program failure status')
                validated_output = True
                details['failure_code'] = failure
                raise ValueError(PROGRAM_FAILURES[failure])
            output = result["artifact"]
            after, _, _ = await asyncio.to_thread(self.validate, output)
            validated_output = True
            details["after"] = after.report()
            details["measured_changes"] = {
                field: getattr(after, field) - getattr(parent.diagnostics, field) for field in DEFECTS
            }
            if patch is not None:
                if "zone_id" in patch:
                    details["intersection_zone"] = patch["zone_id"]
                await asyncio.to_thread(verify_patch, self.snapshots.load(parent.artifact),
                                        self.snapshots.load(output), patch)
            face_losses = result.get("face_losses", {})
            if face_losses:
                details["step_face_losses"] = face_losses
            explained_face_loss = face_losses.get("remove_flaps", 0)
            if after.self_intersections < parent.diagnostics.self_intersections:
                # The patch worker checks the output's outside faces and protected
                # segments before it can report any local face replacement.
                explained_face_loss += face_losses.get(PATCH_REBUILD, 0)
            equivalent_surface = False
            contains_shape_fix = isinstance(recipe, Recipe) and any(op == "occ_shape_fix" for op, _ in recipe.steps)
            union_loss = face_losses.get("manifold_union_components", 0)
            check_equivalence = contains_shape_fix or bool(face_losses.get("manifold_merge"))
            if uses_source or isinstance(recipe, IsolatedRecipe):
                deviation = await asyncio.to_thread(
                    surface_deviation, self.snapshots.load(parent.artifact), self.snapshots.load(output)
                )
                details["probe_fidelity"] = deviation
                limit = self.max_deviation if self.max_deviation is not None else DEFAULT_TOLERANCE
                if deviation.get("status") != "measured" or deviation["agreement_max"] > limit:
                    raise ValueError("Source or isolated extension exceeded the surface fidelity limit")
                equivalent_surface = deviation["symmetric_max"] <= limit
            if after.faces < parent.diagnostics.faces and (check_equivalence or union_loss):
                deviation = await asyncio.to_thread(
                    surface_deviation, self.snapshots.load(parent.artifact), self.snapshots.load(output)
                )
                details["probe_fidelity"] = deviation
                limit = DEFAULT_TOLERANCE if self.max_deviation is None else min(
                    DEFAULT_TOLERANCE, self.max_deviation
                )
                if deviation.get("status") == "measured":
                    equivalent_surface = check_equivalence and deviation["symmetric_max"] <= limit
                    # A Boolean union may erase interior surfaces, but its new exterior
                    # must remain on the old surface and qualify as a closed valid mesh.
                    if after.tier == 2 and deviation["repaired_to_source_max"] <= limit:
                        explained_face_loss += union_loss
            # A trial may be a planned intermediate step: its picture of the defects
            # is reported to the planner, not rejected here. A bounded cut is allowed
            # as well; the final export still has to pass the ordinary acceptance gate.
            if output == parent.artifact:
                raise ValueError("Extension did not change the snapshot")
            allowed_face_loss = int(parent.diagnostics.faces * MAX_PROBE_FACE_LOSS)
            if after.faces < parent.diagnostics.faces:
                details["face_loss"] = parent.diagnostics.faces - after.faces
            check_improvement(parent.diagnostics, after, equivalent_surface=equivalent_surface,
                              explained_face_loss=explained_face_loss + allowed_face_loss,
                              allow_regression=True)
            worsened = any(getattr(after, field) > getattr(parent.diagnostics, field) for field in DEFECTS)
            improved = any(getattr(after, field) < getattr(parent.diagnostics, field) for field in DEFECTS)
            intermediate = worsened or not improved
            if intermediate:
                details["intermediate"] = True
            probe_ms = round((perf_counter() - started) * 1000)
        except Exception as exc:
            if self.tool_trial and (not validated_output or not isinstance(exc, ValueError)):
                raise
            reason = str(exc) if isinstance(exc, (ValueError, RuntimeError)) else type(exc).__name__
            rejected = {**details, "status": "extension_rejected", "reason": reason}
            if protection := patch_protection_counts(reason):
                rejected["protection_conflicts"] = protection
            feedback = rejected.copy()
            if "source_tool" in feedback:
                feedback["source_tool"] = {key: value for key, value in feedback["source_tool"].items() if key != "code"}
            self.feedback.append(feedback)
            self.journal.agent_event(self.id, parent.id, "extension_rejected", rejected)
            return None
        if not automatic and local_scope is None:
            candidate_id = self.remember_recipe(parent, recipe)
            if candidate_id:
                details["tool_candidate_id"] = candidate_id
        self.extensions[key] = StagedExtension(recipe, output, probe_ms, after, local_scope, intermediate)
        self.versions[recipe.name] = recipe.version
        self.journal.agent_event(self.id, parent.id, "extension_registered", {
            **details, "input_artifact": parent.artifact, "output_artifact": output,
            "before": parent.diagnostics.report(), "probe_ms": probe_ms,
        })
        return recipe.name

    async def plan_with_feedback(self, state: SearchState) -> SearchState:
        parent, analysis = state["parent"], state["analysis"]
        candidates = self.remaining_actions(parent, analysis)
        actions = []
        model = self.model_planner
        reason, diagnosis, source = "No untried applicable tool", "", "controller"
        retry_extension = False
        observations = state.get('observations', [])
        regions = analysis['regions']
        focus = regions[(self.region_attempts[parent.artifact] // REGION_ATTEMPTS) % len(regions)] if regions else None
        compact = {**analysis, 'regions': [{key: region[key] for key in ('region_id', 'kind', 'face_count')}
                                           for region in regions], 'findings': analysis['findings'][:6]}
        zones = analysis.get("intersection_zones", [])
        compact["intersection_zones"] = [
            {key: value for key, value in zone.items() if key not in ("core_face_ids", "representative_pairs")}
            for zone in zones
        ]
        released = self.released_tools(parent, analysis)
        while candidates or self.extension_proposals < self.extension_budget or retry_extension or observations:
            if self.model_calls >= self.call_limit("planner") and not self.grant_budget("planner", state):
                reason = "Planner model call budget exhausted"
                self.budget_stop = "planner"
                break
            if self.stall_exceeded("planner", state):
                return {"halt": True, "pending_actions": []}
            tetgen = self.validate(parent.artifact)[2]
            related = [item for item in self.feedback if item.get("snapshot_artifact") == parent.artifact]
            other = [item for item in self.feedback if item.get("snapshot_artifact") != parent.artifact]
            context = {
                "target_tier": self.target, "snapshot_node": parent.id,
                "geometry": parent.diagnostics.report(), "local_analysis": compact,
                "root_cause": self.root_causes.get(parent.artifact),
                "tetgen_status": tetgen["status"] if tetgen else None,
                "remaining_tool_calls": self.budget - len(self.attempts),
                "remaining_model_calls": self.call_limit("planner") - self.model_calls,
                "observations_left": max(0, 8 - len(observations)
                                         if parent.artifact in self.visual_regions else 2 - len(observations)),
                "extension_proposals_left": max(0, self.extension_budget - self.extension_proposals),
                "current_trace": [step["name"] for step in parent.trace],
                "feedback": bounded_entries([*other[-4:], *related[-6:]], FEEDBACK_BUDGET_BYTES, 8),
                "case_hints": bounded_entries(state.get("case_hints", []), CASE_HINT_BUDGET_BYTES),
            }
            if focus:
                finding = next((item for item in analysis["findings"] if item["region_id"] == focus["region_id"]), {})
                context["region_focus"] = {**finding, **focus}
            if state["frontier"]:
                alternatives = [node for _, _, node in heapq.nsmallest(3, state["frontier"])]
                lower_crossings = min((node for _, _, node in state["frontier"]
                                       if node.diagnostics.self_intersections < parent.diagnostics.self_intersections),
                                      key=lambda node: node.diagnostics.self_intersections, default=None)
                if lower_crossings is not None and all(node.artifact != lower_crossings.artifact
                                                       for node in alternatives):
                    alternatives[-1] = lower_crossings
                context["alternative_snapshots"] = [
                    {"node": node.id, "geometry": node.diagnostics.report()}
                    for node in alternatives
                ]
            if self.economy_fallback is not None:
                context['economy_result'] = self.economy_fallback
            gate_observation = self.visual_gate_observations.get(parent.artifact)
            if gate_observation is not None and not any(item.get("visual_gate") for item in observations):
                observations = [*observations, gate_observation]
            if observations:
                context['observations'] = observations
                visual_images = [path for item in observations for path in (item.get("images") or [])]
                if visual_images:
                    context['visual_images'] = visual_images
                context['inspection_followup'] = (
                    "Evaluate a repair on the observed scope now. If still blocked, identify the missing "
                    "geometric measurement and request only that measurement."
                )
            else:
                cached = [item for (artifact, _), item in self.observation_cache.items() if artifact == parent.artifact]
                if cached:
                    context['observations'] = cached[-2:]
            if supplied := context.get('observations'):
                context["observed_requests"] = [item["request_key"] for item in supplied if "request_key" in item]
            visual_rejected = parent.artifact in self.visual_regions
            observation_limit = 8 if visual_rejected else 2
            if (regions or visual_rejected) and len(observations) < observation_limit and self.model_calls + 1 < self.call_limit("planner"):
                context['inspection_available'] = sorted(analysis.get("region_counts") or
                                                         {region['kind'] for region in regions})
                if zones:
                    context["intersection_zone_ids"] = [zone["zone_id"] for zone in zones]
            if parent.artifact in self.junction_reviews:
                context["local_repair_review"] = {
                    "junctions": analysis.get("junction_candidates", []),
                    "reason": "Previous attempts did not improve this mixed-defect snapshot. "
                              "Evaluate a bounded edit or state which geometric evidence is still missing.",
                }
            evidence = {}
            if self.extension_proposals < self.extension_budget:
                reusable = self.reusable_extensions(parent)
                if reusable:
                    context["reusable_extensions"] = bounded_entries([
                        {"name": name, **extension.description()}
                        for name, extension in reversed(reusable.items())
                    ], FEEDBACK_BUDGET_BYTES, 3)
                context["validated_tool_versions"] = bounded_entries(
                    [released_entry(item) for item in reversed(released)
                     if (parent.artifact, item.name) not in self.probed_extensions],
                    FEEDBACK_BUDGET_BYTES, 3,
                )
                try:
                    evidence = await asyncio.to_thread(self.find_extension_evidence, parent, True)
                except Exception as exc:
                    evidence = {"status": "unavailable", "error": type(exc).__name__}
                evidence = dict(evidence)
                d = parent.diagnostics
                if self.native_tools and (d.open_edges or d.nonmanifold_edges or d.nonmanifold_vertices
                                          or d.self_intersections):
                    evidence["native_composition"] = {
                        "blockers": [name for name in ("open_edges", "nonmanifold_edges", "reversed_edges",
                                                      "nonmanifold_vertices", "duplicate_faces",
                                                      "degenerate_faces") if getattr(d, name)],
                        "boundary_loops": analysis["boundary_count"],
                        "cgal_fillable_loops": analysis["cgal_fillable_boundary_count"],
                        "same_component_intersection_samples": analysis["same_component_pairs"],
                        "cross_component_intersection_samples": analysis["cross_component_pairs"],
                    }
                patch_tool = self.native_tools.get(PATCH_REBUILD)
                if patch_tool:
                    if PATCH_ISOLATED in patch_tool.capabilities:
                        evidence["isolated_native_patch_available"] = True
                    blockers = [name for name in ("nonmanifold_edges", "nonmanifold_vertices", "reversed_edges",
                                                  "duplicate_faces", "degenerate_faces") if getattr(d, name)]
                    if d.self_intersections > PATCH_MAX_PAIRS:
                        blockers.append(f"intersection_pairs_over_{PATCH_MAX_PAIRS}")
                    if blockers:
                        evidence["local_rebuild_blockers"] = blockers
                    elif PATCH_SEED_FACE in patch_tool.capabilities:
                        pairs = self.intersection_pairs[parent.artifact]
                        incidence = Counter(face for pair in pairs for face in pair)
                        seed_faces = sorted(incidence, key=lambda face: (incidence[face], face))[:8]
                        if seed_faces:
                            evidence["local_rebuild_seeds"] = [
                                {"seed_face": face, "sampled_intersection_pairs": incidence[face]}
                                for face in seed_faces
                            ]
                        else:
                            evidence["local_rebuild_blockers"] = ["no sampled intersection pairs"]
                context.update(
                    extension_operators={name: description for name, description in OPERATORS.items()
                                         if (name not in NATIVE_OPERATORS or name in self.native_registry)
                                         and (name != PATCH_REBUILD or d.self_intersections <= PATCH_MAX_PAIRS)
                                         and (name != "cgal_fill_holes"
                                              or (analysis["cgal_fillable_boundary_count"]
                                                  and not analysis.get("design_like_boundary_count", 0)))},
                    extension_max_steps=MAX_STEPS,
                    extension_evidence=evidence,
                )
                if evidence.get('surface_program_patches'):
                    context['program_operators'] = PROGRAM_OPERATORS
                if self.source_sandbox:
                    context['source_tool_environment'] = {
                        'languages': ['python', 'cpp'], 'max_code_characters': MAX_SOURCE,
                        'max_purpose_characters': MAX_SOURCE_PURPOSE,
                        'libraries': self.source_sandbox.libraries,
                        'probe_surface_deviation_limit': (
                            self.max_deviation if self.max_deviation is not None else DEFAULT_TOLERANCE
                        ),
                    }
            descriptions = self.extension_descriptions(parent.artifact, candidates)
            if descriptions:
                context["extension_tools"] = descriptions
            self.record_context(parent, "planner", context)
            for attempt in range(2):
                if self.model_calls + 1 >= self.call_limit("planner"):
                    context.pop('inspection_available', None)
                self.model_calls += 1
                try:
                    actions, reason, diagnosis, proposal = await asyncio.to_thread(model.make_plan, candidates, context)
                    source = "model"
                    self.planner_replies += 1
                    break
                except PlannerError as exc:
                    retry = attempt == 0 and exc.retryable and self.model_calls < self.call_limit("planner")
                    self.journal.agent_event(self.id, parent.id, "planner", {
                        "source": "model_error", "error": str(exc), "retrying": retry,
                        "halted": not retry and not exc.invalid_output,
                    })
                    if not retry:
                        if exc.invalid_output:
                            actions = [name for name in candidates if not name.startswith("ext_")]
                            reason, source = str(exc), "rules_fallback"
                            diagnosis, proposal = "Use measured defects and eligible built-in tools.", None
                            break
                        return {"halt": True, "pending_actions": [], "inspection_request": None}
                    context["previous_request_error"] = str(exc)
                    await asyncio.sleep(0.5)
            if isinstance(proposal, InspectRegions):
                return {'inspection_request': proposal, 'pending_actions': []}
            if isinstance(proposal, RestoreRequest):
                return {'restore_request': proposal, 'pending_actions': []}
            if proposal is None:
                d = parent.diagnostics
                if (not actions and parent.artifact not in self.visual_inspections
                        and self.source_sandbox is not None and self.model_calls + 1 < self.call_limit("planner")):
                    self.visual_inspections.add(parent.artifact)
                    try:
                        import numpy as np

                        from geometry.render import render_view, render_views
                        visual_dir = Path(self.snapshots.root).parent / "visual"
                        views = [render_views(self.snapshots.load(self.root_artifact), visual_dir,
                                              f"{self.id}-{parent.id}-auto-before", size=480)]
                        if self.root_artifact != parent.artifact:
                            views.append(render_views(self.snapshots.load(parent.artifact), visual_dir,
                                                      f"{self.id}-{parent.id}-auto-after", size=480))
                        labels = ["before side", "before front", "before top"]
                        labels += ["after side", "after front", "after top"] if len(views) > 1 else []
                        parent_mesh = self.snapshots.load(parent.artifact)
                        span = max(float(np.ptp(parent_mesh.points, axis=0).max()), 1e-300)
                        centers, radius = self.visual_closeups(parent_mesh, self.intersection_pairs.get(parent.artifact, []), span)
                        zoom_images = []
                        for index, center in enumerate(centers):
                            zoom_images.append(render_view(self.snapshots.load(self.root_artifact), visual_dir /
                                                           f"{self.id}-{parent.id}-auto-before-zoom{index}", "side",
                                                           size=480, center=tuple(center), radius=radius))
                            if self.root_artifact != parent.artifact:
                                zoom_images.append(render_view(parent_mesh, visual_dir /
                                                               f"{self.id}-{parent.id}-auto-after-zoom{index}", "side",
                                                               size=480, center=tuple(center), radius=radius))
                            labels += ["before zoom site " + str(index)] + (["after zoom site " + str(index)]
                                                                           if self.root_artifact != parent.artifact else [])
                        observation = {"tool": "visual", "labels": labels,
                                       "images": [str(path) for group in views for path in group]
                                                 + [str(path) for path in zoom_images],
                                       "note": "No text candidate was left. Look at these views, identify how the "
                                               "remaining defect arose, then propose the operation that removes that cause."}
                        observations = [*observations, observation]
                        self.journal.agent_event(self.id, parent.id, "planner_observation", {
                            "tool": "visual", "images": observation["images"]})
                        continue
                    except Exception as exc:
                        self.journal.agent_event(self.id, parent.id, "planner_observation", {
                            "tool": "visual", "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                followups = self.visual_followups.get(parent.artifact, 0)
                if (not actions and followups < 3
                        and (parent.artifact in self.visual_inspections
                             or any(item.get("tool") == "visual" for item in observations))
                        and self.source_sandbox is not None
                        and self.model_calls + 1 < self.call_limit("planner")):
                    self.visual_followups[parent.artifact] = followups + 1
                    review = {
                        "snapshot_node": parent.id, "snapshot_artifact": parent.artifact,
                        "status": "review_after_visual",
                        "reason": "You have just seen the rendered before/after views. Empty actions are not "
                                  "acceptable now: either propose a source tool (extension) that removes the cause "
                                  "you see, or state the concrete geometric blocker with its measured counts. Use "
                                  "face_normals, the boundary/normal evidence and the view geometry to build it.",
                    }
                    self.feedback.append(review)
                    self.journal.agent_event(self.id, parent.id, "planner_review", review)
                    continue
                if (not actions and self.source_sandbox and self.extension_proposals < self.extension_budget
                        and (zones or analysis.get("winding_cycles")) and source == "model"
                        and parent.artifact not in self.local_evidence_reviews
                        and self.model_calls < self.call_limit("planner")):
                    self.local_evidence_reviews.add(parent.artifact)
                    review = {
                        "snapshot_node": parent.id, "snapshot_artifact": parent.artifact,
                        "status": "review_untried_local_evidence",
                        "reason": "Choose a measurable scoped source trial using the local evidence, or identify "
                                  "the specific constraint that makes the local trial infeasible. If most measured "
                                  "pairs lie outside the observed patch, state those counts: a global source tool "
                                  "is then acceptable.",
                    }
                    self.feedback.append(review)
                    self.journal.agent_event(self.id, parent.id, "planner_review", review)
                    continue
                if (d.open_edges and d.self_intersections and (d.nonmanifold_edges or d.nonmanifold_vertices)
                        and self.region_attempts[parent.artifact] > 0 and analysis.get("junction_candidates")
                        and self.extension_proposals < self.extension_budget and parent.artifact not in self.junction_reviews
                        and source == "model" and self.model_calls < self.call_limit("planner")):
                    self.junction_reviews.add(parent.artifact)
                    self.journal.agent_event(self.id, parent.id, "planner_review", {
                        "status": "review_nonmanifold_junction", "proposed_actions": actions,
                    })
                    continue
                if (not actions and evidence.get('surface_program_patches') and not retry_extension
                        and parent.artifact not in self.program_plan_reviews
                        and self.model_calls < self.call_limit("planner")):
                    self.program_plan_reviews.add(parent.artifact)
                    review = {'snapshot_node': parent.id, 'snapshot_artifact': parent.artifact,
                              'status': 'untried_surface_program',
                              'reason': 'Compose a program from the verified patch evidence and program_operators.'}
                    self.feedback.append(review)
                    self.journal.agent_event(self.id, parent.id, 'planner_review', review)
                    continue
                if (not actions and evidence.get('horizontal_overlap_patches')
                        and parent.artifact not in self.horizontal_plan_reviews
                        and self.model_calls < self.call_limit("planner")):
                    recipe = Recipe.parse({'steps': [{'op': 'retriangulate_horizontal_patch'}]}, self.native_registry)
                    if (parent.artifact, recipe.name) not in self.probed_extensions:
                        self.horizontal_plan_reviews.add(parent.artifact)
                        self.feedback.append({'snapshot_node': parent.id, 'snapshot_artifact': parent.artifact,
                                              'status': 'untried_supported_extension',
                                              'operator': 'retriangulate_horizontal_patch',
                                              'reason': 'Review the verified horizontal patch before ending the plan.'})
                        self.journal.agent_event(self.id, parent.id, 'planner_review', self.feedback[-1])
                        continue
                break
            name = await self.stage_extension(parent, proposal)
            if name is not None:
                actions.insert(0, name)
            if name is not None or self.extension_proposals >= self.extension_budget or (actions and retry_extension):
                break
            retry_extension = True
        self.journal.plan(self.id, parent.id, source, actions, reason, planner_event={
            "source": source, "diagnosis": diagnosis, "actions": actions, "reason": reason,
            "feedback_count": len(self.feedback),
        })
        return {"pending_actions": actions, "plan_source": source,
                "plan_diagnosis": diagnosis, "plan_reason": reason, "inspection_request": None,
                "focus_region": focus["region_id"] if focus else None}

    def visual_closeups(self, mesh, pairs, span, radius_scale=0.035, max_centers=2):
        """Centres of the small defect sites (open edges, then intersection pairs)."""
        import numpy as np

        from geometry.mesh import edges
        points, faces = mesh.points, mesh.faces
        incidence = edges(faces)
        mids = [((points[a] + points[b]) * 0.5, a, b) for (a, b), items in incidence.items()
                if len(items) == 1]
        if not mids and pairs:
            mids = [(points[faces[a]].mean(axis=0), None, None) for a, _ in pairs[:4]
                    if len(np.unique(faces[a])) == 3]
        radius = max(radius_scale * span, 1e-9)
        centers = []
        for middle, _, _ in mids:
            if all(np.linalg.norm(middle - center) > radius for center in centers):
                centers.append(middle)
            if len(centers) >= max_centers:
                break
        return centers, radius

    def changed_centers(self, root_mesh, node_mesh, span, radius_scale=0.04, max_centers=2):
        """Centres where the result differs from the input (missing or added surface)."""
        import numpy as np
        from scipy.spatial import cKDTree

        radius = max(radius_scale * span, 1e-9)
        threshold = max(0.002 * span, 1e-9)
        centers = []
        for source, target in ((root_mesh, node_mesh), (node_mesh, root_mesh)):
            tree = cKDTree(target.points)
            centroids = source.points[source.faces].mean(axis=1)
            distances, _ = tree.query(centroids)
            far = np.flatnonzero(distances > threshold)
            for index in far[np.argsort(-distances[far])][:64]:
                point = centroids[index]
                if all(np.linalg.norm(point - center) > radius for center in centers):
                    centers.append(point)
                if len(centers) >= max_centers:
                    return centers, radius
        return centers, radius

    def predecessor_artifact(self, node: Node) -> str | None:
        """Artifact this node was produced from (its own parent, or the resumed node's parent)."""
        db = self.journal.db
        row = db.execute("SELECT parent FROM nodes WHERE id=?", (node.id,)).fetchone()
        if (not row or row[0] is None) and self.resume_origin is not None:
            row = db.execute("SELECT parent FROM nodes WHERE id=?", (self.resume_origin[1],)).fetchone()
        if row and row[0] is not None:
            parent = db.execute("SELECT artifact FROM nodes WHERE id=?", (row[0],)).fetchone()
            if parent:
                return parent[0]
        return None

    async def visual_gate(self, node: Node) -> bool:
        """Review an otherwise acceptable result before it can become the winner."""
        if not self.visual_review or self.model_planner is None:
            return True
        if node.artifact in self.visual_verdicts:
            return node.artifact not in self.visual_failures
        try:
            import numpy as np

            from geometry.render import render_view, render_views
            visual_dir = Path(self.snapshots.root).parent / "visual"
            root_mesh = self.snapshots.load(self.root_artifact)
            node_mesh = self.snapshots.load(node.artifact)
            low = root_mesh.points.min(axis=0)
            high = root_mesh.points.max(axis=0)
            window_center = [float(c) for c in (low + high) * 0.5]
            span = max(float(np.ptp(root_mesh.points, axis=0).max()), 1e-300)
            window_radius = span / 2.0
            views = render_views(root_mesh, visual_dir, f"{self.id}-{node.id}-root", size=480,
                                 center=tuple(window_center), radius=window_radius)
            views += render_views(node_mesh, visual_dir, f"{self.id}-{node.id}-result", size=480,
                                  center=tuple(window_center), radius=window_radius)
            labels = ["original side", "original front", "original top",
                      "result side", "result front", "result top"]
            images = [str(path) for path in views]
            mapping = {}
            for view in ("side", "front", "top"):
                mapping[f"original {view}"] = {"artifact": self.root_artifact, "view": view,
                                               "center": window_center, "radius": window_radius, "size": 480}
                mapping[f"result {view}"] = {"artifact": node.artifact, "view": view,
                                             "center": window_center, "radius": window_radius, "size": 480}
            centers, radius = self.changed_centers(root_mesh, node_mesh, span)
            if not centers:
                centers, radius = self.visual_closeups(
                    node_mesh, self.intersection_pairs.get(node.artifact, []), span)
            for index, center in enumerate(centers):
                for tag, mesh, artifact in (("original", root_mesh, self.root_artifact),
                                            ("result", node_mesh, node.artifact)):
                    path = render_view(mesh, visual_dir / f"{self.id}-{node.id}-{tag}-zoom{index}", "side",
                                       size=480, center=tuple(center), radius=radius)
                    images.append(str(path))
                    labels.append(f"{tag} zoom {index}")
                    mapping[f"{tag} zoom {index}"] = {"artifact": artifact, "view": "side",
                                                      "center": [float(c) for c in center],
                                                      "radius": float(radius), "size": 480}
            self.visual_views[node.artifact] = mapping
            question = (
                "Compare the original views with the result views, including the closeups of the changed "
                "regions. A repair must fix the defect on the same object: a gap or hole that was missing should "
                "now be covered by a surface continuous with the surrounding sheet, not merely sewn at its rim; "
                "designed openings (windows, portholes) must stay open; there must be no missing or extra parts, "
                "no folded surfaces and no stray bridging bands. Report only what you can see.")
            review = await asyncio.to_thread(
                self.model_planner.review_images, question, images,
                context={"run_id": self.id, "snapshot_node": node.id, "labels": labels})
            review = {**review, "images": images, "labels": labels}
        except Exception as exc:
            review = {"looks_correct": True, "issues": [],
                      "notes": f"visual review unavailable: {type(exc).__name__}: {str(exc)[:200]}"}
            self.journal.agent_event(self.id, node.id, "visual_review",
                                     {"status": "error", "error": str(exc)[:300]})
        self.visual_verdicts[node.artifact] = review
        if not review.get("looks_correct", True):
            self.visual_failures.add(node.artifact)
            issues = review.get("issues", [])
            diff = {"last_step": {"status": "unavailable"},
                    "vs_original": {"status": "unavailable"}}
            region_map: dict[str, dict] = {}
            public_regions = []
            try:
                node_mesh = self.snapshots.load(node.artifact)
                predecessor = self.predecessor_artifact(node)
                raw = {}
                if predecessor and predecessor != node.artifact:
                    raw["last_step"] = changed_face_regions(self.snapshots.load(predecessor), node_mesh,
                                                            max_face_ids=2000)
                if self.root_artifact and self.root_artifact != node.artifact:
                    raw["vs_original"] = changed_face_regions(self.snapshots.load(self.root_artifact), node_mesh,
                                                              max_face_ids=2000)
                for diff_name, data in raw.items():
                    entry = {"face_counts": data.get("face_counts"), "regions": []}
                    for side in ("added", "removed"):
                        mesh_kind = ("current" if side == "added"
                                     else ("predecessor" if diff_name == "last_step" else "original"))
                        for region in data.get(f"{side}_regions", []):
                            region_id = f"V{len(region_map) + 1}"
                            face_ids = list(region.get("face_ids", []))
                            region_map[region_id] = {
                                "face_ids": face_ids, "mesh": mesh_kind,
                                "predecessor": predecessor if mesh_kind == "predecessor" else None,
                                "side": side, "diff": diff_name,
                            }
                            public = {"region_id": region_id, "diff": diff_name, "side": side,
                                      "face_count": region.get("face_count"),
                                      "face_ids_truncated": region.get("face_ids_truncated", False),
                                      "sample_face_ids": face_ids[:4],
                                      "area": region.get("area"), "centroid": region.get("centroid"),
                                      "bbox_diagonal": region.get("bbox_diagonal"),
                                      "mean_normal": region.get("mean_normal")}
                            entry["regions"].append(public)
                            public_regions.append(public)
                    diff[diff_name] = entry
                diff["regions"] = public_regions
                self.visual_regions[node.artifact] = region_map
            except Exception as exc:
                diff = {"status": "error", "error": type(exc).__name__}
            reason = ("A visual review of this otherwise acceptable result rejected it: "
                      + "; ".join(str(item) for item in issues))
            observation = {
                "tool": "visual", "visual_gate": True,
                "labels": review.get("labels", []), "images": review.get("images", []),
                "issues": [str(item) for item in issues],
                "note": "These are the images that rejected the result. feedback.visual_evidence "
                        "has face-level diffs (last_step and vs_original). Inspect a whole region with "
                        "{\"inspect\":{\"visual_region\":\"V1\",\"rings\":0}} (added regions come from "
                        "the result, removed regions from the original or predecessor surface), or seed "
                        "up to 64 face_ids; then scope the source tool to those faces or state the "
                        "measured blocker.",
            }
            self.visual_gate_observations[node.artifact] = observation
            self.feedback.append({
                "snapshot_node": node.id, "snapshot_artifact": node.artifact,
                "status": "visual_review_failed", "issues": issues,
                "visual_evidence": diff, "reason": reason})
            self.journal.agent_event(self.id, node.id, "visual_review",
                                     {"status": "failed", **review, "visual_evidence": diff})
            return False
        self.journal.agent_event(self.id, node.id, "visual_review", {"status": "passed", **review})
        return True

    async def observe_plan(self, state: SearchState) -> SearchState:
        parent = state["parent"]
        request = state["inspection_request"]
        if request.image is not None and request.pixel is not None:
            import numpy as np

            from geometry.localize import face_normals
            from geometry.render import render_face_buffer
            x, y = request.pixel
            probes = {}
            counterpart = request.image
            for first, second in (("original", "result"), ("result", "original"),
                                  ("before", "after"), ("after", "before")):
                if counterpart.startswith(first + " "):
                    counterpart = second + counterpart[len(first):]
                    break
            for label in dict.fromkeys((request.image, counterpart)):
                info = self.visual_views.get(parent.artifact, {}).get(label)
                if info is None:
                    probes[label] = {"error": "image label is not available on this snapshot"}
                    continue
                size = int(info["size"])
                center = tuple(info["center"]) if info.get("center") is not None else None
                mesh = self.snapshots.load(info["artifact"])
                face_buffer, depth_buffer = render_face_buffer(
                    mesh, info["view"], size=size, center=center, radius=info.get("radius"))
                if not (0 <= x < size and 0 <= y < size):
                    probes[label] = {"error": "pixel outside the image"}
                    continue
                face_id = int(face_buffer[y, x])
                window = np.unique(face_buffer[max(0, y - 1):y + 2, max(0, x - 1):x + 2])
                probe = {"artifact": info["artifact"], "view": info["view"],
                         "face_id": face_id,
                         "window_face_ids": [int(item) for item in window if item >= 0],
                         "depth": round(float(depth_buffer[y, x]), 8) if face_id >= 0 else None}
                if face_id >= 0:
                    probe["face"] = {
                        "vertex_ids": [int(v) for v in mesh.faces[face_id]],
                        "points": [[round(float(c), 8) for c in point]
                                   for point in mesh.points[mesh.faces[face_id]]],
                        "normal": [round(float(c), 6) for c in face_normals(mesh.points, mesh.faces)[face_id]],
                    }
                probes[label] = probe
            observation = {"tool": "pixel_probe", "image": request.image, "pixel": [x, y],
                           "probes": probes}
            self.journal.agent_event(self.id, parent.id, "planner_observation", observation)
            return {'observations': [*state.get('observations', []), observation],
                    'inspection_request': None}
        if request.visual_region:
            from geometry.diff import region_evidence
            region = self.visual_regions.get(parent.artifact, {}).get(request.visual_region)
            if region is None:
                observation = {"tool": "inspect_regions", "error": f"unknown visual region {request.visual_region}"}
            else:
                artifact = {"current": parent.artifact, "original": self.root_artifact,
                            "predecessor": region.get("predecessor")}[region["mesh"]]
                mesh = self.snapshots.load(artifact)
                evidence = region_evidence(mesh, region["face_ids"])
                observation = {"tool": "inspect_regions", "visual_region": request.visual_region,
                               "mesh": region["mesh"],
                               "region": {key: value for key, value in region.items() if key != "face_ids"},
                               "evidence": evidence}
            self.journal.agent_event(self.id, parent.id, "planner_observation", observation)
            return {'observations': [*state.get('observations', []), observation],
                    'inspection_request': None}
        if (request.kind == "visual" and not (request.region_ids or request.face_ids
                                              or request.edge or request.zone_id or request.offset)):
            import numpy as np

            from geometry.render import render_view, render_views
            visual_dir = Path(self.snapshots.root).parent / "visual"
            views = [render_views(self.snapshots.load(self.root_artifact), visual_dir,
                                  f"{self.id}-{parent.id}-before", size=480)]
            if self.root_artifact != parent.artifact:
                views.append(render_views(self.snapshots.load(parent.artifact), visual_dir,
                                          f"{self.id}-{parent.id}-after", size=480))
            labels = ["before side", "before front", "before top"]
            labels += ["after side", "after front", "after top"] if len(views) > 1 else []
            parent_mesh = self.snapshots.load(parent.artifact)
            span = max(float(np.ptp(parent_mesh.points, axis=0).max()), 1e-300)
            centers, radius = self.visual_closeups(parent_mesh, self.intersection_pairs.get(parent.artifact, []), span)
            zoom_images = []
            for index, center in enumerate(centers):
                zoom_images.append(render_view(self.snapshots.load(self.root_artifact), visual_dir /
                                               f"{self.id}-{parent.id}-before-zoom{index}", "side",
                                               size=480, center=tuple(center), radius=radius))
                if self.root_artifact != parent.artifact:
                    zoom_images.append(render_view(parent_mesh, visual_dir /
                                                   f"{self.id}-{parent.id}-after-zoom{index}", "side",
                                                   size=480, center=tuple(center), radius=radius))
                labels += ["before zoom site " + str(index)] + (["after zoom site " + str(index)]
                                                               if self.root_artifact != parent.artifact else [])
            observation = {"tool": "visual", "labels": labels,
                           "images": [str(path) for group in views for path in group]
                                     + [str(path) for path in zoom_images]}
            self.journal.agent_event(self.id, parent.id, "planner_observation", {
                "tool": "visual", "images": observation["images"]})
            return {'observations': [*state.get('observations', []), observation],
                    'inspection_request': None}
        key = (parent.artifact, request.cache_key())
        observation = self.observation_cache.get(key)
        if observation is None:
            observation = await inspect_snapshot(request, state['analysis'], self.snapshots.load(parent.artifact),
                                                 self.intersection_pairs[parent.artifact])
            observation["request_key"] = key[1]
            if patch := observation.get("neighborhood"):
                scope = f"patch_{uuid.uuid4().hex[:12]}"
                self.observed_patches[(parent.artifact, scope)] = patch
                observation["local_scope"] = scope
            self.observation_cache[key] = observation
            if len(self.observation_cache) > 64:
                self.observation_cache.popitem(last=False)
        else:
            self.observation_cache.move_to_end(key)
            observation = {**observation, "cached": True}
        self.journal.agent_event(self.id, parent.id, 'planner_observation', observation)
        return {'observations': [*state.get('observations', []), observation], 'inspection_request': None}

    async def dispatch_plan(self, state: SearchState) -> SearchState:
        parent, actions = state["parent"], state["pending_actions"]
        model = self.model_executor
        if self.executor_model_calls >= self.call_limit("executor") and not self.grant_budget("executor", state):
            self.budget_stop = "executor"
            # Running out of authorisation budget ends the search with the best
            # snapshot so far. It is not a tool failure and must not fail the run:
            # the caller can still recover the best candidate for review.
            self.journal.agent_event(self.id, parent.id, "executor_dispatch", {
                "source": "controller", "error": "Executor model call budget exhausted",
                "halted": True,
            })
            return {"halt": True, "dispatched_action": None}
        if self.stall_exceeded("executor", state):
            self.journal.agent_event(self.id, parent.id, "executor_dispatch", {
                "source": "controller", "error": "Executor model call stalled", "halted": True,
            })
            return {"halt": True, "dispatched_action": None}
        extensions = self.extension_descriptions(parent.artifact, actions)
        intermediates = [name for name in actions if extensions.get(name, {}).get("intermediate")]
        context = {
            "snapshot_node": parent.id, "target_tier": self.target,
            "geometry": parent.diagnostics.report(), "local_analysis": state["analysis"],
            "plan": {"diagnosis": state["plan_diagnosis"], "reason": state["plan_reason"], "actions": actions},
            "latest_feedback": self.feedback[-1] if self.feedback else None,
            **({"extension_tools": extensions} if extensions else {}),
            **({"intermediate_actions": intermediates} if intermediates else {}),
        }
        self.record_context(parent, "executor", context)
        for attempt in range(2):
            self.executor_model_calls += 1
            try:
                action, reason = await asyncio.to_thread(model.dispatch, actions, context)
                break
            except PlannerError as exc:
                retry = (attempt == 0 and exc.retryable
                         and self.executor_model_calls < self.call_limit("executor"))
                self.journal.agent_event(self.id, parent.id, "executor_dispatch", {
                    "source": "model_error", "error": str(exc), "retrying": retry, "halted": not retry,
                })
                if not retry:
                    return {"halt": True, "dispatched_action": None}
                context["previous_request_error"] = str(exc)
                await asyncio.sleep(0.5)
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

    async def restore_source(self, state: SearchState) -> SearchState:
        """Replace a result region with the same original region (visual diff V ids)."""
        parent, request = state["parent"], state["restore_request"]
        regions = self.visual_regions.get(parent.artifact, {})
        current_region = regions.get(request.current_region)
        original_region = regions.get(request.original_region)
        problem = None
        if current_region is None or original_region is None:
            problem = "unknown visual region id for this snapshot"
        elif current_region.get("side") != "added" or current_region.get("mesh") != "current":
            problem = (f"{request.current_region} is not an added region of the result; "
                       "restore needs a current added region")
        elif original_region.get("side") != "removed" or original_region.get("mesh") != "original":
            problem = (f"{request.original_region} is not a removed region of the original; "
                       "restore needs an original removed region")
        if problem is not None:
            feedback = {"snapshot_node": parent.id, "snapshot_artifact": parent.artifact,
                        "status": "restore_rejected", "reason": problem,
                        "current_region": request.current_region,
                        "original_region": request.original_region}
            self.feedback.append(feedback)
            self.journal.agent_event(self.id, parent.id, "executor_feedback", feedback)
            return {"restore_request": None, "pending_actions": []}
        action = f"restore_source_region:{request.current_region}<-{request.original_region}"
        key = (parent.artifact, action)
        frontier = state["frontier"].copy()
        best = state["best"]
        if key in self.attempts or len(self.attempts) >= self.budget:
            return {"restore_request": None, "pending_actions": []}
        self.attempts[key] = None
        try:
            current_mesh = self.snapshots.load(parent.artifact)
            original_mesh = self.snapshots.load(self.root_artifact)
            mesh, stats = transplant_regions(current_mesh, original_mesh,
                                             current_region["face_ids"], original_region["face_ids"])
            artifact = self.snapshots.save(mesh)
            step = {"name": "restore_source_region", "version": "restore-v1",
                    "restore": {"current_region": request.current_region,
                                "original_region": request.original_region}}
            trace = [*parent.trace, step]
            node = self.record(parent.id, artifact, "restore_source_region", "visual_restore", trace,
                               depth=parent.depth + 1, trace_step=step, restore=stats)
        except Exception as exc:
            self.attempts[key] = None
            feedback = {"snapshot_node": parent.id, "snapshot_artifact": parent.artifact,
                        "status": "restore_failed", "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
                        "current_region": request.current_region,
                        "original_region": request.original_region}
            self.feedback.append(feedback)
            self.journal.agent_event(self.id, parent.id, "executor_feedback", feedback)
            return {"restore_request": None, "pending_actions": []}
        self.attempts[key] = node
        feedback = {
            "snapshot_node": parent.id, "snapshot_artifact": parent.artifact,
            "action": "restore_source_region", "status": "restored",
            "current_region": request.current_region, "original_region": request.original_region,
            "restore": stats, "before": parent.diagnostics.report(),
            "after": node.diagnostics.report(), "achieved_tier": node.tier,
            "measured_changes": {name: getattr(node.diagnostics, name) - getattr(parent.diagnostics, name)
                                 for name in ("vertices", "faces", "degenerate_faces", "duplicate_faces",
                                              "open_edges", "reversed_edges", "nonmanifold_edges",
                                              "self_intersections", "nonmanifold_vertices")},
        }
        self.feedback.append(feedback)
        self.journal.agent_event(self.id, parent.id, "executor_feedback", feedback)
        if self.acceptable(node) and await self.visual_gate(node):
            return {"winner": node, "restore_request": None, "pending_actions": []}
        rank = self.priority(node)
        heapq.heappush(frontier, (self.frontier_priority(node), node.id, node))
        if rank < self.priority(best):
            best = node
        heapq.heappush(frontier, (self.frontier_priority(parent), parent.id, parent))
        return {"frontier": frontier, "best": best, "restore_request": None, "pending_actions": []}

    async def return_feedback(self, state: SearchState) -> SearchState:
        parent, action, result = state["parent"], state["dispatched_action"], state["result_node"]
        detail = None
        if action is None:
            self.rejections.setdefault(parent.artifact, set()).update(state["pending_actions"])
            status, issue, reason = "executor_rejected", "plan_rejected", state["dispatch_reason"]
        else:
            status, report = self.journal.action_outcome(self.id, parent.id, action)
            issue, reason = None, None
            if status == "failed":
                # The message names the unmet precondition, which is what lets the
                # planner choose a prerequisite instead of retrying the same tool.
                message = str(report.get("error") or "")
                error = message.lower()
                issue = next((tag for text, tag in (
                    ("requires multiple components", "requires_multiple_components"),
                    ("notmanifold", "input_not_manifold"),
                    ("timeout", "tool_timeout"),
                    ("changed the triangular face topology", "triangle_topology_changed"),
                ) if text in error), "tool_error")
                detail = self.model_executor.clean_text(message)[:400]
            elif status == "no_change":
                issue = "unchanged_snapshot"
            elif result is not None and result.tier < self.target:
                issue = "target_not_met"
            elif result is not None and not self.acceptable(result):
                limit = self.fidelity_limit(result)
                if limit is not None and self.within_fidelity(result.artifact, limit):
                    # Agreement is inside the bound, so the rejection came from the
                    # surface-preservation guard. Name the actual metric instead of
                    # reporting a fidelity_limit the Planner can only read as a bug.
                    report = self.dropped_source_report(result.artifact, limit)
                    issue = "surface_loss"
                    detail = (
                        f"Lost source surface: {report.get('lost_outside_fraction', 0.0) * 100:.2f}% of the "
                        f"original area is away from the result and outside it "
                        f"(limit {self.dropped_shell_area_limit * 100:.0f}%); whole shells dropped "
                        f"{report.get('dropped_area_fraction', 0.0) * 100:.2f}%. Agreement "
                        f"{self.fidelity(result.artifact)['agreement_max']:.6g} <= {limit:.6g} is NOT enough: "
                        "the result omitted or moved away from real source surface. Choose a "
                        "detail-preserving method instead of repeating that rebuild."
                    )
                else:
                    issue = "fidelity_limit"
                    detail = (f"Deviation from the original input: {self.fidelity(result.artifact)['agreement_max']:.6g}; "
                              f"limit: {limit:.6g}" if limit is not None else "Surface-preservation guard rejected the result.")
        improved = result is not None and self.priority(result) < self.priority(parent)
        self.region_attempts[parent.artifact] = 0 if improved else self.region_attempts[parent.artifact] + 1
        feedback = {"snapshot_node": parent.id, "snapshot_artifact": parent.artifact,
                    "action": action, "status": status,
                    "focus_region": state.get("focus_region"), "region_attempts": self.region_attempts[parent.artifact],
                    "issue": issue, "reason": reason, "before": parent.diagnostics.report(),
                    "after": result.diagnostics.report() if result is not None else None,
                    "achieved_tier": result.tier if result is not None else parent.tier}
        if detail:
            feedback["error_detail"] = detail
            if protection := patch_protection_counts(detail):
                feedback["protection_conflicts"] = protection
        if result is not None:
            feedback["measured_changes"] = {
                name: feedback["after"][name] - feedback["before"][name] for name in DEFECTS
            }
        elif status == "no_change":
            feedback["measured_changes"] = dict.fromkeys(DEFECTS, 0)
        model = self.model_executor
        if self.executor_assess and not self.economy and issue is not None and action is not None and (
            self.executor_model_calls < self.call_limit("executor")
        ):
            self.executor_model_calls += 1
            try:
                advisory = await asyncio.to_thread(model.assess, feedback)
                feedback["executor_feedback"] = advisory
                self.executor_replies += 1
            except PlannerError as exc:
                feedback["feedback_model_error"] = str(exc)
        after = feedback.get("after") or (feedback["before"] if status == "no_change" else {})
        advisory = feedback.get("executor_feedback", "")
        if after.get("open_edges") == 0 and re.search(
            r"\b(?:boundary (?:is|remains) (?:still )?open|(?:has|with|still) open boundar(?:y|ies))\b",
            advisory, re.IGNORECASE,
        ):
            feedback["executor_feedback_conflict"] = "Reported an open boundary despite zero open edges"
            self.feedback.append({key: value for key, value in feedback.items() if key != "executor_feedback"})
        else:
            self.feedback.append(feedback)
        self.journal.agent_event(self.id, parent.id, "executor_feedback", feedback)
        if result is not None and self.acceptable(result) and await self.visual_gate(result):
            return {"winner": result}

        frontier, best = state["frontier"].copy(), state["best"]
        if result is not None:
            rank = self.priority(result)
            staged = self.extensions.get((parent.artifact, action)) if action is not None else None
            if staged is not None and staged.intermediate:
                # The planner deliberately accepted an intermediate snapshot.
                # Continue from it rather than re-planning the better-looking parent.
                self.intermediate_progress += 1
                heapq.heappush(frontier, ((-4,), result.id, result))
            else:
                heapq.heappush(frontier, (self.frontier_priority(result), result.id, result))
            if rank < self.priority(best):
                best = result
        if self.remaining_actions(parent, state["analysis"]) or self.extension_proposals < self.extension_budget:
            heapq.heappush(frontier, (self.frontier_priority(parent), parent.id, parent))
        return {"frontier": frontier, "best": best}

    async def execute_action(self, state: SearchState) -> SearchState:
        parent = state["parent"]
        action, *remaining = state["pending_actions"]
        node = await self.step(parent, action, state["plan_source"])
        if node is not None and self.acceptable(node) and await self.visual_gate(node):
            return {"winner": node}

        frontier = state["frontier"].copy()
        best, preferred = state["best"], state["preferred_child"]
        if node is not None:
            rank = self.priority(node)
            heapq.heappush(frontier, (self.frontier_priority(node), node.id, node))
            if rank < self.priority(best):
                best = node
            if rank < self.priority(parent) and (
                preferred is None or rank < self.priority(preferred)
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
        if self.economy:
            graph.add_node('try_economy', self.try_economy)
            graph.add_node('enter_react', self.enter_react)
            graph.add_edge(START, 'try_economy')
            graph.add_conditional_edges('try_economy', lambda state: END if 'winner' in state else 'enter_react',
                                        [END, 'enter_react'])
            if not self.dual_agents:
                graph.add_edge('enter_react', END)
                return graph.compile()
            graph.add_conditional_edges('enter_react',
                                        lambda state: 'replay_cases' if state['economy_route'] == 'react' else END,
                                        ['replay_cases', END])
        else:
            graph.add_edge(START, "replay_cases")
        graph.add_node("replay_cases", self.replay_cases)
        graph.add_node("select_snapshot", self.select_snapshot)
        graph.add_node("locate_defects", self.locate_defects)
        graph.add_node("analyze_defects", self.analyze_defects)
        graph.add_node("plan_snapshot", self.plan_with_feedback if self.dual_agents else self.plan_snapshot)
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
            graph.add_node('observe_plan', self.observe_plan)
            graph.add_edge('observe_plan', 'plan_snapshot')
            graph.add_node('restore_source', self.restore_source)
            graph.add_conditional_edges(
                'restore_source', lambda state: END if "winner" in state else 'select_snapshot',
                [END, 'select_snapshot'])
            graph.add_node("dispatch_plan", self.dispatch_plan)
            graph.add_node("execute_dispatch", self.execute_dispatch)
            graph.add_node("return_feedback", self.return_feedback)
            graph.add_conditional_edges(
                "plan_snapshot", lambda state: (END if state.get("halt") else
                                                'observe_plan' if state.get('inspection_request') else
                                                'restore_source' if state.get('restore_request') else
                                                'dispatch_plan' if state['pending_actions'] else 'select_snapshot'),
                [END, 'observe_plan', 'restore_source', 'dispatch_plan', 'select_snapshot'],
            )
            graph.add_conditional_edges(
                "dispatch_plan",
                lambda state: END if state.get("halt") else "execute_dispatch",
                [END, "execute_dispatch"],
            )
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

    async def search(self, artifact: str, source: str, origin=None, *,
                     tool_trial: dict | None = None, restore_branches: bool = False) -> tuple[Node | None, Node]:
        self.tool_trial = tool_trial
        self.resume_origin = origin
        self.seed_attempts(origin, artifact)
        self.root_artifact = self.journal.original_artifact(origin[0]) if origin is not None else artifact
        if not (self.snapshots.root / f"{self.root_artifact}.npz").is_file():
            raise ValueError("Original input snapshot is missing; cannot verify cumulative fidelity")
        with self.journal.db:
            self.journal.db.execute(
                "INSERT INTO runs (id, source, target, status, winner, source_run, source_node, started_at, "
                "original_artifact) VALUES (?,?,?,?,?,?,?,?,?)",
                (self.id, source, self.target, "running", None, *(origin or (None, None)),
                 datetime.now(UTC).isoformat(timespec="seconds"), self.root_artifact))
        binding = ACTIVE_USAGE.set(self.usage)
        try:
            # A continued run keeps the action trace of the node it starts from,
            # so fidelity relaxation and the planner's current_trace stay truthful.
            trace = self.journal.trace_for(origin[0], origin[1]) if origin is not None else []
            root = self.record(None, artifact, None, "input", trace)
            self.budget_markers = {"planner": self.priority(root),
                                   "executor": self.priority(root)}
            if self.acceptable(root) and await self.visual_gate(root):
                return root, root
            branches = [root]
            if origin is not None and restore_branches:
                restored = {artifact}
                lineage = self.journal.lineage(origin[0])
                tradeoff = None
                if root.diagnostics.self_intersections:
                    for row in self.journal.ranked_nodes(lineage, crossings_first=True):
                        _, alternate, _ = row
                        if alternate in restored or not (self.snapshots.root / f"{alternate}.npz").is_file():
                            continue
                        if self.validate(alternate)[0].self_intersections < root.diagnostics.self_intersections:
                            tradeoff = row
                        break
                ranked = self.journal.ranked_nodes(lineage)
                if tradeoff is not None:
                    ranked.insert(0, tradeoff)
                for node_id, alternate, run in ranked:
                    if alternate in restored or not (self.snapshots.root / f"{alternate}.npz").is_file():
                        continue
                    trace = self.journal.trace_for(run, node_id)
                    branch = self.record(None, alternate, None, "resumed_branch", trace, restored_from=(run, node_id),
                                         **({"branch_role": "lower_crossings"} if (node_id, alternate, run) == tradeoff
                                            else {}))
                    if self.acceptable(branch) and await self.visual_gate(branch):
                        return branch, root
                    branches.append(branch)
                    restored.add(alternate)
                    if len(branches) >= 1 + RESUME_BRANCHES:
                        break
            frontier = [(self.frontier_priority(node), node.id, node) for node in branches]
            heapq.heapify(frontier)
            best = min(branches, key=self.planner.priority)
            self.start_priority = self.priority(best)
            state = await self.build_graph().ainvoke(
                {"root": root, "best": best, "explored": {},
                 "frontier": frontier, "resume_branches": branches[1:]},
                config={"recursion_limit": (len(self.versions) + 5) * (self.budget + 1) * self.max_depth + 8},
            )
            winner = state.get("winner")
            return winner, root if winner else state["best"]
        finally:
            ACTIVE_USAGE.reset(binding)
            try:
                self.journal.save_model_usage(self.id, self.usage.report())
            finally:
                await self.executor.aclose()

    def finish(self, status: str, winner: Node | None = None, root: Node | None = None):
        candidate = None
        if status == 'accepted' and winner is not None and winner.trace:
            original = root
            if root.artifact != self.root_artifact:
                diagnostics, tier, _ = self.validate(self.root_artifact)
                original = Node(root.id, self.root_artifact, diagnostics, [], tier)
            localized = self.localize_node(original)
            analysis = self.analyze_node(root, localized) if original is root else analyze_causes(localized)
            candidate = CaseCandidate(original.diagnostics, winner.tier, winner.trace, analysis)
        self.case_admission = self.journal.finish_run(self.id, status, winner.id if winner else None, candidate)
        if self.semantic and self.case_admission and self.case_admission['status'] == 'new_case_saved':
            text = diagnosis_text(candidate.root.report(), candidate.analysis)
            vector = self.semantic.encode([text])
            if vector is not None:
                self.journal.save_embedding(self.id, self.semantic, text, vector[0])
