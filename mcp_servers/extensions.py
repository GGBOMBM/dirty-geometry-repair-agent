"""Validated recipes composed from a fixed set of surface repair operators."""

import json
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial import cKDTree

from geometry.mesh import Mesh, edges, inspect
from geometry.neighborhood import MAX_PATCH_FACES, repair_isolated_patch
from geometry.planar_caps import retriangulate_horizontal_patch, retriangulate_planar_base
from geometry.topology import face_components

from .native_backend import (
    DEFAULT_NATIVE_DIR,
    NATIVE_ACTIONS,
    NATIVE_DESCRIPTIONS,
    PATCH_ISOLATED,
    PATCH_REBUILD,
    PATCH_SEED_FACE,
    PatchOptions,
    discover_native,
)
from .source_tools import SourceRecipe, SourceSandbox
from .surface_program import SurfaceProgram
from .tools import TOOLS, tool_versions

MIN_TOLERANCE = 1e-9
MAX_TOLERANCE = 2e-5
MAX_STEPS = 5

NATIVE_OPERATORS = frozenset(NATIVE_ACTIONS)


def native_registry(directory=None, wsl_distribution=None, timeout=40.0):
    """Callable native workers keyed by tool name, with their version strings.

    Discovery hashes the binaries, so this is called once per process rather than
    per step. A missing worker simply does not appear here, which makes a recipe
    that needs it fail at parse time instead of half way through.
    """
    found = discover_native(directory or DEFAULT_NATIVE_DIR, wsl_distribution, timeout)
    return {name: (tool, tool.version) for name, tool in found.items()}


OPERATORS = {
    "weld_boundary_vertices": (
        "Join unambiguous, opposing open edges via nearby vertex pairs. Requires tolerance "
        f"between {MIN_TOLERANCE} and {MAX_TOLERANCE} times the longest bounding-box side."
    ),
    "align_t_junction_seams": "Split boundary edges at existing vertices to match opposing edges.",
    "cleanup": "Merge exactly coincident vertices and remove duplicate and degenerate triangles.",
    "orient": "Correct winding across edges shared by two triangles. Rejects contradictory orientation constraints.",
    "orient_min_conflict": "Flip faces to minimize conflicting shared-edge winding constraints. Never rejects contradictory constraints.",
    "orient_components": "Correct winding per edge-connected component, preserving contradictory components and vertex coordinates.",
    "fill_small_holes": "Fill isolated, consistently directed triangular or quadrilateral boundary loops.",
    "close_boundary_loops": "Cap every simple, consistently wound boundary loop of any length; branched, coincident, winding-inconsistent loops and caps facing strongly against the surrounding faces are left untouched.",
    "cap_openings": "Cap simple boundary loops with a planar or trend-following curved patch fitted to the surrounding normals; skips designed planar openings and folded caps.",
    "remove_flaps": "Remove a face with two open edges attached to an edge shared by more than two faces.",
    "remove_flat_shells": (
        "Drop planar sliver shells (each at most 1% of the surface area) that overlap the object "
        "while non-flat shells own the surface; flat sheet models are left untouched."
    ),
    "voxel_rebuild": "Resample the surface from a per-shell winding field into a closed manifold; reshapes geometry.",
    "manifold_merge": "Convert a candidate to a Manifold solid after resolving blockers with other steps. "
    "The step input must be a manifold the Manifold library accepts; nonmanifold junctions are rejected.",
    "manifold_union_components": (
        "Union the closed shells of a multi-component mesh into one solid. Inward-wound shells are "
        "flipped and flat shells skipped; open or inconsistently wound shells are rejected. Requires "
        "observed intersections between distinct shells and evidence that they represent one solid."
    ),
    "retriangulate_planar_base": (
        "Replace overlapping triangles of a horizontal lowest-plane cap with a simple, verified rim. "
        "Requires consistent winding at the cap and preserves rim edges, vertex coordinates and triangle count."
    ),
    "retriangulate_horizontal_patch": (
        "Replace overlapping triangles of a verified horizontal patch above the base. "
        "Preserves the consistently oriented rim, coordinates and face count. Use when the current snapshot "
        "reports horizontal_overlap_patches; it can also eliminate wall crossings caused by the overlap."
    ),
    **NATIVE_DESCRIPTIONS,
}
MESH_OPERATORS = tuple(name for name in OPERATORS if name not in {"weld_boundary_vertices", PATCH_REBUILD})


def boundary_matches(mesh: Mesh, tolerance: float) -> tuple[dict[int, int], int, float]:
    incidence = edges(mesh.faces)
    boundary = {(a, b) if items[0][1] else (b, a)
                for (a, b), items in incidence.items() if len(items) == 1}
    vertices = sorted({vertex for edge in boundary for vertex in edge})
    if len(vertices) < 2:
        return {}, 0, 0.0
    points = mesh.normalized()[vertices]
    distances, neighbors = cKDTree(points).query(points, k=3, distance_upper_bound=tolerance)
    unique = {}
    for index, (row, gaps) in enumerate(zip(neighbors, distances, strict=False)):
        others = [(int(other), float(gap)) for other, gap in zip(row, gaps, strict=False)
                  if other != index and other < len(vertices)]
        if len(others) == 1:
            unique[index] = others[0]
    partners = {}
    gaps = {}
    for index, (other, gap) in unique.items():
        if other in unique and unique[other][0] == index:
            vertex, partner = vertices[index], vertices[other]
            if tuple(sorted((vertex, partner))) not in incidence:
                partners[vertex] = partner
                gaps[vertex] = gap

    matched = set()
    matched_edges = 0
    for a, b in boundary:
        aa, bb = partners.get(a, a), partners.get(b, b)
        if (aa, bb) != (a, b) and (bb, aa) in boundary:
            matched_edges += 1
            matched.update(vertex for vertex in (a, b) if vertex in partners)
    return ({vertex: min(vertex, partners[vertex]) for vertex in matched},
            matched_edges, max((gaps[vertex] for vertex in matched), default=0.0))


def weld_boundary_vertices(mesh: Mesh, tolerance: float) -> Mesh:
    matches, _, _ = boundary_matches(mesh, tolerance)
    remap = np.arange(len(mesh.points))
    for vertex, destination in matches.items():
        remap[vertex] = destination
    return Mesh(mesh.points, remap[mesh.faces])


def _check_union_evidence(mesh: Mesh) -> None:
    pairs = []
    inspect(mesh, intersection_pairs=pairs)
    if not pairs:
        raise ValueError("Component union needs evidence of a crossing between closed shells")
    owner = np.empty(len(mesh.faces), dtype=np.intp)
    for label, component in enumerate(face_components(edges(mesh.faces), range(len(mesh.faces)))):
        owner[component] = label
    if not any(owner[a] != owner[b] for a, b in pairs):
        raise ValueError("Component union needs cross-shell intersections, not only same-shell ones")


class WeldStep(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    op: Literal['weld_boundary_vertices']
    tolerance: Annotated[float, Field(ge=MIN_TOLERANCE, le=MAX_TOLERANCE, allow_inf_nan=False)]


class MeshStep(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    op: Literal[*MESH_OPERATORS]


class LocalPatchStep(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    op: Literal['cgal_rebuild_intersection_patch']
    rings: Annotated[int, Field(ge=0, le=3)] = 2
    sharp_angle: Annotated[int, Field(ge=20, le=80)] = 60
    seed_face: Annotated[int, Field(ge=0, lt=100_000)] | None = None


class RecipeInput(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    steps: Annotated[list[Annotated[WeldStep | LocalPatchStep | MeshStep, Field(discriminator='op')]],
                     Field(min_length=1, max_length=MAX_STEPS)]


class IsolatedScope(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    face_ids: Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1, max_length=MAX_PATCH_FACES)]


@dataclass(frozen=True)
class Recipe:
    steps: tuple[tuple[str, float | PatchOptions | None], ...]
    name: str
    version: str

    @classmethod
    def parse(cls, proposal: object, native: dict | None = None, *,
              source_image: str | None = None) -> "Recipe | SurfaceProgram | SourceRecipe | IsolatedRecipe":
        if isinstance(proposal, dict) and "isolated_scope" in proposal:
            scope = IsolatedScope.model_validate(proposal["isolated_scope"])
            payload = {key: value for key, value in proposal.items() if key != "isolated_scope"}
            inner = cls.parse(payload, native, source_image=source_image)
            return IsolatedRecipe.bind(scope, inner, native)
        if isinstance(proposal, dict) and 'source_tool' in proposal:
            return SourceRecipe.parse(proposal, source_image)
        if isinstance(proposal, dict) and 'program' in proposal:
            return SurfaceProgram.parse(proposal)
        try:
            steps = RecipeInput.model_validate(proposal).steps
        except ValueError as exc:
            # Validation errors may contain the raw, untrusted proposal.
            raise ValueError(f'Extension requires 1–{MAX_STEPS} supported operators with valid parameters') from exc
        parsed = []
        for index, step in enumerate(steps):
            value = None
            if isinstance(step, WeldStep):
                value = step.tolerance
            elif isinstance(step, LocalPatchStep):
                value = (step.rings, step.sharp_angle)
                if step.seed_face is not None:
                    if index:
                        raise ValueError("A seed face is scoped to the input snapshot and requires the first recipe step")
                    value = (step.rings, step.sharp_angle, step.seed_face)
            parsed.append((step.op, value))
        counts = Counter(op for op, _ in parsed)
        if any(count > 2 for count in counts.values()):
            raise ValueError('Each operator may appear at most twice in a recipe')
        needs_native = any(op in NATIVE_OPERATORS for op, _ in parsed)
        registry = (native_registry() if needs_native else {}) if native is None else native
        if len(parsed) == 1 and parsed[0][1] is None and (parsed[0][0] in TOOLS or parsed[0][0] in registry):
            raise ValueError("A single built-in operator must be selected by its existing tool name")
        versions = tool_versions()
        versions.update({name: tool_version for name, (_, tool_version) in registry.items()})
        versions["weld_boundary_vertices"] = f"weld-v1:numpy:{version('numpy')}:scipy:{version('scipy')}"
        versions["retriangulate_planar_base"] = (
            f"base-v1:numpy:{version('numpy')}:earcut:{version('mapbox-earcut')}:shapely:{version('shapely')}"
        )
        versions['retriangulate_horizontal_patch'] = 'horizontal-v1:' + versions['retriangulate_planar_base']
        missing = [op for op, _ in parsed if op not in versions]
        if missing:
            raise ValueError(f'Operator is not available in this installation: {missing[0]}')
        for op, value in parsed:
            if (op == PATCH_REBUILD and len(value) == 3
                    and PATCH_SEED_FACE not in getattr(registry[op][0], "capabilities", ())):
                raise ValueError("The installed CGAL patch worker does not support seeded local reconstruction")
        dependencies = [versions[op] for op, _ in parsed]
        digest = sha256(json.dumps(["recipe-v1", parsed, dependencies]).encode()).hexdigest()
        return cls(tuple(parsed), f"ext_{digest[:20]}", f"recipe-v1:{digest}")

    def payload(self) -> dict:
        steps = []
        for op, value in self.steps:
            step = {"op": op}
            if op == PATCH_REBUILD:
                step.update(rings=value[0], sharp_angle=value[1])
                if len(value) == 3:
                    step["seed_face"] = value[2]
            elif value is not None:
                step["tolerance"] = value
            steps.append(step)
        return {"steps": steps}

    def apply(self, mesh: Mesh, native: dict | None = None, *, face_losses: dict[str, int] | None = None) -> Mesh:
        needs_native = any(op in NATIVE_OPERATORS for op, _ in self.steps)
        registry = (native_registry() if needs_native else {}) if native is None else native
        for index, (op, value) in enumerate(self.steps, start=1):
            before_faces = len(mesh.faces)
            try:
                if op == "weld_boundary_vertices":
                    mesh = weld_boundary_vertices(mesh, value)
                elif op == "retriangulate_planar_base":
                    mesh = retriangulate_planar_base(mesh)
                elif op == 'retriangulate_horizontal_patch':
                    mesh = retriangulate_horizontal_patch(mesh)
                elif op in NATIVE_OPERATORS:
                    if op not in registry:
                        raise ValueError("Native operator is unavailable")
                    tool, _ = registry[op]
                    mesh = tool(mesh, patch_options=value) if op == PATCH_REBUILD else tool(mesh)
                else:
                    if op == "manifold_union_components":
                        _check_union_evidence(mesh)
                    operation, _ = TOOLS[op]
                    mesh = operation(mesh)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"Recipe step {index} ({op}) failed: {exc}") from exc
            if face_losses is not None and len(mesh.faces) < before_faces:
                face_losses[op] = before_faces - len(mesh.faces)
        return mesh


@dataclass(frozen=True)
class IsolatedRecipe:
    inner: Recipe | SourceRecipe
    face_ids: tuple[int, ...]
    name: str
    version: str

    @classmethod
    def bind(cls, scope: IsolatedScope, inner, native: dict | None):
        face_ids = tuple(sorted(set(scope.face_ids)))
        if len(face_ids) != len(scope.face_ids):
            raise ValueError("Isolated repair requires distinct editable faces")
        if not isinstance(inner, SourceRecipe):
            if (not isinstance(inner, Recipe) or len(inner.steps) != 1
                    or inner.steps[0][0] != PATCH_REBUILD or len(inner.steps[0][1]) != 2):
                raise ValueError("Isolated repair accepts source code or one unseeded CGAL local reconstruction step")
            worker, _ = (native if native is not None else native_registry())[PATCH_REBUILD]
            if PATCH_ISOLATED not in getattr(worker, "capabilities", ()):
                raise ValueError("The installed CGAL patch worker does not support isolated reconstruction")
        digest = sha256(json.dumps(["isolated-v1", inner.version, face_ids]).encode()).hexdigest()
        return cls(inner, face_ids, f"ext_{digest[:20]}", f"isolated-v1:{digest}")

    @property
    def uses_source(self) -> bool:
        return isinstance(self.inner, SourceRecipe)

    def payload(self) -> dict:
        return {**self.inner.payload(), "isolated_scope": {"face_ids": list(self.face_ids)}}

    def apply(self, mesh: Mesh, native: dict, sandbox: SourceSandbox | None, timeout: float) -> Mesh:
        if isinstance(self.inner, SourceRecipe):
            if sandbox is None:
                raise ValueError("Isolated source repair requires a configured source sandbox")
            return repair_isolated_patch(mesh, self.face_ids, lambda local: sandbox.run(self.inner, local, timeout),
                                         allow_indexed_interface=True)
        worker, _ = native[PATCH_REBUILD]
        isolated = replace(worker, action=PATCH_ISOLATED)
        options = self.inner.steps[0][1]
        return repair_isolated_patch(mesh, self.face_ids, lambda local: isolated(local, patch_options=options))
