"""Validated recipes composed from a fixed set of surface repair operators."""

import json
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial import cKDTree

from geometry.mesh import Mesh, edges
from geometry.planar_caps import retriangulate_horizontal_patch, retriangulate_planar_base

from .native_backend import DEFAULT_NATIVE_DIR, NATIVE_ACTIONS, discover_native
from .surface_program import SurfaceProgram
from .tools import TOOLS, tool_versions

MIN_TOLERANCE = 1e-9
MAX_TOLERANCE = 2e-5
MAX_STEPS = 3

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
    "orient": "Correct winding across edges shared by two triangles.",
    "retriangulate_planar_base": (
        "Replace overlapping triangles of a horizontal lowest-plane cap with a simple, verified rim. "
        "Requires consistent winding at the cap and preserves rim edges, vertex coordinates and triangle count."
    ),
    "retriangulate_horizontal_patch": (
        "Replace overlapping triangles of a verified horizontal patch above the base. "
        "Preserves the consistently oriented rim, coordinates and face count. Use when the current snapshot "
        "reports horizontal_overlap_patches; it can also eliminate wall crossings caused by the overlap."
    ),
    "cgal_duplicate_nonmanifold": (
        "Split the edges and vertices shared by more than two faces so each sheet owns them. "
        "Removes non-manifold edges at the cost of new boundary edges."
    ),
    "cgal_remove_self_intersections": (
        "Cut the surface along its self-intersection curves and rebuild the patches. Needs a closed, "
        "edge-manifold, consistently oriented surface and may move the surface where it overlapped."
    ),
    "cgal_fill_holes": "Triangulate separate, consistently wound boundary loops without coincident seams.",
    "cgal_repair_soup": "Polygon-soup cleanup, orientation and exact border stitching.",
    "geogram_repair": "Close-vertex welding, duplicate facet removal and local topology repair.",
    "occ_sew_faces": "Sew the triangle soup as planar BRep faces and stitch close coincident seams.",
    "occ_shape_fix": (
        "Heal sewn planar BRep wires, unify coplanar faces and tessellate the result. "
        "Can preserve seams when simple sewing changes triangle topology. Requires nondegenerate input "
        "and a mesh within the two-way fidelity limit. It does not fill missing faces."
    ),
}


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


class WeldStep(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    op: Literal['weld_boundary_vertices']
    tolerance: Annotated[float, Field(ge=MIN_TOLERANCE, le=MAX_TOLERANCE, allow_inf_nan=False)]


class MeshStep(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    op: Literal['align_t_junction_seams', 'cleanup', 'orient', 'retriangulate_planar_base',
                'retriangulate_horizontal_patch', 'cgal_repair_soup', 'cgal_fill_holes',
                'cgal_duplicate_nonmanifold', 'cgal_remove_self_intersections',
                'geogram_repair', 'occ_sew_faces', 'occ_shape_fix']


class RecipeInput(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    steps: Annotated[list[Annotated[WeldStep | MeshStep, Field(discriminator='op')]],
                     Field(min_length=1, max_length=MAX_STEPS)]


@dataclass(frozen=True)
class Recipe:
    steps: tuple[tuple[str, float | None], ...]
    name: str
    version: str

    @classmethod
    def parse(cls, proposal: object, native: dict | None = None) -> "Recipe | SurfaceProgram":
        if isinstance(proposal, dict) and 'program' in proposal:
            return SurfaceProgram.parse(proposal)
        try:
            steps = RecipeInput.model_validate(proposal).steps
        except ValueError as exc:
            # Validation errors may contain the raw, untrusted proposal.
            raise ValueError(f'Extension requires 1–{MAX_STEPS} supported operators with valid parameters') from exc
        parsed = [(step.op, step.tolerance if isinstance(step, WeldStep) else None) for step in steps]
        if len({op for op, _ in parsed}) != len(parsed):
            raise ValueError('Each step must use a distinct supported operator')
        needs_native = any(op in NATIVE_OPERATORS for op, _ in parsed)
        registry = (native_registry() if needs_native else {}) if native is None else native
        if len(parsed) == 1 and (parsed[0][0] in TOOLS or parsed[0][0] in registry):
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
        dependencies = [versions[op] for op, _ in parsed]
        digest = sha256(json.dumps(["recipe-v1", parsed, dependencies]).encode()).hexdigest()
        return cls(tuple(parsed), f"ext_{digest[:20]}", f"recipe-v1:{digest}")

    def payload(self) -> dict:
        return {"steps": [{"op": op} if tolerance is None else {"op": op, "tolerance": tolerance}
                          for op, tolerance in self.steps]}

    def apply(self, mesh: Mesh, native: dict | None = None) -> Mesh:
        needs_native = any(op in NATIVE_OPERATORS for op, _ in self.steps)
        registry = (native_registry() if needs_native else {}) if native is None else native
        for index, (op, tolerance) in enumerate(self.steps, start=1):
            try:
                if op == "weld_boundary_vertices":
                    mesh = weld_boundary_vertices(mesh, tolerance)
                elif op == "retriangulate_planar_base":
                    mesh = retriangulate_planar_base(mesh)
                elif op == 'retriangulate_horizontal_patch':
                    mesh = retriangulate_horizontal_patch(mesh)
                elif op in NATIVE_OPERATORS:
                    if op not in registry:
                        raise ValueError("Native operator is unavailable")
                    tool, _ = registry[op]
                    mesh = tool(mesh)
                else:
                    operation, _ = TOOLS[op]
                    mesh = operation(mesh)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"Recipe step {index} ({op}) failed: {exc}") from exc
        return mesh
