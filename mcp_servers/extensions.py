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

from .surface_program import SurfaceProgram
from .tools import TOOLS, tool_versions

MIN_TOLERANCE = 1e-9
MAX_TOLERANCE = 2e-5
MAX_STEPS = 3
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
                'retriangulate_horizontal_patch']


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
    def parse(cls, proposal: object) -> "Recipe | SurfaceProgram":
        if isinstance(proposal, dict) and 'program' in proposal:
            return SurfaceProgram.parse(proposal)
        try:
            steps = RecipeInput.model_validate(proposal).steps
        except ValueError as exc:
            # Validation errors may contain the raw, untrusted proposal.
            raise ValueError('Extension requires 1–3 supported operators with valid parameters') from exc
        parsed = [(step.op, step.tolerance if isinstance(step, WeldStep) else None) for step in steps]
        if len({op for op, _ in parsed}) != len(parsed):
            raise ValueError('Each step must use a distinct supported operator')
        if len(parsed) == 1 and parsed[0][0] in TOOLS:
            raise ValueError("A single built-in operator must be selected by its existing tool name")
        versions = tool_versions()
        versions["weld_boundary_vertices"] = f"weld-v1:numpy:{version('numpy')}:scipy:{version('scipy')}"
        versions["retriangulate_planar_base"] = (
            f"base-v1:numpy:{version('numpy')}:earcut:{version('mapbox-earcut')}:shapely:{version('shapely')}"
        )
        versions['retriangulate_horizontal_patch'] = 'horizontal-v1:' + versions['retriangulate_planar_base']
        dependencies = [versions[op] for op, _ in parsed]
        digest = sha256(json.dumps(["recipe-v1", parsed, dependencies]).encode()).hexdigest()
        return cls(tuple(parsed), f"ext_{digest[:20]}", f"recipe-v1:{digest}")

    def payload(self) -> dict:
        return {"steps": [{"op": op} if tolerance is None else {"op": op, "tolerance": tolerance}
                          for op, tolerance in self.steps]}

    def apply(self, mesh: Mesh) -> Mesh:
        for op, tolerance in self.steps:
            if op == "weld_boundary_vertices":
                mesh = weld_boundary_vertices(mesh, tolerance)
            elif op == "retriangulate_planar_base":
                mesh = retriangulate_planar_base(mesh)
            elif op == 'retriangulate_horizontal_patch':
                mesh = retriangulate_horizontal_patch(mesh)
            else:
                operation, _ = TOOLS[op]
                mesh = operation(mesh)
        return mesh
