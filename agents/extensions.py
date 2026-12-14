"""Run-local staging and admission rules for Planner-generated MCP tools."""

from dataclasses import dataclass

from geometry.mesh import Diagnostics
from mcp_servers.extensions import Recipe
from mcp_servers.surface_program import SurfaceProgram

MAX_PROPOSALS = 3
DEFECTS = ("open_edges", "reversed_edges", "nonmanifold_edges", "self_intersections",
           "degenerate_faces", "duplicate_faces")


@dataclass(frozen=True)
class StagedExtension:
    recipe: Recipe | SurfaceProgram
    output: str
    probe_ms: int
    after: Diagnostics

    def description(self) -> dict:
        return {**self.recipe.payload(), "version": self.recipe.version, "verified_geometry": self.after.report()}


def compatible_extension(action: dict, native: dict | None = None) -> bool:
    if not action["name"].startswith("ext_"):
        return False
    try:
        recipe = Recipe.parse(action.get("extension"), native)
    except ValueError:
        return False
    return (recipe.name, recipe.version) == (action["name"], action["version"])


def check_improvement(before: Diagnostics, after: Diagnostics, *, equivalent_surface: bool = False) -> None:
    if not after.faces or (not equivalent_surface
                           and after.faces < before.faces - before.duplicate_faces - before.degenerate_faces):
        raise ValueError("Extension removed surface triangles beyond the diagnosed duplicates and degenerates")
    worsening = [field for field in DEFECTS if getattr(after, field) > getattr(before, field)]
    if worsening:
        raise ValueError(f"Extension increased defects: {', '.join(worsening)}")
    if all(getattr(after, field) == getattr(before, field) for field in DEFECTS):
        raise ValueError("Extension did not improve any checked defect count")
