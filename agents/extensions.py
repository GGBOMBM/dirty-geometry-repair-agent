"""Run-local staging and admission rules for Planner-generated MCP tools."""

from dataclasses import dataclass

from geometry.mesh import Diagnostics
from mcp_servers.extensions import Recipe
from mcp_servers.source_tools import SourceRecipe
from mcp_servers.surface_program import SurfaceProgram

MAX_PROPOSALS = 3
DEFECTS = ("open_edges", "reversed_edges", "nonmanifold_edges", "self_intersections",
           "degenerate_faces", "duplicate_faces")


@dataclass(frozen=True)
class StagedExtension:
    recipe: Recipe | SurfaceProgram | SourceRecipe
    output: str
    probe_ms: int
    after: Diagnostics

    def description(self) -> dict:
        recipe = self.recipe
        payload = recipe.description() if isinstance(recipe, SourceRecipe) else recipe.payload()
        return {**payload, "version": recipe.version, "verified_geometry": self.after.report()}


def compatible_extension(action: dict, native: dict | None = None, *, source_image: str | None = None) -> bool:
    if not action["name"].startswith("ext_"):
        return False
    try:
        recipe = Recipe.parse(action.get("extension"), native, source_image=source_image)
    except ValueError:
        return False
    return (recipe.name, recipe.version) == (action["name"], action["version"])


def check_improvement(before: Diagnostics, after: Diagnostics, *, equivalent_surface: bool = False,
                      explained_face_loss: int = 0) -> None:
    minimum_faces = before.faces - before.duplicate_faces - before.degenerate_faces - explained_face_loss
    if not after.faces or (not equivalent_surface and after.faces < minimum_faces):
        raise ValueError("Extension removed surface triangles beyond the verified allowance")
    worsening = [field for field in DEFECTS if getattr(after, field) > getattr(before, field)]
    if worsening:
        raise ValueError(f"Extension increased defects: {', '.join(worsening)}")
    if all(getattr(after, field) == getattr(before, field) for field in DEFECTS):
        raise ValueError("Extension did not improve any checked defect count")
