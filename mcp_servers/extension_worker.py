"""Serve one validated recipe and its bound immutable input over MCP stdio."""

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from storage.snapshots import Snapshots

from .extensions import IsolatedRecipe, Recipe, native_registry
from .native_backend import DEFAULT_NATIVE_DIR
from .source_tools import SourceRecipe, SourceSandbox
from .surface_program import SurfaceProgramRejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("input_artifact")
    parser.add_argument("recipe", nargs="?")
    parser.add_argument("--recipe-file", type=Path)
    parser.add_argument("--source-image")
    # A recipe may compose native workers, so it needs the same discovery settings
    # the parent run used.
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
    parser.add_argument("--native-wsl")
    parser.add_argument("--native-timeout", type=float, default=40)
    args = parser.parse_args()
    native = native_registry(args.native_dir, args.native_wsl, args.native_timeout)
    if (args.recipe is None) == (args.recipe_file is None):
        parser.error("Supply one inline recipe or a recipe file")
    payload = args.recipe_file.read_text(encoding="utf-8") if args.recipe_file else args.recipe
    recipe = Recipe.parse(json.loads(payload), native, source_image=args.source_image)
    snapshots = Snapshots(args.snapshots)
    server = FastMCP("surface-repair-extension")

    @server.tool(name=recipe.name)
    def run(artifact: str) -> dict[str, str | dict[str, int]]:
        if artifact != args.input_artifact:
            raise ValueError("Extension is scoped to the approved input snapshot")
        mesh = snapshots.load(artifact)
        face_losses = {}
        try:
            # Only a step recipe can hold native workers; a surface program is a
            # different dataflow and takes just the mesh.
            if isinstance(recipe, IsolatedRecipe):
                sandbox = SourceSandbox(SourceSandbox.docker_command(), args.source_image) if recipe.uses_source else None
                output = recipe.apply(mesh, native, sandbox, args.native_timeout)
            elif isinstance(recipe, SourceRecipe):
                sandbox = SourceSandbox(SourceSandbox.docker_command(), args.source_image)
                output = sandbox.run(recipe, mesh, args.native_timeout)
            elif isinstance(recipe, Recipe):
                output = recipe.apply(mesh, native, face_losses=face_losses)
            else:
                output = recipe.apply(mesh)
        except SurfaceProgramRejected as exc:
            return {'artifact': artifact, 'version': recipe.version, 'failure': exc.code}
        return {"artifact": snapshots.save(output), "version": recipe.version, "face_losses": face_losses}

    server.run()


if __name__ == "__main__":
    main()
