"""Serve one validated recipe and its bound immutable input over MCP stdio."""

import argparse
import json
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from storage.snapshots import Snapshots

from .extensions import Recipe, native_registry
from .native_backend import DEFAULT_NATIVE_DIR
from .surface_program import SurfaceProgramRejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("input_artifact")
    parser.add_argument("recipe")
    # A recipe may compose native workers, so it needs the same discovery settings
    # the parent run used.
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
    parser.add_argument("--native-wsl")
    parser.add_argument("--native-timeout", type=float, default=40)
    args = parser.parse_args()
    native = native_registry(args.native_dir, args.native_wsl, args.native_timeout)
    recipe = Recipe.parse(json.loads(args.recipe), native)
    snapshots = Snapshots(args.snapshots)
    server = FastMCP("surface-repair-extension")

    @server.tool(name=recipe.name)
    def run(artifact: str) -> dict[str, str]:
        if artifact != args.input_artifact:
            raise ValueError("Extension is scoped to the approved input snapshot")
        mesh = snapshots.load(artifact)
        try:
            # Only a step recipe can hold native workers; a surface program is a
            # different dataflow and takes just the mesh.
            output = recipe.apply(mesh, native) if isinstance(recipe, Recipe) else recipe.apply(mesh)
        except SurfaceProgramRejected as exc:
            return {'artifact': artifact, 'version': recipe.version, 'failure': exc.code}
        return {"artifact": snapshots.save(output), "version": recipe.version}

    server.run()


if __name__ == "__main__":
    main()
