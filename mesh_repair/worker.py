import argparse
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .geometry import Snapshots
from .tools import TOOLS, tool_versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    snapshots = Snapshots(parser.parse_args().snapshots)
    server = FastMCP("surface-repair")
    versions = tool_versions()

    def register(name, operation):
        def run(artifact: str) -> dict[str, str]:
            mesh = snapshots.load(artifact)
            return {"artifact": snapshots.save(operation(mesh)), "version": versions[name]}

        server.tool(name=name, description=operation.__name__.replace("_", " "))(run)

    for name, (operation, _) in TOOLS.items():
        register(name, operation)
    server.run()


if __name__ == "__main__":
    main()
