import argparse
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from storage.snapshots import Snapshots

from .native_backend import DEFAULT_NATIVE_DIR, NATIVE_DESCRIPTIONS, discover_native
from .tools import TOOLS, tool_versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
    parser.add_argument("--native-wsl")
    parser.add_argument("--native-timeout", type=float, default=40)
    args = parser.parse_args()
    snapshots = Snapshots(args.snapshots)
    server = FastMCP("surface-repair")
    versions = tool_versions()

    def register(name, operation, version, description):
        def run(artifact: str) -> dict[str, str]:
            mesh = snapshots.load(artifact)
            return {"artifact": snapshots.save(operation(mesh)), "version": version}

        server.tool(name=name, description=description)(run)

    for name, (operation, _) in TOOLS.items():
        register(name, operation, versions[name], name.replace("_", " "))
    for name, tool in discover_native(args.native_dir, args.native_wsl, args.native_timeout).items():
        register(name, tool, tool.version, NATIVE_DESCRIPTIONS[name])
    server.run()


if __name__ == "__main__":
    main()
