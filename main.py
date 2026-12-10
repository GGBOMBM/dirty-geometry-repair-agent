"""Run a simulated workflow with python main.py --demo [OSM]."""

import argparse
import json

import sys


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "repair":
        from mesh_repair.__main__ import main as repair_main

        raise SystemExit(repair_main(sys.argv[2:]))
    from demo import build_demo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run with simulated geometry tools")
    parser.add_argument("osm", nargs="?", default="demo.osm")
    args = parser.parse_args()
    if not args.demo:
        parser.error("Use --demo until the real tool adapters are implemented.")
    result = build_demo().invoke({"osm": args.osm})
    print(json.dumps({"mode": "demo", **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
