"""Use 'python main.py repair --help' for surface repair commands."""

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "repair":
        from mesh_repair import main as repair_main

        raise SystemExit(repair_main(sys.argv[2:]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Run with simulated geometry tools")
    parser.add_argument("--build-city", action="store_true", help="Build an audited building mesh from OSM")
    parser.add_argument("--build-terrain", action="store_true", help="Build terrain from Copernicus DEM")
    parser.add_argument("--out", type=Path, help="Output directory for building and terrain exports")
    parser.add_argument("osm", nargs="?")
    args = parser.parse_args()
    if args.build_city or args.build_terrain:
        if args.demo or not args.osm or args.out is None:
            parser.error("Building and terrain modes require OSM and --out, and run separately from --demo.")
        if args.build_city:
            from city.buildings import build_city_buildings

            print(build_city_buildings(Path(args.osm), args.out))
        if args.build_terrain:
            from city.terrain_build import build_city_terrain

            print(build_city_terrain(Path(args.osm), args.out))
        return
    if not args.demo:
        parser.error("Choose --build-city, --build-terrain, or --demo.")
    from demo import build_demo

    result = build_demo().invoke({"osm": args.osm or "demo.osm"})
    print(json.dumps({"mode": "demo", **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
