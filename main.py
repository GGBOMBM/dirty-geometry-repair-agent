"""Use 'python main.py repair --help' for surface repair commands."""

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] != "repair":
        raise SystemExit(__doc__)
    from mesh_repair import main as repair_main

    raise SystemExit(repair_main(sys.argv[2:]))


if __name__ == "__main__":
    main()
