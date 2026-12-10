import argparse
import asyncio
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

import meshio

from .engine import Journal, RepairRun
from .geometry import Snapshots, read_mesh


def publish(mesh, output, engine):
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the staging directory on the target volume. Restrict outputs to single-file
    # formats so the validated file is also the file we publish.
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory) / output.name
        file_format = "gmsh" if output.suffix.lower() == ".msh" else None
        meshio.write(temporary, meshio.Mesh(mesh.points, [("triangle", mesh.faces)]),
                     file_format=file_format)
        emitted, _ = read_mesh(temporary)
        artifact = engine.snapshots.save(emitted)
        diagnostics, tier, tetgen = engine.validate(artifact)
        if tier < engine.target:
            raise ValueError(f"Exported mesh failed acceptance: {diagnostics.report()}, TetGen={tetgen}")
        # Publish the complete file atomically and fail if the destination already exists.
        os.link(temporary, output)
        return artifact, {**diagnostics.report(), "tier": tier, "tetgen": tetgen}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Repair a surface mesh with tier 2 or tier 3 acceptance.")
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=int, choices=(2, 3), default=2)
    parser.add_argument("--store", type=Path, default=Path(".mesh-repair"))
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--tetgen", default="tetgen")
    parser.add_argument("--from-node", type=int, help="Start a linked run from a saved snapshot node.")
    args = parser.parse_args(argv)
    if (args.input is None) == (args.from_node is None):
        parser.error("Supply either an input mesh or --from-node.")
    if args.budget < 1 or not 0 < args.timeout < float("inf"):
        parser.error("--budget and --timeout must be positive and finite.")
    if args.out.suffix.lower() not in {".obj", ".stl", ".ply", ".off", ".vtk", ".vtu", ".msh"}:
        parser.error("--out must use OBJ, STL, PLY, OFF, VTK, VTU, or MSH.")
    if args.out.exists():
        parser.error("Output already exists. Choose a new path.")
    store = args.store.resolve()
    snapshots = Snapshots(store / "objects")
    with closing(sqlite3.connect(store / "repair.sqlite3")) as db:
        journal = Journal(db)
        engine = RepairRun(journal, snapshots, args.target, args.budget, args.timeout, args.tetgen)
        try:
            origin, warnings = None, []
            if args.from_node is not None:
                row = db.execute("SELECT run_id,artifact FROM nodes WHERE id=?",
                                 (args.from_node,)).fetchone()
                if row is None or row[1] is None:
                    raise ValueError("Node has no recoverable snapshot")
                origin = (row[0], args.from_node)
                source, artifact = f"node:{args.from_node}", row[1]
            else:
                source = str(args.input.resolve())
                mesh, warnings = read_mesh(args.input)
                artifact = snapshots.save(mesh)
            winner, root_or_best = asyncio.run(engine.search(artifact, source, origin))
            report = {"run_id": engine.id, "target": args.target, "warnings": warnings,
                      "journal": str(store / "repair.sqlite3"), "tool_calls": len(engine.attempts)}
            if winner is None:
                _, tier, tetgen = engine.validate(root_or_best.artifact)
                engine.finish("needs_review")
                report.update(status="needs_review", best_node=root_or_best.id, achieved_tier=tier,
                              diagnostics=root_or_best.diagnostics.report(), tetgen=tetgen)
            else:
                exported, validation = publish(snapshots.load(winner.artifact), args.out, engine)
                export_node = journal.node(engine.id, winner.id, exported, "export", "accepted",
                                           validation)
                engine.finish("accepted", winner, root_or_best)
                report.update(status="accepted", output=str(args.out.resolve()), winner_node=winner.id,
                              export_node=export_node, achieved_tier=validation["tier"],
                              replayed_case=engine.replayed_case, validation=validation)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if winner else 2
        except (ValueError, OSError, meshio.ReadError, meshio.WriteError) as exc:
            engine.finish("failed")
            print(json.dumps({"run_id": engine.id, "status": "failed", "error": str(exc)},
                             ensure_ascii=False), file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
