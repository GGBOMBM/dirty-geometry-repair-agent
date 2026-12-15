"""Evaluate generated repair tools through MCP before releasing them to Planners."""

import argparse
import asyncio
import json
import math
import sqlite3
import tempfile
import tomllib
from contextlib import closing
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from meshio import ReadError

from agents.diagnosis import analyze_causes, tool_profile
from agents.workflow import Node, RepairRun
from geometry.fidelity import DEFAULT_TOLERANCE
from geometry.localize import localize
from geometry.mesh import Mesh, inspect, read_mesh
from mcp_servers.native_backend import DEFAULT_NATIVE_DIR
from mcp_servers.source_tools import SourceSandbox
from mesh_repair import publish
from storage import DEFAULT_LOG_DIR
from storage.journal import VALIDATOR, Journal
from storage.snapshots import Snapshots
from storage.tool_catalog import MIN_HOLDOUTS, ToolCandidate, mesh_identity

POOL_SUFFIXES = {".obj", ".stl", ".ply", ".off", ".vtk", ".vtu", ".msh"}


def run_arm(mesh: Mesh, source: Path, candidate: ToolCandidate, action: dict | None, args, sandbox,
            max_deviation: float) -> dict:
    started = perf_counter()
    with tempfile.TemporaryDirectory(prefix="mesh-tool-trial-") as directory, closing(sqlite3.connect(":memory:")) as db:
        work = Path(directory)
        snapshots = Snapshots(work / "objects")
        engine = RepairRun(Journal(db), snapshots, 2, args.budget, args.timeout, None, native_dir=args.native_dir,
                           native_wsl=args.native_wsl, max_deviation=max_deviation, source_sandbox=sandbox)
        engine.executor.worker_log = work / "worker.log"
        if action is not None and not engine.is_compatible_extension(action):
            raise ValueError(f"Tool {action['name']} no longer matches the installed dependencies")
        artifact = snapshots.save(mesh)
        diagnostics, tier, _ = engine.validate(artifact)
        if tier >= 2 or engine.tool_scope(Node(0, artifact, diagnostics, [], tier),
                                         legacy=len(json.loads(candidate.scope)) == 2) != candidate.scope:
            raise ValueError(f"{source} must be dirty and match the candidate's defect scope")
        winner, root_or_best = asyncio.run(engine.search(artifact, str(source), tool_trial=action))
        failure = db.execute("SELECT report FROM nodes WHERE status='failed' LIMIT 1").fetchone()
        if failure:
            # A failed MCP call is inconclusive. Avoid changing the active version on that evidence.
            raise RuntimeError(json.loads(failure[0])["error"])
        result = winner or root_or_best
        validation = {"tier": result.tier, "geometry": result.diagnostics.report(),
                      "fidelity": engine.fidelity(result.artifact)}
        accepted = False
        if winner:
            try:
                _, validation = publish(snapshots.load(winner.artifact), work / "repaired.ply", engine,
                                        engine.fidelity_limit(winner))
                accepted = True
            except ValueError as exc:
                validation["export_rejection"] = str(exc)
        probe = db.execute("SELECT report FROM agent_events WHERE stage='extension_rejected' LIMIT 1").fetchone()
        return {
            "accepted": accepted, "validation": validation, "actions": [step["name"] for step in result.trace],
            "probe_rejection": json.loads(probe[0])["reason"] if probe else None,
            "tool_calls": len(engine.attempts), "model_usage": engine.usage.report(),
            "elapsed_ms": round((perf_counter() - started) * 1000),
            "native_versions": {name: tool.version for name, tool in engine.native_tools.items()},
        }


def evaluate(catalog, args) -> dict:
    candidate = catalog.get(args.candidate)
    if candidate.validator != VALIDATOR:
        raise ValueError("Candidate uses a different geometry validator")
    if len(args.inputs) < MIN_HOLDOUTS:
        raise ValueError(f"Pass at least {MIN_HOLDOUTS} held-out meshes")
    settings = {}
    if args.config or Path("config.local.toml").is_file():
        with (args.config or Path("config.local.toml")).open("rb") as file:
            settings = tomllib.load(file)
    max_deviation = settings.get("repair_policy", {}).get("max_deviation", DEFAULT_TOLERANCE)
    if type(max_deviation) not in (int, float) or not math.isfinite(max_deviation) or max_deviation < 0:
        raise ValueError("[repair_policy].max_deviation must be a nonnegative number")
    head = catalog.head(candidate.family)
    release, incumbent = head or (None, None)
    if incumbent and incumbent.id == candidate.id:
        incumbent = catalog.predecessor(release)
    recipe = candidate.action()
    baseline = incumbent.action() if incumbent else None
    sandbox = None
    if any(action and "source_tool" in action["extension"] for action in (recipe, baseline)):
        image = settings.get("source_tools", {}).get("image")
        if not isinstance(image, str) or not image.strip():
            raise ValueError("Source tools require [source_tools].image in the TOML configuration")
        sandbox = SourceSandbox.discover(image.strip())
    used = catalog.used_meshes(candidate.family)
    trials = []
    for path in args.inputs:
        mesh, warnings = read_mesh(path)
        mesh_id = mesh_identity(mesh)
        if mesh_id in used:
            raise ValueError(f"{path} duplicates a development or held-out mesh for this tool family")
        used.add(mesh_id)
        source = path.resolve()
        control = run_arm(mesh, source, candidate, baseline, args, sandbox, max_deviation)
        trial = run_arm(mesh, source, candidate, recipe, args, sandbox, max_deviation)
        if control["native_versions"] != trial["native_versions"]:
            raise RuntimeError("The available native tools changed during evaluation")
        trials.append({"mesh": str(source), "mesh_id": mesh_id, "warnings": warnings,
                       "baseline": control, "trial": trial})
    policy = {"baseline": incumbent.id if incumbent else "rules", "tier": 2, "validator": VALIDATOR,
              "budget": args.budget, "timeout": args.timeout, "max_deviation": max_deviation, "format": "ply"}
    return catalog.record_evaluation(candidate, release, trials, policy=policy)


def evaluate_pending(catalog, args) -> dict:
    """Drain the durable candidate queue against a separately supplied holdout pool."""
    if not args.pool.is_dir():
        raise ValueError(f"Holdout pool is not a directory: {args.pool}")
    pending = catalog.pending(VALIDATOR)
    report = {"evaluations": [], "deferred": [], "unreadable": []}
    if not pending:
        return report
    scopes = {candidate.scope for candidate in pending}
    matching = {scope: {} for scope in scopes}
    for path in sorted(args.pool.rglob("*")):
        if path.suffix.lower() not in POOL_SUFFIXES or not path.is_file():
            continue
        try:
            mesh, _ = read_mesh(path)
            pairs = []
            diagnostics = inspect(mesh, intersection_pairs=pairs)
        except (OSError, ReadError, ValueError) as exc:
            report["unreadable"].append({"mesh": str(path), "error": str(exc)})
            continue
        if diagnostics.tier >= 2:
            continue
        analysis = analyze_causes(localize(mesh, pairs, diagnostics.self_intersections))
        for scope in (tool_profile(diagnostics, analysis), tool_profile(diagnostics, analysis, legacy=True)):
            if scope in matching:
                matching[scope].setdefault(mesh_identity(mesh), path)
    attempted = 0
    for candidate in pending:
        if attempted >= args.limit:
            break
        used = catalog.used_meshes(candidate.family)
        inputs = [path for mesh_id, path in matching[candidate.scope].items() if mesh_id not in used][:MIN_HOLDOUTS]
        if len(inputs) < MIN_HOLDOUTS:
            report["deferred"].append({"candidate": candidate.id, "matching_meshes": len(inputs)})
            continue
        attempted += 1
        try:
            options = SimpleNamespace(**{**vars(args), "candidate": candidate.id, "inputs": inputs})
            report["evaluations"].append(evaluate(catalog, options))
        except (OSError, ValueError, RuntimeError) as exc:
            report["deferred"].append({"candidate": candidate.id, "error": str(exc)})
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_LOG_DIR / "repair.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List candidates and active versions")
    for command in ("history", "rollback"):
        commands.add_parser(command).add_argument("candidate")
    trial = commands.add_parser("evaluate", help="Compare a candidate against the active tool or rules")
    trial.add_argument("candidate")
    trial.add_argument("inputs", type=Path, nargs="+")
    drain = commands.add_parser("evaluate-pending", help="Evaluate queued candidates using a holdout directory")
    drain.add_argument("--pool", type=Path, required=True)
    drain.add_argument("--limit", type=int, default=10)
    for command in (trial, drain):
        command.add_argument("--budget", type=int, default=24)
        command.add_argument("--timeout", type=float, default=45)
        command.add_argument("--config", type=Path)
        command.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
        command.add_argument("--native-wsl")
    args = parser.parse_args(argv)
    if args.command in ("evaluate", "evaluate-pending") and (args.budget < 1 or not 0 < args.timeout < math.inf):
        parser.error("--budget and --timeout must be positive and finite")
    if args.command == "evaluate-pending" and args.limit < 1:
        parser.error("--limit must be positive")
    if not args.db.is_file():
        parser.error(f"Repair database not found: {args.db}")
    try:
        with closing(sqlite3.connect(args.db, timeout=30)) as db:
            catalog = Journal(db).tools
            if args.command == "evaluate":
                result = evaluate(catalog, args)
            elif args.command == "evaluate-pending":
                result = evaluate_pending(catalog, args)
            elif args.command == "list":
                result = catalog.list()
            else:
                result = getattr(catalog, args.command)(args.candidate)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"Tool catalog: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
