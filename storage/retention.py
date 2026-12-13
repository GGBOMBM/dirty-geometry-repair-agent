"""Budgeted pruning of the content-addressed snapshot store.

A repair keeps every intermediate artifact it produced, and nothing deletes them,
so a batch grows the store without bound. This tool removes the artifacts of runs
outside a retention window while leaving the audit rows that describe them. The
newest runs are protected unconditionally, so ``--from-node`` recovery keeps
working for them; older runs keep their rows but lose the recoverable snapshot.

Nothing is removed without ``--apply``.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from . import DEFAULT_LOG_DIR

ARTIFACT_NAME = re.compile(r"[a-f0-9]{64}\.npz")
DEFAULT_STORE = Path(".mesh-repair")
REPORTED_PATHS = 100


def run_recency(db: sqlite3.Connection) -> list[str]:
    """Run ids, newest first.

    The schema records no timestamps, but ``nodes.id`` is a monotonic counter, so
    the highest node id a run owns orders it against every other run.
    """
    return [run for run, in db.execute(
        "SELECT r.id FROM runs r LEFT JOIN nodes n ON n.run_id = r.id "
        "GROUP BY r.id ORDER BY COALESCE(MAX(n.id), 0) DESC, r.id DESC"
    )]


def artifact_runs(db: sqlite3.Connection) -> dict[str, set[str]]:
    """Map every referenced artifact to the runs whose nodes point at it."""
    owners: dict[str, set[str]] = {}
    for run, artifact in db.execute("SELECT run_id, artifact FROM nodes WHERE artifact IS NOT NULL"):
        owners.setdefault(artifact, set()).add(run)
    return owners


def plan_prune(db: sqlite3.Connection, objects: Path, *, keep_runs: int,
               max_bytes: int | None = None) -> dict:
    """Decide which stored artifacts to drop, without deleting anything.

    Artifacts referenced by the ``keep_runs`` most recent runs are always kept.
    Everything else is a candidate: artifacts of older runs, and orphans that no
    node references (left behind by an interrupted run). Candidates are ordered by
    the recency of the most recent run that references them, oldest first, so a
    ``max_bytes`` budget discards the least useful data first.
    """
    if keep_runs < 1:
        raise ValueError("keep_runs must be at least 1")
    if max_bytes is not None and max_bytes < 0:
        raise ValueError("max_bytes must not be negative")
    runs = run_recency(db)
    owners = artifact_runs(db)
    files = {}
    if objects.is_dir():
        for path in objects.iterdir():
            if path.is_file() and ARTIFACT_NAME.fullmatch(path.name):
                files[path.name[:64]] = path
    total_bytes = sum(path.stat().st_size for path in files.values())
    if not runs:
        # Without run rows every stored artifact looks like an orphan. Refuse rather
        # than empty a store that belongs to a different, absent database.
        return {
            "database": None, "objects": str(objects), "keep_runs": keep_runs,
            "max_bytes": max_bytes, "status": "no_runs", "runs_total": 0,
            "runs_kept": [], "runs_losing_snapshots": [], "files_total": len(files),
            "bytes_total": total_bytes, "bytes_protected": 0, "delete_files": 0,
            "reclaim_bytes": 0, "bytes_after": total_bytes,
            "missing_referenced": 0, "missing_referenced_sample": [],
            "delete": [], "delete_sample": [], "delete_sample_truncated": 0, "applied": False,
        }
    protected_runs = runs[:keep_runs]
    protected = {artifact for artifact, runs_of in owners.items() if runs_of.intersection(protected_runs)}
    position = {run: index for index, run in enumerate(runs)}

    def recency(artifact: str) -> float:
        referenced = owners.get(artifact)
        return min(position[run] for run in referenced) if referenced else float("inf")

    candidates = [artifact for artifact in files if artifact not in protected]
    candidates.sort(key=lambda artifact: (-recency(artifact), artifact))

    chosen = []
    remaining = total_bytes
    for artifact in candidates:
        if max_bytes is not None and remaining <= max_bytes:
            break
        chosen.append(artifact)
        remaining -= files[artifact].stat().st_size

    dropped_runs = sorted({run for artifact in chosen for run in owners.get(artifact, ())})
    missing = sorted(artifact for artifact in protected if artifact not in files)
    return {
        "database": None,
        "objects": str(objects),
        "keep_runs": keep_runs,
        "max_bytes": max_bytes,
        "status": "planned",
        "runs_total": len(runs),
        "runs_kept": protected_runs,
        "runs_losing_snapshots": dropped_runs,
        "files_total": len(files),
        "bytes_total": total_bytes,
        "bytes_protected": sum(files[artifact].stat().st_size for artifact in protected if artifact in files),
        "delete_files": len(chosen),
        "reclaim_bytes": total_bytes - remaining,
        "bytes_after": remaining,
        "missing_referenced": len(missing),
        "missing_referenced_sample": missing[:REPORTED_PATHS],
        # "delete" is the complete plan; the report prints only the sample.
        "delete": [files[artifact].name for artifact in chosen],
        "delete_sample": [files[artifact].name for artifact in chosen[:REPORTED_PATHS]],
        "delete_sample_truncated": max(0, len(chosen) - REPORTED_PATHS),
        "applied": False,
    }


def apply_prune(report: dict, objects: Path) -> dict:
    """Delete the planned files. Only names matching the artifact pattern are touched."""
    removed, reclaimed = 0, 0
    for name in report["delete"]:
        path = objects / name
        if not ARTIFACT_NAME.fullmatch(path.name) or not path.is_file():
            continue
        size = path.stat().st_size
        path.unlink()
        removed += 1
        reclaimed += size
    return {**report, "applied": True, "deleted_files": removed, "deleted_bytes": reclaimed,
            "delete": [], "delete_sample": [], "delete_sample_truncated": 0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path,
                        help="Snapshot store holding objects/ (default: .mesh-repair)")
    parser.add_argument("--database", type=Path,
                        help="Audit database. Defaults to <store>/repair.sqlite3 when --store is given, "
                             "otherwise <log-dir>/repair.sqlite3.")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR,
                        help="Directory holding the default repair.sqlite3.")
    parser.add_argument("--keep-runs", type=int, required=True,
                        help="Keep every artifact referenced by this many most recent runs.")
    parser.add_argument("--max-bytes", type=int,
                        help="Also stop deleting once the store is at or below this size.")
    parser.add_argument("--apply", action="store_true",
                        help="Delete the planned files. Without it the report is read-only.")
    args = parser.parse_args(argv)
    if args.keep_runs < 1:
        parser.error("--keep-runs must be at least 1")
    if args.max_bytes is not None and args.max_bytes < 0:
        parser.error("--max-bytes must not be negative")
    store = (args.store or DEFAULT_STORE).resolve()
    objects = store / "objects"
    database = args.database or ((store if args.store is not None else args.log_dir) / "repair.sqlite3")
    database = database.resolve()
    if not database.is_file():
        parser.error(f"Audit database not found: {database}")
    with closing(sqlite3.connect(database, timeout=30)) as db:
        report = plan_prune(db, objects, keep_runs=args.keep_runs, max_bytes=args.max_bytes)
        report["database"] = str(database)
        if args.apply and report["delete_files"]:
            report = apply_prune(report, objects)
        elif args.apply:
            report = {**report, "applied": True, "deleted_files": 0, "deleted_bytes": 0}
    printable = {key: value for key, value in report.items() if key != "delete"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
