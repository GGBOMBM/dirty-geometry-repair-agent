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
from datetime import UTC, datetime, timedelta
from pathlib import Path

ARTIFACT_NAME = re.compile(r"[a-f0-9]{64}\.npz")
DEFAULT_STORE = Path(".mesh-repair")
REPORTED_PATHS = 100


def run_recency(db: sqlite3.Connection) -> list[str]:
    """Run ids, newest first.

    ``nodes.id`` is a monotonic counter, so the highest node id a run owns orders
    it against every other run even when timestamps are missing or equal.
    """
    return [run for run, in db.execute(
        "SELECT r.id FROM runs r LEFT JOIN nodes n ON n.run_id = r.id "
        "GROUP BY r.id ORDER BY COALESCE(MAX(n.id), 0) DESC, r.id DESC"
    )]


def run_started(db: sqlite3.Connection) -> dict[str, datetime | None]:
    """Wall-clock start of each run. Databases created before the column existed
    report ``None``, which callers treat as "age unknown"."""
    started = {}
    for run, value in db.execute("SELECT id, started_at FROM runs"):
        started[run] = None if not value else parse_time(value)
    return started


def parse_time(value: str) -> datetime | None:
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def artifact_runs(db: sqlite3.Connection) -> dict[str, set[str]]:
    """Map every referenced artifact to the runs whose nodes point at it."""
    owners: dict[str, set[str]] = {}
    for run, artifact in db.execute("SELECT run_id, artifact FROM nodes WHERE artifact IS NOT NULL"):
        owners.setdefault(artifact, set()).add(run)
    if "original_artifact" in {row[1] for row in db.execute("PRAGMA table_info(runs)")}:
        for run, artifact in db.execute("SELECT id,original_artifact FROM runs WHERE original_artifact IS NOT NULL"):
            owners.setdefault(artifact, set()).add(run)
    for run, artifact in db.execute(
        "WITH RECURSIVE ancestors(run, ancestor) AS (SELECT id,source_run FROM runs WHERE source_run IS NOT NULL "
        "UNION SELECT a.run,r.source_run FROM ancestors a JOIN runs r ON r.id=a.ancestor "
        "WHERE r.source_run IS NOT NULL) SELECT a.run,n.artifact FROM ancestors a "
        "JOIN runs r ON r.id=a.ancestor AND r.source_run IS NULL JOIN nodes n ON n.id=("
        "SELECT min(id) FROM nodes WHERE run_id=r.id AND parent IS NULL AND action IS NULL AND artifact IS NOT NULL)"
    ):
        owners.setdefault(artifact, set()).add(run)
    return owners


def _detected(objects: Path) -> dict[str, Path]:
    found = {}
    if objects.is_dir():
        for path in objects.iterdir():
            if path.is_file() and ARTIFACT_NAME.fullmatch(path.name):
                found[path.name[:64]] = path
    return found


def plan_prune(db: sqlite3.Connection | None, objects: Path, *, keep_runs: int = 0,
               keep_days: float | None = None, max_bytes: int | None = None,
               allow_unaudited: bool = False, now: datetime | None = None) -> dict:
    """Decide which stored artifacts to drop, without deleting anything.

    Artifacts referenced by the ``keep_runs`` most recent runs, or by runs started
    within ``keep_days``, are kept. A run whose start time is unknown is kept too:
    its age cannot be established, so it is not proven old. Everything else is a
    candidate — including orphans that no node references, left behind by an
    interrupted run. Candidates are ordered by the recency of the most recent run
    referencing them, oldest first, so a ``max_bytes`` budget discards the least
    useful data first.
    """
    if keep_runs < 0:
        raise ValueError("keep_runs must not be negative")
    if keep_days is not None and keep_days <= 0:
        raise ValueError("keep_days must be positive")
    if keep_runs == 0 and keep_days is None:
        raise ValueError("a retention window is required")
    if max_bytes is not None and max_bytes < 0:
        raise ValueError("max_bytes must not be negative")
    now = now or datetime.now(UTC)
    runs = run_recency(db) if db is not None else []
    owners = artifact_runs(db) if db is not None else {}
    files = _detected(objects)
    total_bytes = sum(path.stat().st_size for path in files.values())
    report = {
        "database": None, "objects": str(objects), "keep_runs": keep_runs,
        "keep_days": keep_days, "max_bytes": max_bytes, "audited": bool(runs),
        "runs_total": len(runs), "runs_kept": [], "runs_losing_snapshots": [],
        "undated_runs": 0, "files_total": len(files), "bytes_total": total_bytes,
        "bytes_protected": 0, "delete_files": 0, "reclaim_bytes": 0,
        "bytes_after": total_bytes, "missing_referenced": 0,
        "missing_referenced_sample": [], "delete": [], "delete_sample": [],
        "delete_sample_truncated": 0, "applied": False,
    }
    if not runs and not allow_unaudited:
        # Without run rows every stored artifact looks like an orphan. Refuse rather
        # than empty a store that belongs to a different, absent database.
        return {**report, "status": "no_runs"}

    protected_runs = set(runs[:keep_runs])
    undated = 0
    if keep_days is not None and runs:
        cutoff = now - timedelta(days=keep_days)
        for run, started in run_started(db).items():
            if run in protected_runs:
                continue
            if started is None:
                undated += 1
                protected_runs.add(run)
            elif started >= cutoff:
                protected_runs.add(run)
    kept_order = [run for run in runs if run in protected_runs]
    protected = {artifact for artifact, runs_of in owners.items()
                 if runs_of.intersection(protected_runs)}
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
        **report,
        "status": "planned" if runs else "unaudited",
        "runs_kept": kept_order,
        "runs_losing_snapshots": dropped_runs,
        "undated_runs": undated,
        "bytes_protected": sum(files[artifact].stat().st_size
                               for artifact in protected if artifact in files),
        "delete_files": len(chosen),
        "reclaim_bytes": total_bytes - remaining,
        "bytes_after": remaining,
        "missing_referenced": len(missing),
        "missing_referenced_sample": missing[:REPORTED_PATHS],
        # "delete" is the complete plan; the report prints only the sample.
        "delete": [files[artifact].name for artifact in chosen],
        "delete_sample": [files[artifact].name for artifact in chosen[:REPORTED_PATHS]],
        "delete_sample_truncated": max(0, len(chosen) - REPORTED_PATHS),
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


def discover_stores(root: Path) -> list[Path]:
    """Directories under ``root`` that hold an ``objects/`` snapshot store."""
    return sorted({path.parent for path in root.rglob("objects") if path.is_dir()})


def _prune_store(store: Path, args, now: datetime) -> dict:
    objects = store / "objects"
    database = store / "repair.sqlite3"
    if database.is_file():
        with closing(sqlite3.connect(database, timeout=30)) as db:
            report = plan_prune(db, objects, keep_runs=args.keep_runs, keep_days=args.keep_days,
                                max_bytes=args.max_bytes, allow_unaudited=args.allow_unaudited,
                                now=now)
            report["database"] = str(database.resolve())
    else:
        report = plan_prune(None, objects, keep_runs=args.keep_runs, keep_days=args.keep_days,
                            max_bytes=args.max_bytes, allow_unaudited=args.allow_unaudited,
                            now=now)
    report["store"] = str(store)
    if args.apply and report["delete_files"]:
        return apply_prune(report, objects)
    if args.apply:
        return {**report, "applied": True, "deleted_files": 0, "deleted_bytes": 0}
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--store", type=Path,
                        help="A single snapshot store holding objects/.")
    target.add_argument("--scan", type=Path,
                        help="Discover and prune every objects/ store under this directory.")
    parser.add_argument("--database", type=Path,
                        help="Audit database for --store. Defaults to <store>/repair.sqlite3 "
                             "when --store is given, otherwise <log-dir>/repair.sqlite3.")
    parser.add_argument("--keep-runs", type=int, default=0,
                        help="Keep every artifact referenced by this many most recent runs.")
    parser.add_argument("--keep-days", type=float,
                        help="Keep every artifact referenced by a run started within this many days.")
    parser.add_argument("--max-bytes", type=int,
                        help="Also stop deleting once a store is at or below this size.")
    parser.add_argument("--allow-unaudited", action="store_true",
                        help="Also prune a findable store that has no audit database.")
    parser.add_argument("--apply", action="store_true",
                        help="Delete the planned files. Without it the report is read-only.")
    args = parser.parse_args(argv)
    if args.keep_runs < 0:
        parser.error("--keep-runs must not be negative")
    if args.keep_days is not None and args.keep_days <= 0:
        parser.error("--keep-days must be positive")
    if args.keep_runs == 0 and args.keep_days is None:
        parser.error("Supply --keep-runs or --keep-days")
    if args.max_bytes is not None and args.max_bytes < 0:
        parser.error("--max-bytes must not be negative")
    now = datetime.now(UTC)
    if args.scan is not None:
        root = args.scan.resolve()
        if not root.is_dir():
            parser.error(f"Scan directory not found: {root}")
        reports = [_prune_store(store, args, now) for store in discover_stores(root)]
        printable = [_printable(report) for report in reports]
        summary = {
            "mode": "scan", "root": str(root), "stores": printable,
            "stores_found": len(printable),
            "stores_with_deletions": sum(1 for report in printable if report["delete_files"]),
            "unaudited_stores": sum(1 for report in printable if not report["audited"]),
            "files_deleted": sum(report.get("deleted_files", 0) for report in printable),
            "bytes_reclaimed": sum(report.get("deleted_bytes", 0) for report in printable),
            "applied": args.apply,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    store = args.store.resolve()
    # --store always names a store, so its database is the sibling repair.sqlite3
    # unless the caller overrides it (the default layout keeps the database in logs/).
    database = args.database.resolve() if args.database is not None else store / "repair.sqlite3"
    if not database.is_file() and not args.allow_unaudited:
        parser.error(f"Audit database not found: {database}")
    if database.is_file():
        with closing(sqlite3.connect(database, timeout=30)) as db:
            report = plan_prune(db, store / "objects", keep_runs=args.keep_runs,
                                keep_days=args.keep_days, max_bytes=args.max_bytes,
                                allow_unaudited=args.allow_unaudited, now=now)
        report["database"] = str(database)
    else:
        report = plan_prune(None, store / "objects", keep_runs=args.keep_runs,
                            keep_days=args.keep_days, max_bytes=args.max_bytes,
                            allow_unaudited=args.allow_unaudited, now=now)
    if args.apply and report["delete_files"]:
        report = apply_prune(report, store / "objects")
    elif args.apply:
        report = {**report, "applied": True, "deleted_files": 0, "deleted_bytes": 0}
    print(json.dumps(_printable(report), ensure_ascii=False, indent=2))
    return 0


def _printable(report: dict) -> dict:
    return {key: value for key, value in report.items() if key != "delete"}


if __name__ == "__main__":
    raise SystemExit(main())
