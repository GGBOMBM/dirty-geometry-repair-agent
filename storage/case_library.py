"""Import accepted repair cases from per-store databases into a shared case library.

Runs started with an ad-hoc ``--store`` keep their audit database and case library
inside that store.  The default library is ``logs/repair.sqlite3``.  This module
copies current-validator accepted cases, plus the minimal root node, analysis and
profile rows needed for retrieval and embedding back-fill, into a target database so
later runs can retrieve them as historical hints.

Only cases whose validator matches the current one are copied: older-validator cases
must be re-verified with the current validator before they can enter the library.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .journal import VALIDATOR, Journal

DEFAULT_LIBRARY = Path("logs") / "repair.sqlite3"


def resolve_database(path) -> Path:
    """A store directory keeps its database at ``repair.sqlite3``."""
    path = Path(path)
    return path / "repair.sqlite3" if path.is_dir() else path


def _has_table(db: sqlite3.Connection, name: str) -> bool:
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def _copy_profile(source, target, run: str) -> int:
    if not _has_table(source, "case_profiles"):
        return 0
    row = source.execute(
        "SELECT run_id, signature, trajectory, summary FROM case_profiles WHERE run_id=?", (run,)
    ).fetchone()
    if row is None:
        return 0
    return target.execute("INSERT OR IGNORE INTO case_profiles VALUES (?,?,?,?)", row).rowcount


def _copy_embeddings(source, target, run: str) -> int:
    if not _has_table(source, "case_embeddings"):
        return 0
    copied = 0
    for row in source.execute(
        "SELECT run_id, model_id, summary, embedding FROM case_embeddings WHERE run_id=?", (run,)
    ).fetchall():
        copied += target.execute("INSERT OR IGNORE INTO case_embeddings VALUES (?,?,?,?)", row).rowcount
    return copied


def _copy_root(source, target, run: str) -> tuple[int, int]:
    """Copy the run's first root node and its analysis (used for embedding back-fill)."""
    row = source.execute(
        "SELECT id, artifact, status, report FROM nodes WHERE run_id=? AND parent IS NULL ORDER BY id LIMIT 1",
        (run,),
    ).fetchone()
    if row is None:
        return 0, 0
    old_node, artifact, status, report = row
    new_node = target.execute(
        "INSERT INTO nodes (run_id, parent, artifact, action, status, report) VALUES (?,?,?,?,?,?)",
        (run, None, artifact, None, status, report),
    ).lastrowid
    analyses = 0
    if _has_table(source, "analyses"):
        analysis = source.execute("SELECT report FROM analyses WHERE node_id=?", (old_node,)).fetchone()
        if analysis is not None:
            target.execute("INSERT OR IGNORE INTO analyses (node_id, run_id, report) VALUES (?,?,?)",
                           (new_node, run, analysis[0]))
            analyses = 1
    return 1, analyses


def import_cases(target, sources, *, validator: str = VALIDATOR) -> dict:
    """Copy eligible accepted cases from ``sources`` into the library at ``target``."""
    target_path = resolve_database(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"target": str(target_path), "validator": validator, "imported": [], "existing": [],
               "other_validator": 0, "missing_sources": [], "profiles": 0, "embeddings": 0,
               "nodes": 0, "analyses": 0}
    with closing(sqlite3.connect(target_path)) as target_db, target_db:
        Journal(target_db)
        for source in sources:
            source_path = resolve_database(source)
            if not source_path.is_file():
                summary["missing_sources"].append(str(source_path))
                continue
            with closing(sqlite3.connect(source_path)) as source_db:
                if not _has_table(source_db, "cases"):
                    summary["missing_sources"].append(str(source_path))
                    continue
                rows = source_db.execute(
                    "SELECT run_id, tier, vector, trace, validator FROM cases ORDER BY run_id"
                ).fetchall()
                for run, tier, vector, trace, source_validator in rows:
                    if source_validator != validator:
                        summary["other_validator"] += 1
                        continue
                    if target_db.execute("SELECT 1 FROM cases WHERE run_id=?", (run,)).fetchone():
                        summary["existing"].append(run)
                        continue
                    target_db.execute("INSERT INTO cases VALUES (?,?,?,?,?)",
                                      (run, tier, vector, trace, source_validator))
                    summary["profiles"] += _copy_profile(source_db, target_db, run)
                    summary["embeddings"] += _copy_embeddings(source_db, target_db, run)
                    nodes, analyses = _copy_root(source_db, target_db, run)
                    summary["nodes"] += nodes
                    summary["analyses"] += analyses
                    summary["imported"].append(run)
    return summary


def list_cases(store) -> dict:
    database = resolve_database(store)
    with closing(sqlite3.connect(database)) as db:
        if not _has_table(db, "cases"):
            return {"store": str(database), "cases": []}
        rows = db.execute("SELECT run_id, tier, validator, trace FROM cases ORDER BY run_id").fetchall()
        profiles = {row[0] for row in db.execute("SELECT run_id FROM case_profiles")} if _has_table(db, "case_profiles") else set()
        embeddings = {row[0] for row in db.execute("SELECT run_id FROM case_embeddings")} if _has_table(db, "case_embeddings") else set()
    cases = []
    for run, tier, validator, trace in rows:
        steps = json.loads(trace or "[]")
        cases.append({"run_id": run, "tier": tier, "validator": validator,
                      "steps": len(steps), "snapshot_scoped_steps": sum(1 for step in steps if step.get("snapshot_scoped")),
                      "profile": run in profiles, "embedding": run in embeddings})
    return {"store": str(database), "cases": cases}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge per-store accepted cases into a shared case library")
    commands = parser.add_subparsers(dest="command", required=True)
    merge = commands.add_parser("import", help="Copy accepted cases from stores into a target database")
    merge.add_argument("sources", nargs="+", help="Source store directories or repair.sqlite3 files")
    merge.add_argument("--target", default=str(DEFAULT_LIBRARY), help="Target store directory or database")
    show = commands.add_parser("list", help="List the cases stored in a library")
    show.add_argument("store", nargs="?", default=str(DEFAULT_LIBRARY), help="Store directory or database")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "import":
        print(json.dumps(import_cases(args.target, args.sources), ensure_ascii=False, indent=1))
    else:
        print(json.dumps(list_cases(args.store), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
