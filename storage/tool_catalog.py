"""Candidate tools, held-out evaluations, and reversible active releases."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256

import numpy as np

MIN_HOLDOUTS = 3


def _key(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def mesh_identity(mesh) -> str:
    """Ignore reindexing, winding and unused vertices when excluding reused samples."""
    points, inverse = np.unique(mesh.points[mesh.faces.reshape(-1)], axis=0, return_inverse=True)
    points[points == 0] = 0
    faces = np.sort(inverse.reshape(-1, 3), axis=1)
    ordered = faces[np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))]
    digest = sha256(len(points).to_bytes(8, "little") + points.astype("<f8").tobytes())
    digest.update(ordered.astype("<i8").tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ToolCandidate:
    id: str
    family: str
    scope: str
    validator: str
    name: str
    version: str
    extension: dict

    def action(self) -> dict:
        return {"name": self.name, "version": self.version, "extension": self.extension}

    def matches(self, action: dict) -> bool:
        return (self.name, self.version) == (action["name"], action["version"])


class ToolCatalog:
    def __init__(self, db):
        self.db = db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS tool_candidates (
                id TEXT PRIMARY KEY, family TEXT NOT NULL, scope TEXT NOT NULL, validator TEXT NOT NULL,
                name TEXT NOT NULL, version TEXT NOT NULL, extension TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS tool_candidates_by_family ON tool_candidates(family);
            CREATE TABLE IF NOT EXISTS tool_origins (
                candidate TEXT NOT NULL, mesh_id TEXT NOT NULL, run_id TEXT NOT NULL,
                PRIMARY KEY(candidate,mesh_id)
            );
            CREATE TABLE IF NOT EXISTS tool_evaluations (
                id INTEGER PRIMARY KEY, candidate TEXT NOT NULL, decision TEXT NOT NULL, report TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS tool_evaluations_by_candidate ON tool_evaluations(candidate);
            CREATE TABLE IF NOT EXISTS tool_holdouts (
                family TEXT NOT NULL, mesh_id TEXT NOT NULL, evaluation INTEGER NOT NULL,
                PRIMARY KEY(family,mesh_id)
            );
            CREATE TABLE IF NOT EXISTS tool_releases (
                id INTEGER PRIMARY KEY, candidate TEXT NOT NULL, previous INTEGER, evaluation INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tool_heads (
                family TEXT PRIMARY KEY, release INTEGER NOT NULL
            );
        """)

    @staticmethod
    def _decode(row) -> ToolCandidate:
        return ToolCandidate(*row[:-1], json.loads(row[-1]))

    def get(self, candidate_id: str) -> ToolCandidate:
        row = self.db.execute("SELECT * FROM tool_candidates WHERE id=?", (candidate_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown tool candidate {candidate_id}")
        return self._decode(row)

    def propose(self, action: dict, scope: str, validator: str, mesh_ids, run_id: str) -> str:
        extension = action["extension"]
        if "steps" in extension:
            shape = ["steps", [step["op"] for step in extension["steps"]]]
        elif "program" in extension:
            shape = ["program", [step["op"] for step in extension["program"]]]
        else:
            shape = ["source_tool", extension["source_tool"]["language"]]
        family = _key([validator, scope, shape])
        cid = "tool_" + _key([family, action["name"], action["version"]])[:24]
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO tool_candidates VALUES (?,?,?,?,?,?,?)",
                            (cid, family, scope, validator, action["name"], action["version"],
                             json.dumps(extension, sort_keys=True)))
            self.db.executemany("INSERT OR IGNORE INTO tool_origins VALUES (?,?,?)",
                                ((cid, mesh_id, run_id) for mesh_id in mesh_ids))
        return cid

    def head(self, family: str) -> tuple[int, ToolCandidate] | None:
        row = self.db.execute(
            "SELECT r.id,c.* FROM tool_heads h JOIN tool_releases r ON r.id=h.release "
            "JOIN tool_candidates c ON c.id=r.candidate WHERE h.family=?", (family,),
        ).fetchone()
        return (row[0], self._decode(row[1:])) if row else None

    def predecessor(self, release: int) -> ToolCandidate | None:
        row = self.db.execute(
            "SELECT c.* FROM tool_releases current JOIN tool_releases previous ON previous.id=current.previous "
            "JOIN tool_candidates c ON c.id=previous.candidate WHERE current.id=?", (release,),
        ).fetchone()
        return self._decode(row) if row else None

    def active_for(self, scope: str, validator: str) -> list[ToolCandidate]:
        return [self._decode(row) for row in self.db.execute(
            "SELECT c.* FROM tool_heads h JOIN tool_releases r ON r.id=h.release "
            "JOIN tool_candidates c ON c.id=r.candidate WHERE c.scope=? AND c.validator=? ORDER BY r.id DESC",
            (scope, validator),
        )]

    def list(self) -> list[dict]:
        return [{**asdict(self._decode(row[:-1])), "active": bool(row[-1])} for row in self.db.execute(
            "SELECT c.*,r.candidate=c.id FROM tool_candidates c LEFT JOIN tool_heads h ON h.family=c.family "
            "LEFT JOIN tool_releases r ON r.id=h.release ORDER BY c.rowid DESC"
        )]

    def pending(self, validator: str) -> list[ToolCandidate]:
        return [self._decode(row) for row in self.db.execute(
            "SELECT c.* FROM tool_candidates c WHERE c.validator=? AND NOT EXISTS "
            "(SELECT 1 FROM tool_evaluations e WHERE e.candidate=c.id) ORDER BY c.rowid",
            (validator,),
        )]

    def history(self, candidate_id: str) -> list[dict]:
        self.get(candidate_id)
        return [{"id": event, **json.loads(report), "event": decision}
                for event, decision, report in self.db.execute(
            "SELECT id,decision,report FROM tool_evaluations WHERE candidate=? ORDER BY id", (candidate_id,),
        )]

    def used_meshes(self, family: str) -> set[str]:
        return {row[0] for row in self.db.execute(
            "SELECT o.mesh_id FROM tool_origins o JOIN tool_candidates c ON c.id=o.candidate WHERE c.family=? "
            "UNION SELECT mesh_id FROM tool_holdouts WHERE family=?", (family, family),
        )}

    def record_evaluation(self, candidate: ToolCandidate, expected_head: int | None, trials: list[dict],
                          *, policy: dict) -> dict:
        ids = {trial["mesh_id"] for trial in trials}
        if len(trials) < MIN_HOLDOUTS or len(ids) != len(trials):
            raise ValueError(f"At least {MIN_HOLDOUTS} distinct held-out meshes are required")
        gained = sum(t["trial"]["accepted"] and not t["baseline"]["accepted"]
                     and candidate.name in t["trial"]["actions"] for t in trials)
        lost = sum(t["baseline"]["accepted"] and not t["trial"]["accepted"] for t in trials)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            head = self.head(candidate.family)
            release = head[0] if head else None
            if release != expected_head:
                raise ValueError("The active tool changed during evaluation; rerun the comparison")
            if ids & self.used_meshes(candidate.family):
                raise ValueError("A held-out mesh was used to develop or evaluate this tool family")
            active = bool(head and head[1].id == candidate.id)
            decision = "kept_active" if active else "not_promoted"
            if active and lost:
                decision = "rolled_back"
            elif not active and gained and not lost:
                decision = "promoted"
            report = {"candidate": candidate.id, "decision": decision, "gained": gained, "lost": lost,
                      "policy": policy, "trials": trials, "at": datetime.now(UTC).isoformat()}
            audit = self._event(candidate.id, decision, report)
            self.db.executemany("INSERT INTO tool_holdouts VALUES (?,?,?)",
                                ((candidate.family, mesh_id, audit) for mesh_id in sorted(ids)))
            if decision == "promoted":
                cursor = self.db.execute(
                    "INSERT INTO tool_releases(candidate,previous,evaluation) VALUES (?,?,?)",
                    (candidate.id, release, audit),
                )
                self.db.execute("INSERT INTO tool_heads VALUES (?,?) ON CONFLICT(family) DO UPDATE SET release=excluded.release",
                                (candidate.family, cursor.lastrowid))
            elif decision == "rolled_back":
                report["restored"] = self._restore(candidate.family, release)
                self.db.execute("UPDATE tool_evaluations SET report=? WHERE id=?", (json.dumps(report), audit))
        return report

    def rollback(self, candidate_id: str) -> dict:
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            candidate = self.get(candidate_id)
            head = self.head(candidate.family)
            if not head or head[1].id != candidate.id:
                raise ValueError("Only the active version can be rolled back")
            report = {"candidate": candidate.id, "decision": "rolled_back",
                      "restored": self._restore(candidate.family, head[0]), "at": datetime.now(UTC).isoformat()}
            self._event(candidate_id, "manual_rollback", report)
        return report

    def _restore(self, family: str, release: int) -> str | None:
        previous, = self.db.execute("SELECT previous FROM tool_releases WHERE id=?", (release,)).fetchone()
        if previous is None:
            self.db.execute("DELETE FROM tool_heads WHERE family=?", (family,))
            return None
        self.db.execute("UPDATE tool_heads SET release=? WHERE family=?", (previous, family))
        return self.head(family)[1].id

    def _event(self, candidate: str, decision: str, report: dict) -> int:
        return self.db.execute("INSERT INTO tool_evaluations(candidate,decision,report) VALUES (?,?,?)",
                               (candidate, decision, json.dumps(report))).lastrowid
