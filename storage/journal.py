"""SQLite repair history and similarity search over validated repair cases."""

import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from geometry.mesh import Diagnostics
from .embedding import BgeM3, DIMENSION, diagnosis_text


VALIDATOR = "surface-v1"


def fingerprint(d: Diagnostics) -> np.ndarray:
    defects = np.array([d.degenerate_faces, d.duplicate_faces, d.open_edges, d.reversed_edges,
                        d.nonmanifold_edges, d.self_intersections], dtype=float)
    vector = np.r_[(defects > 0) * 2, np.log1p(defects * 100 / max(d.faces, 1)),
                   np.log1p(d.faces) / 5]
    return vector / np.linalg.norm(vector)


class Journal:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, source TEXT, target INTEGER,
                status TEXT, winner INTEGER, source_run TEXT, source_node INTEGER
            );
            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY, run_id TEXT, parent INTEGER, artifact TEXT,
                action TEXT, status TEXT, report TEXT
            );
            CREATE TABLE IF NOT EXISTS cases (
                run_id TEXT PRIMARY KEY, tier INTEGER, vector TEXT, trace TEXT, validator TEXT
            );
            CREATE TABLE IF NOT EXISTS plans (
                id INTEGER PRIMARY KEY, run_id TEXT, node_id INTEGER,
                planner TEXT, actions TEXT, reason TEXT
            );
            CREATE TABLE IF NOT EXISTS analyses (
                node_id INTEGER PRIMARY KEY, run_id TEXT, report TEXT
            );
            CREATE TABLE IF NOT EXISTS case_embeddings (
                run_id TEXT NOT NULL, model_id TEXT NOT NULL,
                summary TEXT NOT NULL, embedding BLOB NOT NULL,
                PRIMARY KEY (run_id, model_id)
            );
            CREATE INDEX IF NOT EXISTS nodes_by_run_parent ON nodes(run_id, parent);
            CREATE TABLE IF NOT EXISTS agent_events (
                id INTEGER PRIMARY KEY, run_id TEXT, node_id INTEGER,
                stage TEXT, report TEXT
            );
            CREATE TABLE IF NOT EXISTS run_model_usage (
                run_id TEXT PRIMARY KEY, report TEXT NOT NULL
            );
        """)

    def node(self, run, parent, artifact, action, status, report) -> int:
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO nodes (run_id,parent,artifact,action,status,report) VALUES (?,?,?,?,?,?)",
                (run, parent, artifact, action, status, json.dumps(report)),
            )
        return cursor.lastrowid

    def retrieve(self, root, tier, versions, *, semantic: BgeM3 | None = None, analysis=None,
                 compatible_extension=None) -> list:
        vector = fingerprint(root)
        candidates = []
        for run, stored, trace in self.db.execute(
            "SELECT run_id, vector, trace FROM cases WHERE tier>=? AND validator=?", (tier, VALIDATOR)
        ):
            actions = json.loads(trace)
            if not actions or any(
                versions.get(action["name"]) != action["version"]
                and not (compatible_extension and compatible_extension(action))
                for action in actions
            ):
                continue
            previous = np.array(json.loads(stored))
            if not np.array_equal(previous[:6] > 0, vector[:6] > 0):
                continue
            similarity = float(previous @ vector)
            if similarity >= 0.85:
                candidates.append((similarity, run, actions))
        candidates.sort(key=lambda case: (-case[0], case[1]))
        if not candidates or semantic is None:
            return candidates[:3]
        query = semantic.encode([diagnosis_text(root.report(), analysis)])
        if query is None:
            return candidates[:3]
        shortlist = candidates[:32]
        vectors = {}
        missing = []
        for _, run, _ in shortlist:
            row = self.db.execute(
                "SELECT embedding FROM case_embeddings WHERE run_id=? AND model_id=?",
                (run, semantic.model_id),
            ).fetchone()
            if row is not None and len(row[0]) == DIMENSION * 4:
                vector = np.frombuffer(row[0], dtype="<f4")
                if np.isfinite(vector).all():
                    vectors[run] = vector
                    continue
            evidence = self.db.execute(
                "SELECT n.report,a.report FROM nodes n LEFT JOIN analyses a ON a.node_id=n.id "
                "WHERE n.run_id=? AND n.parent IS NULL ORDER BY n.id LIMIT 1", (run,)
            ).fetchone()
            if evidence:
                text = diagnosis_text(json.loads(evidence[0]).get("geometry", {}),
                                      json.loads(evidence[1]) if evidence[1] else None)
                missing.append((run, text))
        if missing:
            new_vectors = semantic.encode([text for _, text in missing])
            if new_vectors is None:
                return candidates[:3]
            for (run, text), vector in zip(missing, new_vectors, strict=True):
                self.save_embedding(run, semantic, text, vector)
                vectors[run] = vector
        weight = semantic.config.semantic_weight
        ranked = []
        scores = {}
        for geometry_score, run, actions in shortlist:
            score = geometry_score
            dense_score = None
            if run in vectors:
                dense_score = float(np.clip(query[0] @ vectors[run], -1, 1))
                score = (1 - weight) * geometry_score + weight * dense_score
                semantic.reranked += 1
            ranked.append((score, run, actions))
            scores[run] = {"run_id": run, "geometry_score": geometry_score,
                           "semantic_score": dense_score, "combined_score": score}
        best = sorted(ranked, key=lambda case: (-case[0], case[1]))[:3]
        semantic.matches = [scores[run] for _, run, _ in best]
        return best

    def save_embedding(self, run, semantic: BgeM3, text: str, vector: np.ndarray):
        with self.db:
            self.db.execute(
                "INSERT INTO case_embeddings VALUES (?,?,?,?) "
                "ON CONFLICT(run_id,model_id) DO UPDATE SET summary=excluded.summary,embedding=excluded.embedding",
                (run, semantic.model_id, text, vector.astype("<f4", copy=False).tobytes()),
            )
        semantic.indexed += 1

    def recent_steps(self, run: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT parent, action, status, report FROM nodes "
            "WHERE run_id=? AND action IS NOT NULL ORDER BY id DESC LIMIT 8", (run,)
        )
        return [
            {"node_id": parent, "action": action, "status": status,
             "geometry": json.loads(report).get("geometry")}
            for parent, action, status, report in rows
        ]

    def plan(self, run, node, source, actions, reason):
        with self.db:
            self.db.execute(
                "INSERT INTO plans (run_id,node_id,planner,actions,reason) VALUES (?,?,?,?,?)",
                (run, node, source, json.dumps(actions), reason),
            )

    def analysis(self, run, node, report):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO analyses (node_id,run_id,report) VALUES (?,?,?)",
                (node, run, json.dumps(report)),
            )

    def agent_event(self, run, node, stage, report):
        with self.db:
            self.db.execute(
                "INSERT INTO agent_events (run_id,node_id,stage,report) VALUES (?,?,?,?)",
                (run, node, stage, json.dumps(report)),
            )

    def action_outcome(self, run, parent, action):
        row = self.db.execute(
            "SELECT status,report FROM nodes WHERE run_id=? AND parent=? AND action=? ORDER BY id DESC LIMIT 1",
            (run, parent, action),
        ).fetchone()
        return (row[0], json.loads(row[1])) if row else ("not_run", {})

    def save_model_usage(self, run_id: str, report: dict):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO run_model_usage VALUES (?,?)", (run_id, json.dumps(report)))

    def write_run_log(self, path: Path, summary: dict):
        run_id = summary["run_id"]
        usage = self.db.execute("SELECT report FROM run_model_usage WHERE run_id=?", (run_id,)).fetchone()
        if usage is not None and 'model_usage' not in summary:
            summary = {**summary, 'model_usage': json.loads(usage[0])}
        nodes = [
            {"id": node, "parent": parent, "artifact": artifact, "action": action,
             "status": status, "report": json.loads(report)}
            for node, parent, artifact, action, status, report in self.db.execute(
                "SELECT id,parent,artifact,action,status,report FROM nodes WHERE run_id=? ORDER BY id",
                (run_id,),
            )
        ]
        plans = [
            {"node_id": node, "planner": planner, "actions": json.loads(actions), "reason": reason}
            for node, planner, actions, reason in self.db.execute(
                "SELECT node_id,planner,actions,reason FROM plans WHERE run_id=? ORDER BY id",
                (run_id,),
            )
        ]
        analyses = [
            {"node_id": node, "report": json.loads(report)}
            for node, report in self.db.execute(
                "SELECT node_id,report FROM analyses WHERE run_id=? ORDER BY node_id", (run_id,)
            )
        ]
        agent_events = [
            {"node_id": node, "stage": stage, "report": json.loads(report)}
            for node, stage, report in self.db.execute(
                "SELECT node_id,stage,report FROM agent_events WHERE run_id=? ORDER BY id", (run_id,)
            )
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                json.dump({"summary": summary, "nodes": nodes, "plans": plans,
                           "analyses": analyses, "agent_events": agent_events},
                          file, ensure_ascii=False, indent=2)
                file.write("\n")
            except BaseException:
                file.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
