"""SQLite repair history and similarity search over validated repair cases."""

import json
import os
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geometry.mesh import Diagnostics

from .embedding import DIMENSION, BgeM3, diagnosis_text
from .tool_catalog import ToolCatalog

VALIDATOR = "surface-v3-libigl"
DEFECT_COLUMNS = tuple(f"(json_extract(vector, '$[{index}]') > 0)" for index in range(7))
CASE_SIMILARITY = 0.995


@dataclass(frozen=True)
class CaseCandidate:
    root: Diagnostics
    tier: int
    trace: list[dict]
    analysis: dict


def case_profile(analysis: dict) -> str:
    findings = sorted({(item['cause'], item['confidence']) for item in analysis.get('findings', [])})
    boundaries = sorted({(region['closed_loop'], region['consistent_winding'],
                          bool(region['coincident_boundary_edges']))
                         for region in analysis.get('regions', []) if region['kind'] == 'boundary'})
    return json.dumps([findings, boundaries, analysis.get('face_components', 0) > 1,
                       bool(analysis.get('same_component_pairs')), bool(analysis.get('cross_component_pairs')),
                       bool(analysis.get('seam_split_count'))], separators=(',', ':'))


def fingerprint(d: Diagnostics) -> np.ndarray:
    defects = np.array([d.degenerate_faces, d.duplicate_faces, d.open_edges, d.reversed_edges,
                        d.nonmanifold_edges, d.nonmanifold_vertices, d.self_intersections], dtype=float)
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
                status TEXT, winner INTEGER, source_run TEXT, source_node INTEGER,
                started_at TEXT
            );
            CREATE TABLE IF NOT EXISTS nodes (
                id INTEGER PRIMARY KEY, run_id TEXT, parent INTEGER, artifact TEXT,
                action TEXT, status TEXT, report TEXT
            );
            CREATE TABLE IF NOT EXISTS cases (
                run_id TEXT PRIMARY KEY, tier INTEGER, vector TEXT, trace TEXT, validator TEXT
            );
            CREATE TABLE IF NOT EXISTS case_profiles (
                run_id TEXT PRIMARY KEY, signature TEXT NOT NULL, trajectory TEXT NOT NULL, summary TEXT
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
            CREATE INDEX IF NOT EXISTS nodes_by_run ON nodes(run_id);
            CREATE INDEX IF NOT EXISTS plans_by_run ON plans(run_id);
            CREATE INDEX IF NOT EXISTS analyses_by_run ON analyses(run_id);
            CREATE TABLE IF NOT EXISTS agent_events (
                id INTEGER PRIMARY KEY, run_id TEXT, node_id INTEGER,
                stage TEXT, report TEXT
            );
            CREATE TABLE IF NOT EXISTS run_model_usage (
                run_id TEXT PRIMARY KEY, report TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS agent_events_by_run ON agent_events(run_id);
        """)
        with db:
            # Serialize upgrades when several repair processes open the same older journal.
            db.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in db.execute("PRAGMA table_info(runs)")}
            if "started_at" not in columns:
                db.execute("ALTER TABLE runs ADD COLUMN started_at TEXT")
            if "original_artifact" not in columns:
                db.execute("ALTER TABLE runs ADD COLUMN original_artifact TEXT")
            if "summary" not in {row[1] for row in db.execute("PRAGMA table_info(case_profiles)")}:
                db.execute("ALTER TABLE case_profiles ADD COLUMN summary TEXT")
        db.execute(f"CREATE INDEX IF NOT EXISTS cases_defects ON cases(validator, {', '.join(DEFECT_COLUMNS)}, tier)")
        self.tools = ToolCatalog(db)

    def node(self, run, parent, artifact, action, status, report) -> int:
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO nodes (run_id,parent,artifact,action,status,report) VALUES (?,?,?,?,?,?)",
                (run, parent, artifact, action, status, json.dumps(report)),
            )
        return cursor.lastrowid

    def best_node(self, run_id: str, available: Callable[[str], bool] | None = None) -> tuple[int, str] | None:
        """The run's best snapshot node, ordered like PlanningAgent.priority; export nodes excluded."""
        return next(((node, artifact) for node, artifact, _ in self.ranked_nodes([run_id])
                     if available is None or available(artifact)), None)

    def ranked_nodes(self, runs: list[str], *, crossings_first: bool = False) -> list[tuple[int, str, str]]:
        ranked = []
        for node_id, artifact, run_id, report in self.db.execute(
                "SELECT id, artifact, run_id, report FROM nodes WHERE run_id IN (SELECT value FROM json_each(?)) "
                "AND artifact IS NOT NULL AND COALESCE(action, '') != 'export' "
                "AND status NOT IN ('no_change','failed')", (json.dumps(runs),)):
            data = json.loads(report or "{}")
            geometry = data.get("geometry") or {}
            tier = data.get("tier", geometry.get("tier", 0)) or 0
            self_intersections = geometry.get("self_intersections", 0) or 0
            open_edges = geometry.get("open_edges", 0) or 0
            reversed_edges = geometry.get("reversed_edges", 0) or 0
            nonmanifold_edges = geometry.get("nonmanifold_edges", 0) or 0
            nonmanifold_vertices = geometry.get("nonmanifold_vertices", 0) or 0
            degenerate = geometry.get("degenerate_faces", 0) or 0
            duplicate = geometry.get("duplicate_faces", 0) or 0
            finishable = (not (open_edges or reversed_edges or nonmanifold_edges
                               or nonmanifold_vertices or degenerate or duplicate)
                          and bool(self_intersections))
            key = (-tier, 0 if finishable else 1, self_intersections, nonmanifold_edges,
                   nonmanifold_vertices, open_edges, reversed_edges, degenerate + duplicate)
            if crossings_first:
                key = (key[0], self_intersections, key[1], *key[3:])
            ranked.append((key, node_id, artifact, run_id))
        return [(node_id, artifact, run_id) for _, node_id, artifact, run_id in sorted(ranked)]

    def lineage(self, run_id: str) -> list[str]:
        return [row[0] for row in self.db.execute(
            "WITH RECURSIVE lineage(id) AS (VALUES (?) UNION SELECT r.source_run FROM runs r "
            "JOIN lineage l ON r.id=l.id WHERE r.source_run IS NOT NULL) SELECT id FROM lineage",
            (run_id,),
        )]

    def original_artifact(self, run_id: str) -> str:
        row = self.db.execute("SELECT original_artifact FROM runs WHERE id=?", (run_id,)).fetchone()
        if row and row[0]:
            return row[0]
        oldest = self.lineage(run_id)[-1]
        row = self.db.execute(
            "SELECT artifact FROM nodes WHERE run_id=? AND parent IS NULL AND action IS NULL "
            "AND artifact IS NOT NULL ORDER BY id LIMIT 1", (oldest,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Original input snapshot is unavailable for run {run_id}")
        return row[0]

    def trace_for(self, run_id: str, node_id: int) -> list[dict]:
        """Follow parent nodes and continuation links without dropping earlier tool steps."""
        steps = []
        while node_id is not None:
            row = self.db.execute(
                "SELECT n.parent,n.action,n.report,r.source_run,r.source_node FROM nodes n "
                "LEFT JOIN runs r ON r.id=n.run_id WHERE n.run_id=? AND n.id=?", (run_id, node_id),
            ).fetchone()
            if row is None:
                break
            parent, action, payload, source_run, source_node = row
            report = json.loads(payload or "{}")
            if action is not None:
                step = report.get("trace_step", {"name": action, "version": report.get("tool_version")})
                if action.startswith("ext_") and "extension" not in step and parent is not None:
                    event = self.db.execute(
                        "SELECT report FROM agent_events WHERE run_id=? AND node_id=? "
                        "AND stage='extension_registered' AND json_extract(report,'$.action')=? "
                        "AND json_extract(report,'$.version')=? ORDER BY id DESC LIMIT 1",
                        (run_id, parent, action, step["version"]),
                    ).fetchone()
                    if event:
                        payload = json.loads(event[0])
                        step["extension"] = {key: payload[key] for key in ("steps", "program", "source_tool")
                                             if key in payload}
                steps.append(step)
            if parent is None and action is None:
                source_run, source_node = report.get("restored_from", (source_run, source_node))
                run_id, parent = source_run, source_node
            node_id = parent
        return list(reversed(steps))

    def finish_run(self, run: str, status: str, winner: int | None, candidate: CaseCandidate | None = None):
        with self.db:
            # Acquire the writer lock before looking for a representative so workers cannot admit the same case.
            self.db.execute('UPDATE runs SET status=?, winner=? WHERE id=?', (status, winner, run))
            if status != 'accepted' or candidate is None:
                return None
            decision = self._admit_case(run, candidate)
            self._insert_event(run, winner, 'case_admission', decision)
            return decision

    def _admit_case(self, run: str, candidate: CaseCandidate) -> dict:
        vector = fingerprint(candidate.root)
        signature = case_profile(candidate.analysis)
        trajectory = json.dumps(candidate.trace, sort_keys=True, separators=(',', ':'))
        defect_filter = ' AND '.join(f'{column} = ?' for column in DEFECT_COLUMNS)
        rows = self.db.execute(
            'SELECT c.run_id,c.vector,c.trace,p.signature, '
            'CASE WHEN p.run_id IS NULL THEN (SELECT a.report FROM nodes n JOIN analyses a ON a.node_id=n.id '
            'WHERE n.run_id=c.run_id AND n.parent IS NULL ORDER BY n.id LIMIT 1) END '
            'FROM cases c LEFT JOIN case_profiles p ON p.run_id=c.run_id '
            f'WHERE c.validator=? AND c.tier>=? AND {defect_filter} '
            'AND (p.run_id IS NULL OR (p.signature=? AND p.trajectory=?))',
            (VALIDATOR, candidate.tier, *(int(value > 0) for value in vector[:len(DEFECT_COLUMNS)]),
             signature, trajectory),
        )
        best = None
        for other, stored, trace, profile, legacy_analysis in rows:
            score = float(np.clip(np.asarray(json.loads(stored)) @ vector, -1, 1))
            if score < CASE_SIMILARITY:
                continue
            if profile is None and (legacy_analysis is None or case_profile(json.loads(legacy_analysis)) != signature
                                    or json.loads(trace) != candidate.trace):
                continue
            if best is None or (-score, other) < best:
                best = (-score, other)
        if best is not None:
            return {'status': 'similar_case_skipped', 'representative_run_id': best[1], 'similarity': -best[0]}
        self.db.execute('INSERT INTO cases VALUES (?,?,?,?,?)',
                        (run, candidate.tier, json.dumps(vector.tolist()), json.dumps(candidate.trace), VALIDATOR))
        self.db.execute('INSERT INTO case_profiles VALUES (?,?,?,?)',
                        (run, signature, trajectory, diagnosis_text(candidate.root.report(), candidate.analysis)))
        return {'status': 'new_case_saved'}

    def retrieve(self, root, tier, versions, *, semantic: BgeM3 | None = None, analysis=None,
                 compatible_extension=None, portable: bool = True) -> list:
        """Rank accepted cases for this defect profile.

        ``portable=True`` returns only cases whose steps can be replayed as-is:
        versions must match (or be a compatible released extension) and no step may
        be bound to its original snapshot.  ``portable=False`` returns matching cases
        for advisory hints: the caller marks non-portable steps explicitly, and the
        Planner still has to propose and validate anything it reuses.
        """
        vector = fingerprint(root)
        candidates = []
        defect_filter = ' AND '.join(f'{column} = ?' for column in DEFECT_COLUMNS)
        for run, stored, trace in self.db.execute(
            f"SELECT run_id, vector, trace FROM cases WHERE tier>=? AND validator=? AND {defect_filter}",
            (tier, VALIDATOR, *(int(value > 0) for value in vector[:len(DEFECT_COLUMNS)])),
        ):
            actions = json.loads(trace)
            if not actions or (portable and any(
                action.get("snapshot_scoped") or (
                    versions.get(action["name"]) != action["version"]
                    and not (compatible_extension and compatible_extension(action))
                )
                for action in actions
            )):
                continue
            previous = np.array(json.loads(stored))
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
        ids = [run for _, run, _ in shortlist]
        for run, embedding in self.db.execute(
            'SELECT run_id,embedding FROM case_embeddings WHERE model_id=? AND run_id IN (SELECT value FROM json_each(?))',
            (semantic.model_id, json.dumps(ids)),
        ):
            if len(embedding) == DIMENSION * 4:
                stored_vector = np.frombuffer(embedding, dtype='<f4')
                if np.isfinite(stored_vector).all():
                    vectors[run] = stored_vector
        missing_ids = [run for run in ids if run not in vectors]
        missing = [(run, summary or diagnosis_text(json.loads(report).get('geometry', {}),
                                                   json.loads(analysis) if analysis else None))
                   for run, report, analysis, summary in self.db.execute(
                       'SELECT n.run_id,n.report,a.report,p.summary FROM nodes n '
                       'LEFT JOIN analyses a ON a.node_id=n.id LEFT JOIN case_profiles p ON p.run_id=n.run_id '
                       'WHERE n.id IN (SELECT (SELECT min(id) FROM nodes WHERE run_id=j.value AND parent IS NULL) '
                       'FROM json_each(?) j)', (json.dumps(missing_ids),))]
        if missing:
            new_vectors = semantic.encode([text for _, text in missing])
            if new_vectors is None:
                return candidates[:3]
            records = [(run, text, vector) for (run, text), vector in zip(missing, new_vectors, strict=True)]
            self.save_embeddings(semantic, records)
            for run, _, vector in records:
                vectors[run] = vector
        weight = semantic.config.semantic_weight
        semantic_scores = dict(zip(vectors, np.clip(np.stack(list(vectors.values())) @ query[0], -1, 1), strict=False)) if vectors else {}
        ranked = []
        scores = {}
        for geometry_score, run, actions in shortlist:
            score = geometry_score
            dense_score = None
            if run in semantic_scores:
                dense_score = float(semantic_scores[run])
                score = (1 - weight) * geometry_score + weight * dense_score
                semantic.reranked += 1
            ranked.append((score, run, actions))
            scores[run] = {"run_id": run, "geometry_score": geometry_score,
                           "semantic_score": dense_score, "combined_score": score}
        best = sorted(ranked, key=lambda case: (-case[0], case[1]))[:3]
        semantic.matches = [scores[run] for _, run, _ in best]
        return best

    def save_embedding(self, run, semantic: BgeM3, text: str, vector: np.ndarray):
        self.save_embeddings(semantic, [(run, text, vector)])

    def save_embeddings(self, semantic: BgeM3, records: list[tuple[str, str, np.ndarray]]):
        with self.db:
            cursor = self.db.executemany(
                "INSERT INTO case_embeddings SELECT ?,?,?,? WHERE EXISTS (SELECT 1 FROM cases WHERE run_id=?) "
                "ON CONFLICT(run_id,model_id) DO UPDATE SET summary=excluded.summary,embedding=excluded.embedding",
                ((run, semantic.model_id, text, vector.astype('<f4', copy=False).tobytes(), run)
                 for run, text, vector in records),
            )
        semantic.indexed += cursor.rowcount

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

    def plan(self, run, node, source, actions, reason, *, planner_event=None):
        with self.db:
            self.db.execute(
                "INSERT INTO plans (run_id,node_id,planner,actions,reason) VALUES (?,?,?,?,?)",
                (run, node, source, json.dumps(actions), reason),
            )
            if planner_event is not None:
                self._insert_event(run, node, 'planner', planner_event)

    def analysis(self, run, node, report):
        with self.db:
            self.db.execute(
                "INSERT INTO analyses (node_id,run_id,report) VALUES (?,?,?) "
                "ON CONFLICT(node_id) DO UPDATE SET report=excluded.report "
                "WHERE analyses.report <> excluded.report",
                (node, run, json.dumps(report)),
            )

    def agent_event(self, run, node, stage, report):
        with self.db:
            self._insert_event(run, node, stage, report)

    def _insert_event(self, run, node, stage, report):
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
        if 'model_usage' not in summary:
            usage = self.db.execute("SELECT report FROM run_model_usage WHERE run_id=?", (run_id,)).fetchone()
            if usage is not None:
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
