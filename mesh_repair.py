import argparse
import asyncio
import json
import math
import os
import sqlite3
import sys
import tempfile
import tomllib
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import meshio

from agents.executor import ChatExecutor
from agents.extensions import MAX_PROPOSALS
from agents.planner import ChatPlanner, PlannerConfig
from agents.workflow import RepairRun
from geometry.fidelity import DEFAULT_TOLERANCE
from geometry.mesh import read_mesh
from mcp_servers.native_backend import DEFAULT_NATIVE_DIR
from mcp_servers.source_tools import SourceSandbox
from storage import DEFAULT_LOG_DIR
from storage.embedding import BgeM3, RagConfig, weights_missing
from storage.journal import Journal
from storage.snapshots import Snapshots


def publish(mesh, output, engine, limit=None):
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
        # The tier judges topology only; refuse to publish a surface that no longer
        # describes the input, which a rebuild-style repair could otherwise satisfy.
        fidelity = engine.fidelity(artifact)
        if not engine.within_fidelity(artifact, limit):
            raise ValueError(
                f"Exported mesh drifted from the input surface by {fidelity['agreement_max']:.3g} "
                f"of the bounding-box diagonal (limit {limit:g}): {fidelity}")
        # Publish the complete file atomically and fail if the destination already exists.
        os.link(temporary, output)
        return artifact, {**diagnostics.report(), "tier": tier, "tetgen": tetgen, "fidelity": fidelity}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Repair a surface mesh with tier 2 or tier 3 acceptance.")
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", type=int, choices=(2, 3), default=2)
    parser.add_argument("--store", type=Path, help="Use a dedicated directory for SQLite and snapshots.")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR,
                        help="Directory for run JSON and the default SQLite database.")
    parser.add_argument("--config", type=Path, help="Planner TOML file. Defaults to config.local.toml if present.")
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--economy", action="store_true", help="Try bounded geometry rules before calling models.")
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--tetgen", default="tetgen")
    parser.add_argument("--native-dir", type=Path, default=DEFAULT_NATIVE_DIR)
    parser.add_argument("--native-wsl", help="WSL distribution for Linux native tools on Windows.")
    parser.add_argument("--from-node", type=int, help="Start a linked run from a saved snapshot node.")
    parser.add_argument("--resume", metavar="RUN_ID",
                        help="Continue a stopped run from its best saved snapshot.")
    parser.add_argument("--rounds", type=int, help="Maximum linked repair runs, including the first.")
    parser.add_argument("--continue-token-limit", type=int,
                        help="Stop starting new rounds when this many reported tokens have been spent.")
    parser.add_argument("--frontier-order", choices=("standard", "open-edges"), default="standard",
                        help="Order of candidate exploration. Acceptance and best snapshot ranking are unchanged.")
    parser.add_argument("--require-source-tools", action="store_true",
                        help="Stop before making model requests if the configured source sandbox is unavailable.")
    args = parser.parse_args(argv)
    if sum(value is not None for value in (args.input, args.from_node, args.resume)) != 1:
        parser.error("Supply exactly one of a mesh input, --from-node or --resume.")
    if args.budget < 1 or not 0 < args.timeout < float("inf"):
        parser.error("--budget and --timeout must be positive and finite.")
    if args.out.suffix.lower() not in {".obj", ".stl", ".ply", ".off", ".vtk", ".vtu", ".msh"}:
        parser.error("--out must use OBJ, STL, PLY, OFF, VTK, VTU, or MSH.")
    if args.out.exists():
        parser.error("Output already exists. Choose a new path.")
    config_path = args.config or Path("config.local.toml")
    try:
        if args.config or config_path.is_file():
            with config_path.open("rb") as file:
                settings = tomllib.load(file)
        else:
            settings = {}
        config = PlannerConfig.from_config(settings, "repair_agent")
        executor_config = PlannerConfig.from_config(settings, "execution_agent")
        if executor_config and config is None:
            raise ValueError("[execution_agent] requires a configured [repair_agent]")
        rag_config = RagConfig.from_section(settings.get("rag", {}), config_path)
        policy = settings.get('repair_policy', {})
        if not isinstance(policy, dict) or type(policy.get('economy', False)) is not bool:
            raise ValueError('[repair_policy].economy must be a boolean')
        max_deviation = policy.get('max_deviation', DEFAULT_TOLERANCE)
        if (type(max_deviation) not in (int, float) or not math.isfinite(max_deviation)
                or max_deviation < 0):
            raise ValueError('[repair_policy].max_deviation must be a nonnegative number')
        extension_budget = policy.get("extension_budget", MAX_PROPOSALS)
        if type(extension_budget) is not int or extension_budget < 0:
            raise ValueError("[repair_policy].extension_budget must be a nonnegative integer")
        rounds = args.rounds if args.rounds is not None else policy.get("continue_rounds", 1)
        if type(rounds) is not int or rounds < 1:
            raise ValueError("continue_rounds must be a positive integer")
        token_limit = args.continue_token_limit
        if token_limit is not None and token_limit < 1:
            raise ValueError("--continue-token-limit must be positive")
        executor_assess = policy.get("executor_assess", True)
        if type(executor_assess) is not bool:
            raise ValueError("[repair_policy].executor_assess must be a boolean")
        visual_review = policy.get("visual_review", False)
        if type(visual_review) is not bool:
            raise ValueError("[repair_policy].visual_review must be a boolean")
        source_config = settings.get('source_tools', {})
        if not isinstance(source_config, dict) or not isinstance(source_config.get('image', ''), str):
            raise ValueError('[source_tools].image must be a string')
        source_image = source_config.get('image', '').strip()
    except (OSError, ValueError) as exc:
        parser.error(f"Invalid planner configuration: {exc}")
    source_sandbox, source_warning = None, None
    if source_image:
        try:
            source_sandbox = SourceSandbox.discover(source_image)
        except (RuntimeError, ValueError) as exc:
            source_warning = str(exc)
    if args.require_source_tools and source_sandbox is None:
        parser.error(source_warning or "Configure [source_tools].image to require source tools")
    store = (args.store or Path('.mesh-repair')).resolve()
    logs = args.log_dir.resolve()
    logs.mkdir(parents=True, exist_ok=True)
    database = (store if args.store is not None else logs) / 'repair.sqlite3'
    snapshots = Snapshots(store / "objects")

    def run_round(journal, resume_id):
        db = journal.db
        engine = RepairRun(journal, snapshots, args.target, args.budget, args.timeout, args.tetgen,
                           model_planner=ChatPlanner(config) if config else None,
                           model_executor=ChatExecutor(executor_config) if executor_config else None,
                           native_dir=args.native_dir, native_wsl=args.native_wsl,
                           semantic=BgeM3(rag_config) if rag_config else None,
                           economy=args.economy or policy.get('economy', False),
                           max_deviation=float(max_deviation), source_sandbox=source_sandbox,
                           extension_budget=extension_budget, frontier_order=args.frontier_order,
                           executor_assess=executor_assess)
        started = perf_counter()
        log_path = logs / 'runs' / f'{engine.id}.json'
        worker_log = logs / 'workers' / f'{engine.id}.stderr.log'
        engine.executor.worker_log = worker_log
        # A missing native backend silently removes four repair tools, so the run
        # report states it instead of leaving only an empty native_tools list.
        native_warnings = [] if engine.native_tools else [
            f"No native repair worker found in {engine.executor.native_dir}; "
            "repairs fall back to the built-in tools"
        ]
        # Retrieval falls back to geometry-only when the checkpoint is absent, which
        # used to be visible only on the first encode attempt. State it up front.
        rag_warning = weights_missing(rag_config.model_path) if rag_config else None
        startup_warnings = [warning for warning in [*native_warnings, rag_warning, source_warning] if warning]
        report = {"run_id": engine.id, "target": args.target,
                  "frontier_order": args.frontier_order,
                  "executor_assess": executor_assess,
                  "source": (f"resume:{resume_id}" if resume_id is not None else
                             f"node:{args.from_node}" if args.from_node is not None else str(args.input.resolve())),
                  "requested_output": str(args.out.resolve()),
                  "journal": str(database), "run_log": str(log_path),
                  "started_at": datetime.now(UTC).isoformat(),
                  "native_tools": sorted(engine.native_tools),
                  "native_tools_missing": not engine.native_tools,
                  "max_deviation": engine.max_deviation,
                  "source_tools": {
                      "status": "available" if source_sandbox else ("unavailable" if source_image else "disabled"),
                      "image_id": source_sandbox.image_id if source_sandbox else None,
                  },
                  "rag_model_path": str(rag_config.model_path) if rag_config else None,
                  "rag_weights_missing": rag_warning is not None,
                  "warnings": startup_warnings}
        try:
            origin, warnings = None, []
            if resume_id is not None:
                if db.execute("SELECT 1 FROM runs WHERE id=?", (resume_id,)).fetchone() is None:
                    raise ValueError(f"Unknown run {resume_id}")
                chosen = journal.best_node(resume_id, lambda artifact: (snapshots.root / f"{artifact}.npz").is_file())
                if chosen is None:
                    raise ValueError(f"Run {resume_id} has no recoverable snapshot")
                node_id, artifact = chosen
                origin = (resume_id, node_id)
                source = f"resume:{resume_id}"
                report["resumed_from"] = {"run_id": resume_id, "node_id": node_id}
            elif args.from_node is not None:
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
            winner, root_or_best = asyncio.run(engine.search(
                artifact, source, origin, restore_branches=resume_id is not None,
            ))
            report["warnings"] = [*startup_warnings, *warnings]
            if winner is None:
                _, tier, tetgen = engine.validate(root_or_best.artifact)
                engine.finish("needs_review")
                report.update(status="needs_review", best_node=root_or_best.id, achieved_tier=tier,
                              diagnostics=root_or_best.diagnostics.report(), tetgen=tetgen,
                              model_budget_exhausted=engine.budget_stop,
                              round_progress=(engine.start_priority is not None and
                                              engine.priority(root_or_best) < engine.start_priority)
                              or engine.intermediate_progress > 0)
            else:
                exported, validation = publish(snapshots.load(winner.artifact), args.out, engine,
                                               engine.fidelity_limit(winner))
                export_node = journal.node(engine.id, winner.id, exported, "export", "accepted",
                                           validation)
                if visual_review and engine.model_planner is not None:
                    try:
                        from geometry.render import render_views
                        before = render_views(snapshots.load(engine.root_artifact), logs / "visual",
                                              f"{engine.id}-before")
                        after = render_views(snapshots.load(exported), logs / "visual",
                                             f"{engine.id}-after")
                        review = engine.model_planner.review_images(
                            "Compare the before views with the after views: are the defects fixed on the "
                            "same object, without missing parts, folded surfaces, stray bridging bands or "
                            "closed designed openings such as windows?",
                            before + after,
                            context={"run_id": engine.id, "target": args.target,
                                     "views": ["before side", "before front", "before top",
                                               "after side", "after front", "after top"]})
                        report["visual_review"] = {"status": "reviewed", **review,
                                                   "images": [str(path) for path in before + after]}
                    except Exception as exc:
                        report["visual_review"] = {"status": "error",
                                                   "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                engine.finish("accepted", winner, root_or_best)
                report.update(status="accepted", output=str(args.out.resolve()), winner_node=winner.id,
                              export_node=export_node, achieved_tier=validation["tier"],
                              replayed_case=engine.replayed_case, validation=validation)
            exit_code = 0 if winner else 2
        except KeyboardInterrupt:
            engine.finish("interrupted")
            report.update(status="interrupted")
            exit_code = 130
        except Exception as exc:
            engine.finish("failed")
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            exit_code = 1
        report.update(tool_calls=len(engine.attempts), model_calls=engine.model_calls,
                      extension_proposals=engine.extension_proposals, extension_budget=extension_budget,
                      budget_grants={"planner": engine.planner_grants,
                                     "executor": engine.executor_grants},
                      planner_model_replies=engine.planner_replies,
                      executor_model_calls=engine.executor_model_calls,
                      executor_model_replies=engine.executor_replies,
                      planner_model=config.model if config else None,
                      executor_model=engine.model_executor.config.model if engine.model_executor else None,
                      agent_mode="dual_llm" if engine.dual_agents else "planner_llm" if config else "rules",
                      economy=engine.economy, economy_fallback=engine.economy_fallback,
                      case_admission=engine.case_admission,
                      original_artifact=engine.root_artifact,
                      model_usage=engine.usage.report(), worker_log=str(worker_log) if worker_log.is_file() else None,
                      elapsed_ms=round((perf_counter() - started) * 1000))
        report["rag"] = engine.semantic.report() if engine.semantic else {"status": "disabled"}
        try:
            journal.write_run_log(log_path, report)
        except OSError as exc:
            report.update(run_log=None, log_error=str(exc))
            exit_code = 1
        return report, exit_code

    with closing(sqlite3.connect(database, timeout=30)) as db:
        journal = Journal(db)
        resume_id = args.resume
        history = []
        tokens = unreported = 0
        continuation_stop = "round_limit"
        for _ in range(rounds):
            report, exit_code = run_round(journal, resume_id)
            usage = report["model_usage"]
            tokens += usage["total_tokens"]
            unreported += usage["unreported_calls"]
            history.append({key: report.get(key) for key in (
                "run_id", "run_log", "resumed_from", "status", "best_node", "winner_node",
                "achieved_tier", "model_calls", "executor_model_calls", "tool_calls",
                "extension_proposals", "model_budget_exhausted", "round_progress",
            )} | {"reported_tokens": usage["total_tokens"], "unreported_calls": usage["unreported_calls"]})
            if exit_code != 2:
                continuation_stop = report["status"]
                break
            if not report.get("model_budget_exhausted"):
                continuation_stop = "model_budget_available"
                break
            if not report.get("round_progress"):
                continuation_stop = "no_progress"
                break
            if token_limit is not None and (unreported or tokens >= token_limit):
                continuation_stop = "usage_unreported" if unreported else "token_limit"
                break
            resume_id = report["run_id"]
        if rounds > 1:
            report.update(rounds=history, continuation_stop=continuation_stop, round_totals={
                key: sum(item[key] for item in history)
                for key in ("model_calls", "executor_model_calls", "tool_calls", "extension_proposals")
            } | {"reported_tokens": tokens, "unreported_calls": unreported})
        print(json.dumps(report, ensure_ascii=False, indent=2),
              file=sys.stderr if exit_code in (1, 130) else sys.stdout)
        return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
