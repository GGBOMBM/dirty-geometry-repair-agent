"""Reproducible batch runs of the repair CLI.

The Thingi10K experiments used sharded driver/runner scripts that lived under the
ignored ``logs/`` directory. This is the tracked version: one command runs a fixed
list of meshes, one subprocess per mesh, append-only JSONL results, and a summary
that can be quoted next to the result table.

Usage::

    python -m benchmarks.run --picks benchmarks/thingi10k/picks.txt \\
        --meshes <dir with 68250.stl, ...> --config config.local.toml \\
        --out benchmarks/out/thingi10k --tag fixed --budget 24 --shards 5

A pick is either a mesh path or a file id resolved against ``--meshes``. When
``--shards`` is greater than one the parent spawns identical child processes, each
with its own snapshot store and audit database, and waits for them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

SUFFIXES = (".stl", ".obj", ".ply", ".off")


def read_picks(path: Path) -> list[str]:
    picks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            picks.append(line)
    return picks


def resolve_pick(spec: str, meshes: Path | None) -> Path:
    path = Path(spec)
    if path.is_file():
        return path
    if meshes is not None:
        for suffix in SUFFIXES:
            candidate = meshes / f"{spec}{suffix}"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Cannot resolve mesh {spec!r}; pass --meshes or full paths")


def results_path(out: Path, shard: int | None, tag: str) -> Path:
    prefix = f"{tag}-" if tag else ""
    name = f"results-{shard}.jsonl" if shard is not None else "results.jsonl"
    return out / (prefix + name)


def load_done(path: Path) -> set[int]:
    done = set()
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["index"])
            except (ValueError, KeyError):
                continue
    return done


def extract_report(stdout: str, stderr: str) -> dict | None:
    """The CLI prints its report to stderr when it exits non-zero."""
    for text in (stdout, stderr):
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                return value
        except (ValueError, TypeError):
            pass
    marker = '{\n  "run_id"'
    position = (stderr or "").find(marker)
    if position >= 0:
        try:
            return json.JSONDecoder().raw_decode(stderr[position:])[0]
        except ValueError:
            pass
    return None


def summarise(index, source, report, elapsed, code, stderr, config, budget) -> dict:
    usage = report.get("model_usage") or {}
    return {
        "index": index,
        "source": str(source),
        "status": report.get("status"),
        "tier": report.get("achieved_tier"),
        "tool_calls": report.get("tool_calls"),
        "model_calls": report.get("model_calls"),
        "planner_replies": report.get("planner_model_replies"),
        "executor_calls": report.get("executor_model_calls"),
        "executor_replies": report.get("executor_model_replies"),
        "extensions": report.get("extension_proposals"),
        "budget_grants": report.get("budget_grants"),
        "agent_mode": report.get("agent_mode"),
        "replayed_case": report.get("replayed_case"),
        "case_admission": (report.get("case_admission") or {}).get("status"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "calls": usage.get("calls"),
        "rag": (report.get("rag") or {}).get("status"),
        "config": str(config),
        "budget": budget,
        "elapsed_s": round(elapsed, 1),
        "exit": code,
        "error": (report.get("error") or "")[:300] or (stderr or "").strip()[-300:],
    }


def run_shard(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "repaired").mkdir(exist_ok=True)
    meshes = Path(args.meshes) if args.meshes else None
    picks = read_picks(Path(args.picks))
    sources = [resolve_pick(pick, meshes) for pick in picks]
    path = results_path(out, args.shard, args.tag)
    done = load_done(path)
    shard = args.shard or 0
    todo = [(index, source) for index, source in enumerate(sources)
            if index not in done and index % args.shards == shard % args.shards]
    if args.limit:
        todo = todo[:args.limit]
    prefix = f"{args.tag}-" if args.tag else ""
    store = out / f"{prefix}store-{shard}"
    logs = out / f"{prefix}runs-{shard}"
    tag = f"{args.tag or 'single'} shard {args.shard}" if args.shard is not None else (args.tag or "single")
    print(f"[{tag}] pending {len(todo)}", flush=True)
    with path.open("a", encoding="utf-8") as sink:
        for position, (index, source) in enumerate(todo, 1):
            repaired = out / "repaired" / f"{prefix}{index:03d}.obj"
            command = [sys.executable, "-m", "mesh_repair", str(source), "--out", str(repaired),
                       "--target", str(args.target), "--config", str(args.config),
                       "--budget", str(args.budget), "--log-dir", str(logs), "--store", str(store)]
            if args.economy:
                command.append("--economy")
            started = time.perf_counter()
            try:
                completed = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
                elapsed = time.perf_counter() - started
                report = extract_report(completed.stdout, completed.stderr)
                if report is None:
                    report = {"status": "unparseable", "error": (completed.stderr or "")[-300:]}
                record = summarise(index, source, report, elapsed, completed.returncode,
                                   completed.stderr, args.config, args.budget)
            except subprocess.TimeoutExpired:
                record = {"index": index, "source": str(source), "status": "timeout",
                          "config": str(args.config), "budget": args.budget,
                          "elapsed_s": round(time.perf_counter() - started, 1), "exit": None,
                          "error": f"runner timeout after {args.timeout}s"}
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[{tag} {position}/{len(todo)}] {record['status']:>11} tier={record.get('tier')} "
                  f"tools={record.get('tool_calls')} models={record.get('model_calls')} "
                  f"{record['elapsed_s']:5.1f}s", flush=True)


def summarise_outputs(out: Path, tag: str) -> dict:
    prefix = f"{tag}-" if tag else ""
    records = {}
    for path in sorted(out.glob(f"{prefix}results-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            records[record["index"]] = record
    statuses = Counter(record.get("status") for record in records.values())
    accepted = sorted(Path(record["source"]).stem for record in records.values()
                      if record.get("status") == "accepted")
    summary = {
        "run": len(records),
        "status": dict(statuses),
        "accepted": accepted,
        "tier_two_or_better": sum(1 for record in records.values()
                                  if (record.get("tier") or 0) >= 2),
        "input_tokens": sum(record.get("input_tokens") or 0 for record in records.values()),
        "output_tokens": sum(record.get("output_tokens") or 0 for record in records.values()),
        "model_requests": sum(record.get("calls") or 0 for record in records.values()),
        "elapsed_s": round(sum(record.get("elapsed_s") or 0 for record in records.values()), 1),
    }
    (out / f"{prefix}summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False),
                                               encoding="utf-8")
    return summary


def spawn_shards(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.tag}-" if args.tag else ""
    processes = []
    for shard in range(args.shards):
        log_path = out / f"{prefix}shard-{shard}.log"
        log = log_path.open("w", encoding="utf-8")
        command = [sys.executable, "-m", "benchmarks.run", "--picks", args.picks,
                   "--config", args.config, "--out", args.out, "--tag", args.tag,
                   "--budget", str(args.budget), "--target", str(args.target),
                   "--timeout", str(args.timeout), "--shards", str(args.shards),
                   "--shard", str(shard)]
        if args.limit:
            command += ["--limit", str(args.limit)]
        if args.economy:
            command.append("--economy")
        if args.meshes:
            command += ["--meshes", args.meshes]
        processes.append((shard, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)))
    total = len(read_picks(Path(args.picks)))
    started = time.perf_counter()
    while any(process.poll() is None for _, process in processes):
        time.sleep(30)
        done = sum(len(load_done(path)) for path in out.glob(f"{prefix}results-*.jsonl"))
        print(f"  {done}/{total}  {(time.perf_counter() - started) / 60:.1f} min", flush=True)
    print("exit codes:", [process.returncode for _, process in processes], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--picks", required=True, help="file with mesh paths or ids, one per line")
    parser.add_argument("--meshes", help="directory used to resolve pick ids")
    parser.add_argument("--config", default="config.local.toml")
    parser.add_argument("--out", required=True, help="directory for results, stores and logs")
    parser.add_argument("--tag", default="")
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--target", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=900, help="seconds per mesh")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--economy", action="store_true")
    args = parser.parse_args()
    if args.shards > 1 and args.shard is None:
        spawn_shards(args)
        summary = summarise_outputs(Path(args.out), args.tag)
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    run_shard(args)


if __name__ == "__main__":
    main()
