import json, sqlite3, subprocess, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
root = Path("logs/bench-clean20-20261218")
targets = {}
for mesh in ("39370", "42327"):
    for p in root.rglob("runs/*.json"):
        try: d = json.loads(p.read_text(encoding="utf-8"))
        except Exception: continue
        s = d.get("summary") or {}
        if mesh in str(s.get("source")):
            targets[mesh] = (s["run_id"], Path(s["journal"]))
            break
for mesh, (run_id, journal) in targets.items():
    print(mesh, run_id[:8], journal)
    backup = journal.with_name(journal.name + ".backup-before-resume")
    if not backup.exists():
        backup.write_bytes(journal.read_bytes())
    with sqlite3.connect(journal) as db:
        for table in ("cases", "case_profiles", "case_embeddings"):
            db.execute("DELETE FROM "+table)
        db.commit()
        print("  cleared cases; remaining:", db.execute("SELECT COUNT(*) FROM cases").fetchone()[0])
    out = Path(f"logs/resume-clean20-{mesh}-20261218")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "resume.log"
    command = [sys.executable, "-m", "mesh_repair", "--resume", run_id, "--store", str(journal.parent),
               "--out", str(out / "repaired.obj"), "--target", "2",
               "--config", ".mesh-repair/source-runtime/bench-clean20-20261218.toml",
               "--budget", "24", "--log-dir", str(out), "--timeout", "900", "--rounds", "1"]
    started = time.time()
    completed = subprocess.run(command, capture_output=True, text=True, timeout=2400)
    log.write_text(completed.stdout + "\n--- STDERR ---\n" + completed.stderr, encoding="utf-8")
    try:
        report = json.loads(completed.stdout[completed.stdout.find("{"):])
        print("  RESULT", mesh, report.get("status"), "tier", report.get("achieved_tier"), "tools", report.get("tool_calls"), "calls", report.get("model_calls"), "tokens", (report.get("model_usage") or {}).get("total_tokens"), "secs", round(time.time()-started, 1), "| best", report.get("diagnostics"))
    except Exception as exc:
        print("  could not parse result; exit", completed.returncode, "err tail", completed.stderr[-300:])
