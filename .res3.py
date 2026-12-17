import json, sqlite3, subprocess, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
store = Path("logs/bench-clean20-20261218/clean20-store-3")
db = sqlite3.connect(store / "repair.sqlite3")
run_id = db.execute("SELECT run_id FROM nodes GROUP BY run_id ORDER BY MAX(id) DESC LIMIT 1").fetchone()[0]
print("resume run", run_id[:8], "from store", store)
with sqlite3.connect(store / "repair.sqlite3") as conn:
    for t in ("cases", "case_profiles", "case_embeddings"):
        conn.execute("DELETE FROM " + t)
    conn.commit()
out = Path("logs/resume-clean20-39370b-20261218"); out.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, "-m", "mesh_repair", "--resume", run_id, "--store", str(store),
       "--out", str(out / "repaired.obj"), "--target", "2",
       "--config", ".mesh-repair/source-runtime/bench-clean20-20261218.toml",
       "--budget", "16", "--log-dir", str(out), "--timeout", "600", "--rounds", "1"]
t0 = time.time(); p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
(out / "resume.log").write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr, encoding="utf-8")
try:
    r = json.loads(p.stdout[p.stdout.find("{"):])
    print("RESULT", r.get("status"), "tier", r.get("achieved_tier"), "tools", r.get("tool_calls"), "calls", r.get("model_calls"), "tokens", (r.get("model_usage") or {}).get("total_tokens"), "secs", round(time.time()-t0,1), "| diag", {k: (r.get("diagnostics") or {}).get(k) for k in ("open_edges","nonmanifold_vertices","reversed_edges","self_intersections")})
except Exception as exc:
    print("parse failed", p.returncode, p.stderr[-200:])
