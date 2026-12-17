"""Deterministic kernel benchmark over the synthetic defect corpus (no model calls).

Usage::

    python -m benchmarks.kernel_suite [--out kernel-report.json]

For every synthetic defect family and every built-in pure-Python operator, record the
measured defect counts before and after the operator.  The benchmark is deliberately
model-free and fast, so it can run on every kernel change like a unit-test matrix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geometry.mesh import inspect
from geometry.synthetic import DEFECT_FAMILIES, build_family
from mcp_servers.tools import (
    TOOLS,
    align_t_junction_seams,
    cleanup,
    fill_small_holes,
    manifold_merge,
    orient,
    orient_components,
    orient_min_conflict,
    remove_flaps,
)

OPERATORS = {
    "cleanup": cleanup,
    "orient": orient,
    "orient_components": orient_components,
    "orient_min_conflict": orient_min_conflict,
    "fill_small_holes": fill_small_holes,
    "remove_flaps": remove_flaps,
    "align_t_junction_seams": align_t_junction_seams,
    "manifold_merge": manifold_merge,
}


def counts(mesh) -> dict:
    report = inspect(mesh).report()
    return {name: report[name] for name in ("open_edges", "reversed_edges", "nonmanifold_edges",
                                             "nonmanifold_vertices", "degenerate_faces",
                                             "duplicate_faces", "self_intersections", "tier")}


def run_suite() -> dict:
    results = {}
    for family in DEFECT_FAMILIES:
        mesh = build_family(family)
        before = counts(mesh)
        outcomes = {}
        for name, operator in OPERATORS.items():
            try:
                after = counts(operator(mesh))
                outcomes[name] = {"status": "ok", "after": after}
            except Exception as exc:  # an operator refusing an input is a normal result
                outcomes[name] = {"status": "rejected", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        results[family] = {"before": before, "operators": outcomes}
    return {"families": results,
            "registered_tools": sorted(TOOLS)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the synthetic kernel benchmark")
    parser.add_argument("--out", default=None, help="Write the JSON report to this path")
    args = parser.parse_args(argv)
    report = run_suite()
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    accepted = sum(1 for family in report["families"].values()
                   for outcome in family["operators"].values() if outcome.get("status") == "ok")
    total = sum(len(family["operators"]) for family in report["families"].values())
    print(f"synthetic families={len(report['families'])} operator runs={accepted}/{total} completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
