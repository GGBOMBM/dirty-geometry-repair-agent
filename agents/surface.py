"""Agent entry point for the mesh produced by Manifold union."""

from agents.repair_loop import RepairAgent, RepairState, build_repair_loop
from tools.occ import OccFallback
from tools.planning import RepairPlanner
from tools.retrieval import CaseRetriever
from tools.surface import SurfaceTools


def build_surface_agent(
    tools: SurfaceTools,
    retriever: CaseRetriever,
    planner: RepairPlanner,
    max_attempts: int = 2,
    *,
    occ: OccFallback | None = None,
) -> RepairAgent:
    primary = build_repair_loop(tools, retriever, planner, "surface", max_attempts)

    def run(mesh: str) -> RepairState:
        result = primary(mesh)
        last_check = result["checks"][-1]
        if occ is None or last_check["accepted"]:
            return result
        candidate = occ.repair_surface(result["candidate"], last_check)
        if candidate is None:
            return result
        check = tools.validate(result["original"], candidate)
        return {**result, "candidate": candidate, "checks": [*result["checks"], check]}

    return run
