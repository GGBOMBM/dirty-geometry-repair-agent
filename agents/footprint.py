"""Agent entry point from OSM to an accepted 2D footprint artifact."""

from agents.repair_loop import RepairAgent, RepairState, build_repair_loop
from tools.footprint import FootprintTools
from tools.planning import RepairPlanner
from tools.retrieval import CaseRetriever


def build_footprint_agent(
    tools: FootprintTools, retriever: CaseRetriever, planner: RepairPlanner, max_attempts: int = 2
) -> RepairAgent:
    repair = build_repair_loop(tools, retriever, planner, "footprint", max_attempts)

    def run(osm: str) -> RepairState:
        return repair(tools.extract_footprints(osm))

    return run
