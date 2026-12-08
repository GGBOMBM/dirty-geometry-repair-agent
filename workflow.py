"""Compose the two agents with reconstruction and Manifold union."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents.repair_loop import RepairAgent
from tools.dem import DemSource, TerrainBuilder
from tools.footprint import BuildingBuilder
from tools.geometry import Check
from tools.manifold import ManifoldUnion
from tools.retrieval import Stage


class State(TypedDict, total=False):
    osm: str
    footprint: str
    building: str
    dem: str
    terrain: str
    merged: str
    surface: str
    checks: list[Check]
    status: str
    failed_stage: Stage


def build_workflow(
    *,
    footprint_agent: RepairAgent,
    surface_agent: RepairAgent,
    buildings: BuildingBuilder,
    dem_source: DemSource,
    terrain: TerrainBuilder,
    manifold: ManifoldUnion,
):
    def run_agent(agent: RepairAgent, stage: Stage, artifact: str):
        result = agent(artifact)
        checks = result["checks"]
        if not checks[-1]["accepted"]:
            return {"status": "needs_review", "failed_stage": stage, "checks": checks}
        return {stage: result["candidate"], "checks": checks, "status": "accepted"}

    def footprint(state: State):
        return run_agent(footprint_agent, "footprint", state["osm"])

    def reconstruct(state: State):
        dem = dem_source.resolve_dem(state["osm"])
        return {
            "building": buildings.build_buildings(state["footprint"]),
            "dem": dem,
            "terrain": terrain.build_terrain(state["osm"], dem),
        }

    def union(state: State):
        return {"merged": manifold.align_and_union(state["building"], state["terrain"])}

    def surface(state: State):
        result = run_agent(surface_agent, "surface", state["merged"])
        return {**result, "checks": [*state["checks"], *result["checks"]]}

    graph = StateGraph(State)
    graph.add_node("footprint_agent", footprint)
    graph.add_node("reconstruct", reconstruct)
    graph.add_node("union", union)
    graph.add_node("surface_agent", surface)
    graph.add_edge(START, "footprint_agent")
    graph.add_conditional_edges(
        "footprint_agent",
        lambda state: "reconstruct" if state["status"] == "accepted" else END,
        ["reconstruct", END],
    )
    graph.add_edge("reconstruct", "union")
    graph.add_edge("union", "surface_agent")
    graph.add_edge("surface_agent", END)
    return graph.compile()
