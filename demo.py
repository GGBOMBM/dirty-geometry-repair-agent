"""Local adapters for exercising orchestration without geometry or network I/O."""

from agents.footprint import build_footprint_agent
from agents.surface import build_surface_agent
from tools.geometry import Check, Plan
from tools.retrieval import Stage
from workflow import build_workflow


class DemoRepair:
    def validate(self, original: str, candidate: str) -> Check:
        accepted = candidate.endswith(":repaired")
        return {"accepted": accepted, "issues": [] if accepted else ["demo_issue"]}

    def repair(self, artifact: str, plan: Plan) -> str:
        return f"{artifact}:repaired"


class DemoSurfaceTools(DemoRepair):
    pass


class DemoFootprintTools(DemoRepair):
    def extract_footprints(self, osm: str) -> str:
        return f"{osm}:footprints"


class DemoDemSource:
    def resolve_dem(self, osm: str) -> str:
        return f"{osm}:dem"


class DemoBuildingBuilder:
    def build_buildings(self, footprints: str) -> str:
        return "demo:building"


class DemoTerrainBuilder:
    def build_terrain(self, osm: str, dem: str) -> str:
        return "demo:terrain"


class DemoManifoldUnion:
    def align_and_union(self, building: str, terrain: str) -> str:
        return "demo:merged"


class DemoRetriever:
    def retrieve(self, stage: Stage, check: Check) -> list[str]:
        return [f"{stage}:demo_case"]


class DemoPlanner:
    def plan(self, stage: Stage, check: Check, cases: list[str]) -> Plan:
        return {"tool": "demo", "parameters": {}}


def build_demo():
    retriever = DemoRetriever()
    planner = DemoPlanner()
    return build_workflow(
        footprint_agent=build_footprint_agent(DemoFootprintTools(), retriever, planner),
        surface_agent=build_surface_agent(DemoSurfaceTools(), retriever, planner),
        buildings=DemoBuildingBuilder(),
        dem_source=DemoDemSource(),
        terrain=DemoTerrainBuilder(),
        manifold=DemoManifoldUnion(),
    )
