"""Read-only snapshot evidence tools for the LangGraph planner."""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode

from geometry.fidelity import source_transform
from geometry.localize import describe_intersection_pair, localize
from geometry.mesh import Mesh
from geometry.neighborhood import neighborhood, zone_neighborhood

from .planner import MAX_INSPECTED_REGIONS


@tool(response_format='content_and_artifact')
def inspect_regions(kind: str | None, region_ids: list[str], offset: int, face_ids: list[int], edge: list[int],
                    zone_id: str | None, rings: int, analysis: Annotated[dict, InjectedState('analysis')],
                    mesh: Annotated[Mesh | None, InjectedState('mesh')],
                    pairs: Annotated[list, InjectedState('pairs')]):
    """Return the requested regions of the current snapshot (at most eight)."""
    if face_ids or edge or zone_id:
        try:
            if mesh is None:
                raise ValueError("Snapshot geometry is unavailable")
            zone = next((item for item in analysis.get("intersection_zones", ()) if item["zone_id"] == zone_id), None)
            if zone_id and zone is None:
                raise ValueError("Intersection zone is unavailable on this snapshot")
            patch = (zone_neighborhood(mesh, zone, rings) if zone is not None
                     else neighborhood(mesh, pairs, face_ids, edge, rings))
            if related := patch["sampled_intersections"][:MAX_INSPECTED_REGIONS]:
                normalize = source_transform(mesh)
                normalized = normalize(mesh.points)
                patch["pair_evidence"] = [
                    describe_intersection_pair(mesh, normalized, normalize, first, second)
                    for first, second in related
                ]
        except ValueError as exc:
            return str(exc), {"tool": "inspect_regions", "error": str(exc)}
        return "Observed local neighborhood", {"tool": "inspect_regions", "neighborhood": patch}
    if mesh is not None:
        page = localize(mesh, pairs, analysis["total_intersections"], kind_filter=kind,
                        region_ids=tuple(region_ids), offset=offset, limit=MAX_INSPECTED_REGIONS)
        selected, count = page["regions"], page["matched_regions"]
    else:
        matches = [region for region in analysis['regions'] if (kind is None or region['kind'] == kind)
                   and (not region_ids or region['region_id'] in region_ids)]
        selected, count = matches[offset:offset + MAX_INSPECTED_REGIONS], len(matches)
    next_offset = offset + len(selected)
    observation = {'tool': 'inspect_regions', 'kind': kind, 'requested_ids': region_ids,
                   'matching_regions': count, 'regions': selected, 'offset': offset,
                   'next_offset': next_offset if next_offset < count else None}
    return f'{count} matching regions', observation


class ObservationState(TypedDict):
    messages: list
    analysis: dict
    mesh: Mesh | None
    pairs: list


graph = StateGraph(ObservationState)
graph.add_node('inspect', ToolNode([inspect_regions], handle_tool_errors=False))
graph.add_edge(START, 'inspect')
graph.add_edge('inspect', END)
observation_tools = graph.compile()


async def inspect_snapshot(request, analysis, mesh=None, pairs=()):
    call = AIMessage(content='', tool_calls=[{'name': inspect_regions.name, 'id': 'inspect_snapshot',
                                             'args': request.model_dump()}])
    result = await observation_tools.ainvoke({'messages': [call], 'analysis': analysis,
                                             'mesh': mesh, 'pairs': list(pairs)})
    return result['messages'][0].artifact
