"""Read-only snapshot evidence tools for the LangGraph planner."""

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode

from .planner import MAX_INSPECTED_REGIONS


@tool(response_format='content_and_artifact')
def inspect_regions(kind: str | None, region_ids: list[str], analysis: Annotated[dict, InjectedState('analysis')]):
    """Return the requested regions of the current snapshot (at most eight)."""
    selected = [region for region in analysis['regions'] if (kind is None or region['kind'] == kind)
                and (not region_ids or region['region_id'] in region_ids)]
    observation = {'tool': 'inspect_regions', 'kind': kind, 'requested_ids': region_ids,
                   'matching_regions': len(selected), 'regions': selected[:MAX_INSPECTED_REGIONS]}
    return f'{len(selected)} matching regions', observation


class ObservationState(TypedDict):
    messages: list
    analysis: dict


graph = StateGraph(ObservationState)
graph.add_node('inspect', ToolNode([inspect_regions], handle_tool_errors=False))
graph.add_edge(START, 'inspect')
graph.add_edge('inspect', END)
observation_tools = graph.compile()


async def inspect_snapshot(request, analysis):
    call = AIMessage(content='', tool_calls=[{'name': inspect_regions.name, 'id': 'inspect_snapshot',
                                             'args': request.model_dump()}])
    result = await observation_tools.ainvoke({'messages': [call], 'analysis': analysis})
    return result['messages'][0].artifact
