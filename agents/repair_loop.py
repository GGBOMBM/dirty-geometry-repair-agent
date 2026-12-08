"""Shared retry mechanics for the two domain agents."""

from collections.abc import Callable
from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from tools.geometry import Check, RepairTools
from tools.planning import RepairPlanner
from tools.retrieval import CaseRetriever, Stage


class RepairState(TypedDict):
    original: str
    candidate: str
    checks: list[Check]
    cases: NotRequired[list[str]]


RepairAgent = Callable[[str], RepairState]


def build_repair_loop(
    tools: RepairTools,
    retriever: CaseRetriever,
    planner: RepairPlanner,
    stage: Stage,
    max_attempts: int,
) -> RepairAgent:
    if max_attempts < 0:
        raise ValueError("max_attempts must be nonnegative")

    def validate(state: RepairState):
        check = tools.validate(state["original"], state["candidate"])
        return {"checks": [*state["checks"], check]}

    def next_step(state: RepairState):
        if state["checks"][-1]["accepted"] or len(state["checks"]) > max_attempts:
            return END
        return "retrieve_cases"

    def retrieve_cases(state: RepairState):
        check = state["checks"][-1]
        return {"cases": retriever.retrieve(stage, check)}

    def repair(state: RepairState):
        plan = planner.plan(stage, state["checks"][-1], state["cases"])
        return {"candidate": tools.repair(state["candidate"], plan)}

    graph = StateGraph(RepairState)
    graph.add_node("validate", validate)
    graph.add_node("retrieve_cases", retrieve_cases)
    graph.add_node("repair", repair)
    graph.add_edge(START, "validate")
    graph.add_conditional_edges("validate", next_step, ["retrieve_cases", END])
    graph.add_edge("retrieve_cases", "repair")
    graph.add_edge("repair", "validate")
    compiled = graph.compile()

    def run(artifact: str) -> RepairState:
        return compiled.invoke(
            {"original": artifact, "candidate": artifact, "checks": []},
            config={"recursion_limit": 3 * max_attempts + 5},
        )

    return run
