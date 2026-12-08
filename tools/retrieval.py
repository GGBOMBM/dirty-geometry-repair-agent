from typing import Literal, Protocol

from tools.geometry import Check

Stage = Literal["footprint", "surface"]


class CaseRetriever(Protocol):
    """Retrieve stage-specific repair cases for the planner.

    A production adapter can encode the issue summary with local BGE-M3
    and query Qdrant with a filter on the repair stage.
    """

    def retrieve(self, stage: Stage, check: Check) -> list[str]: ...
