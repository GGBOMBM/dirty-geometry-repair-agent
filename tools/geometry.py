from typing import Protocol, TypedDict


class Check(TypedDict):
    accepted: bool
    issues: list[str]


class Plan(TypedDict):
    tool: str
    parameters: dict


class RepairTools(Protocol):
    def validate(self, original: str, candidate: str) -> Check: ...

    def repair(self, artifact: str, plan: Plan) -> str:
        """Validate the selected tool and parameters before execution."""
        ...
