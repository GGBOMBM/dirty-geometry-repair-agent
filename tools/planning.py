from typing import Protocol

from tools.geometry import Check, Plan
from tools.retrieval import Stage


class RepairPlanner(Protocol):
    def plan(self, stage: Stage, check: Check, cases: list[str]) -> Plan: ...
