from typing import Protocol


class ManifoldUnion(Protocol):
    def align_and_union(self, building: str, terrain: str) -> str: ...
