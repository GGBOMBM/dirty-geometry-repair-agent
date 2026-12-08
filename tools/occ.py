"""Contract for an adapter backed by the C++ OCCT worker."""

from typing import Protocol

from tools.geometry import Check


class OccFallback(Protocol):
    def repair_surface(self, candidate: str, check: Check) -> str | None:
        """Return a new mesh artifact, or None when no OCCT operation applies."""
        ...
