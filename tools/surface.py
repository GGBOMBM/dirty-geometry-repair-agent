from typing import Protocol

from tools.geometry import RepairTools


class SurfaceTools(RepairTools, Protocol):
    """Triangle mesh diagnostics and repair via CGAL, BVH, or OCCT."""
