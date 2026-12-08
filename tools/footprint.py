from typing import Protocol

from tools.geometry import RepairTools


class FootprintTools(RepairTools, Protocol):
    """OSM footprint extraction and 2D geometry repair."""

    def extract_footprints(self, osm: str) -> str: ...


class BuildingBuilder(Protocol):
    def build_buildings(self, footprints: str) -> str: ...
