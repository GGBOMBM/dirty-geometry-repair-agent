from typing import Protocol


class DemSource(Protocol):
    def resolve_dem(self, osm: str) -> str:
        """Get a cached DEM crop or fetch the required CDSE tiles."""
        ...


class TerrainBuilder(Protocol):
    def build_terrain(self, osm: str, dem: str) -> str: ...
