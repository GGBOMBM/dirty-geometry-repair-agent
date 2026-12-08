"""Source IDs used to audit OSM building coverage."""

from pathlib import Path
from xml.etree.ElementTree import iterparse


def building_source_ids(osm: Path) -> set[str]:
    expected = set()
    events = iterparse(osm, events=("start", "end"))
    _, root = next(events)
    for event, element in events:
        if event != "end" or element.tag not in {"node", "way", "relation", "bounds"}:
            continue
        if element.tag in {"way", "relation"}:
            tags = {tag.get("k"): tag.get("v") for tag in element.findall("tag")}
            if tags.get("building") or tags.get("building:part") not in (None, "", "no"):
                expected.add(f"{element.tag}:{element.attrib['id']}")
        root.remove(element)
    return expected


def base_source_id(source_id: str) -> str:
    return source_id.split("#", 1)[0]
