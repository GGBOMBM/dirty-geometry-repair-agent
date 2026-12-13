"""Retriangulate overlapping horizontal patches with an unambiguous rim."""

import mapbox_earcut
import numpy as np
from shapely.geometry import Polygon

from .mesh import EPS, Mesh, degenerate_mask, edges
from .topology import components


def planar_cap_replacements(mesh: Mesh):
    yield from _horizontal_replacements(mesh, base=True)


def horizontal_patch_replacements(mesh: Mesh):
    yield from _horizontal_replacements(mesh, base=False)


def _horizontal_replacements(mesh: Mesh, *, base: bool):
    if not len(mesh.faces):
        return
    points = mesh.normalized()
    heights = points[mesh.faces, 2]
    low, high = heights.min(axis=1), heights.max(axis=1)
    mask = high <= EPS if base else (low > EPS) & (high - low <= EPS)
    selected = np.flatnonzero(mask).tolist()
    if not selected:
        return
    incidence = edges(mesh.faces)
    links = []
    for incident in incidence.values():
        if len(incident) == 2:
            a, b = incident[0][0], incident[1][0]
            if mask[a] and mask[b] and max(high[a], high[b]) - min(low[a], low[b]) <= EPS:
                links.append((a, b))
    for ids in components(selected, links):
        if high[ids].max() - low[ids].min() > EPS:
            continue
        old = mesh.faces[ids]
        rim = oriented_patch_rim(old, incidence)
        if rim is not None:
            repaired = retriangulate(points, old, rim)
            if repaired is not None:
                yield ids, repaired


def oriented_patch_rim(faces, incidence):
    rim = {}
    for edge, incident in edges(faces).items():
        shared = incidence[edge]
        if len(shared) != 2 or shared[0][1] == shared[1][1]:
            return None
        if len(incident) == 1:
            a, b = edge if incident[0][1] else edge[::-1]
            if a in rim:
                return None
            rim[a] = b
    return rim


def retriangulate(points: np.ndarray, old: np.ndarray, rim: dict[int, int]) -> np.ndarray | None:
    if len(rim) < 3 or set(rim) != set(rim.values()) or len(old) != len(rim) - 2:
        return None
    ring = [min(rim)]
    seen = set(ring)
    following = rim[ring[-1]]
    while following not in seen:
        ring.append(following)
        seen.add(following)
        following = rim[following]
    if following != ring[0] or len(ring) != len(rim):
        return None
    xy = points[ring, :2]
    polygon = Polygon(xy)
    if not polygon.is_valid or polygon.area <= EPS**2:
        return None
    triangles = points[old, :2]
    u, v = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2
    if area <= polygon.area * (1 + 1e-8):
        return None
    indices = mapbox_earcut.triangulate_float64(xy, np.array([len(ring)], dtype=np.uint32))
    new = np.asarray(ring)[indices].reshape(-1, 3)
    if len(new) != len(old) or degenerate_mask(points, new).any():
        return None
    new_edges = edges(new)
    a, b = ring[:2]
    first = new_edges.get(tuple(sorted((a, b))), [])
    if len(first) != 1:
        return None
    if first[0][1] != (a < b):
        new = new[:, ::-1]
        new_edges = edges(new)
    boundary = {edge if incident[0][1] else edge[::-1]
                for edge, incident in new_edges.items() if len(incident) == 1}
    if (boundary != set(rim.items()) or any(len(incident) > 2 or
            (len(incident) == 2 and incident[0][1] == incident[1][1]) for incident in new_edges.values())):
        return None
    return new


def retriangulate_planar_base(mesh: Mesh) -> Mesh:
    faces = mesh.faces.copy()
    for ids, replacement in planar_cap_replacements(mesh):
        faces[ids] = replacement
    return Mesh(mesh.points, faces)


def retriangulate_horizontal_patch(mesh: Mesh) -> Mesh:
    faces = mesh.faces.copy()
    for ids, replacement in horizontal_patch_replacements(mesh):
        faces[ids] = replacement
    return Mesh(mesh.points, faces)
