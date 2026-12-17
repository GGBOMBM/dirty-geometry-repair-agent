"""Inspect a small indexed patch and verify its perimeter after a trial edit."""

from collections import Counter

import numpy as np

from .fidelity import DEFAULT_TOLERANCE, source_transform
from .mesh import Mesh, edges
from .seams import surface_incidence
from .topology import components

MAX_PATCH_FACES = 48


def face_edges(face):
    a, b, c = map(int, face)
    return [tuple(sorted(edge)) for edge in ((a, b), (b, c), (c, a))]


def neighborhood(mesh: Mesh, pairs, face_ids, edge, rings: int, *, bounded_halo: bool = False,
                 points=None, incidence=None) -> dict:
    points = mesh.normalized() if points is None else points
    incidence = surface_incidence(mesh.faces, points) if incidence is None else incidence
    if edge:
        face_ids = [face for face, _ in incidence.get(tuple(sorted(edge)), ())]
    selected = set(face_ids)
    if not selected or max(selected) >= len(mesh.faces):
        raise ValueError("The requested edge or faces are unavailable on this snapshot")
    if len(selected) > MAX_PATCH_FACES:
        raise ValueError(f"The neighborhood exceeds {MAX_PATCH_FACES} faces; choose a smaller seed or radius")
    actual_rings = 0
    for _ in range(rings):
        expanded = selected | {other for face in selected for key in face_edges(mesh.faces[face])
                               for other, _ in incidence.get(key, ())}
        if len(expanded) > MAX_PATCH_FACES:
            if bounded_halo:
                break
            raise ValueError(f"The neighborhood exceeds {MAX_PATCH_FACES} faces; choose a smaller seed or radius")
        selected = expanded
        actual_rings += 1

    ids = sorted(selected)
    triangles = points[mesh.faces[ids]]
    normals = dict(zip(ids, np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), strict=True))
    keys = sorted({key for face in ids for key in face_edges(mesh.faces[face])})
    protected, junction_edges, links = [], [], []
    for key in keys:
        adjacent = incidence.get(key, [])
        local = [face for face, _ in adjacent if face in selected]
        perimeter = len(local) != len(adjacent)
        sharp = False
        if len(adjacent) == len(local) == 2 and adjacent[0][1] != adjacent[1][1]:
            a, b = local
            links.append((a, b))
            sharp = float(normals[a] @ normals[b]) < float(.5 * np.linalg.norm(normals[a]) * np.linalg.norm(normals[b]))
        if perimeter or sharp:
            protected.append(list(key))
        if len(adjacent) != 2 or perimeter or sharp:
            junction_edges.append({"edge": key, "incidence": len(adjacent), "local_faces": local,
                                   "outside_faces": len(adjacent) - len(local),
                                   "protected": perimeter or sharp})
    return {"face_ids": ids, "faces": mesh.faces[ids].tolist(), "edges": junction_edges,
            "rings": actual_rings,
            "face_groups_across_manifold_edges": components(ids, links), "protected_edges": protected,
            "sampled_intersections": [list(pair) for pair in pairs if selected.intersection(pair)]}


def zone_neighborhood(mesh, zone, rings, *, points=None, incidence=None):
    core = zone["core_face_ids"]
    pairs = [tuple(pair) for pair in zone["representative_pairs"]]
    patch = neighborhood(mesh, pairs, core, [], rings, bounded_halo=True, points=points, incidence=incidence)
    fixed = {vertex for edge in patch["protected_edges"] for vertex in edge}
    exterior = np.ones(len(mesh.faces), dtype=bool)
    exterior[patch["face_ids"]] = False
    fixed.update(np.unique(mesh.faces[exterior]).tolist())
    vertices = {vertex for face in patch["faces"] for vertex in face}
    return {**patch, "zone_id": zone["zone_id"], "core_face_ids": core,
            "pairs_inside_core": zone["pairs_inside_core"], "pairs_leaving_core": zone["pairs_leaving_core"],
            "interior_vertex_candidates": sorted(vertices - fixed)}


def zone_scope_summary(mesh, zones):
    if not zones:
        return []
    points = mesh.normalized()
    incidence = surface_incidence(mesh.faces, points)
    summary = []
    for zone in zones:
        patch = zone_neighborhood(mesh, zone, 2, points=points, incidence=incidence)
        summary.append({**zone, "available_halo_rings": patch["rings"],
                        "bounded_patch_faces": len(patch["face_ids"]),
                        "interior_vertex_count": len(patch["interior_vertex_candidates"])})
    return summary


def verify_patch(before: Mesh, after: Mesh, patch: dict) -> None:
    def oriented(face):
        a, b, c = map(int, face)
        return min((a, b, c), (b, c, a), (c, a, b))

    selected = set(patch["face_ids"])
    outside = Counter(oriented(face) for index, face in enumerate(before.faces) if index not in selected)
    protected = [tuple(edge) for edge in patch["protected_edges"]]
    fixed = sorted({vertex for face in outside for vertex in face} | {vertex for edge in protected for vertex in edge})
    if fixed and (fixed[-1] >= len(after.points) or not np.array_equal(before.points[fixed], after.points[fixed])):
        raise ValueError("Local trial moved or reindexed a protected vertex")
    local_faces = []
    for face in after.faces:
        key = oriented(face)
        if outside[key]:
            outside[key] -= 1
        else:
            local_faces.append(face)
    if any(outside.values()):
        raise ValueError("Local trial changed a face outside the observed neighborhood")
    if protected:
        original, repaired = edges(before.faces), edges(after.faces)
        for edge in protected:
            if sorted(direction for _, direction in original[edge]) != sorted(
                    direction for _, direction in repaired.get(edge, ())):
                raise ValueError(f"Local trial changed incidence at a protected edge {edge}")
    if local_faces:
        patch_vertices = np.unique(before.faces[patch["face_ids"]])
        used = np.unique(local_faces)
        if np.setdiff1d(used[used < len(before.points)], patch_vertices).size:
            raise ValueError("Local trial attached to a vertex outside the observed neighborhood")
        normalize = source_transform(before)
        bounds = normalize(before.points[patch_vertices])
        changed = normalize(after.points[used])
        if np.any(changed < bounds.min(axis=0) - DEFAULT_TOLERANCE) or np.any(
                changed > bounds.max(axis=0) + DEFAULT_TOLERANCE):
            raise ValueError("Local trial created geometry outside the observed neighborhood")
