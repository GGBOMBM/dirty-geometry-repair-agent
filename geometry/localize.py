"""Locate repair evidence in snapshot-local face and vertex index space."""

from collections import defaultdict

import numpy as np

from .mesh import Mesh, degenerate_mask
from .seams import find_seam_splits, surface_incidence


def _region(points, mesh, kind, face_ids, **evidence):
    ids = sorted(set(face_ids))
    vertices = np.unique(mesh.faces[ids])
    patch = points[vertices]
    return {
        "kind": kind, "face_count": len(ids), "face_ids": ids[:32],
        "bounds_normalized": [patch.min(axis=0).tolist(), patch.max(axis=0).tolist()],
        **evidence,
    }


def boundary_regions(incidence, points):
    _, vertex_keys = np.unique(points, axis=0, return_inverse=True)
    graph = defaultdict(set)
    coincident = defaultdict(int)
    for (a, b), adjacent in incidence.items():
        if len(adjacent) == 1:
            graph[a].add(b)
            graph[b].add(a)
            coincident[tuple(sorted((vertex_keys[a], vertex_keys[b])))] += 1
    unseen = set(graph)
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        vertices = [start]
        for vertex in vertices:
            for neighbor in sorted(graph[vertex] & unseen):
                unseen.remove(neighbor)
                vertices.append(neighbor)
        border = [(a, b) for a in vertices for b in graph[a] if a < b]
        neighbors = [incidence[edge][0] for edge in border]
        outgoing = defaultdict(int)
        for (a, b), (_, forward) in zip(border, neighbors):
            outgoing[a if forward else b] += 1
        closed = all(len(graph[v]) == 2 for v in vertices)
        directed = closed and all(outgoing[v] == 1 for v in vertices)
        matching_edges = 0
        for a, b in border:
            key = tuple(sorted((vertex_keys[a], vertex_keys[b])))
            matching_edges += coincident[key] > 1
        yield frozenset(vertices), [face for face, _ in neighbors], {
            "edge_count": len(border), "vertex_count": len(vertices), "closed_loop": closed,
            "consistent_winding": directed, "coincident_boundary_edges": matching_edges,
            "edge_vertex_ids": sorted(border)[:32],
        }


def is_small_hole(evidence: dict) -> bool:
    return (evidence["consistent_winding"] and evidence["vertex_count"] in (3, 4)
            and evidence["coincident_boundary_edges"] == 0)


def is_cgal_hole(evidence: dict) -> bool:
    return (evidence["consistent_winding"] and 3 <= evidence["vertex_count"] <= 64
            and evidence["coincident_boundary_edges"] == 0)


def _face_components(incidence):
    neighbors = defaultdict(list)
    for adjacent in incidence.values():
        seed = adjacent[0][0]
        neighbors[seed]
        for face, _ in adjacent[1:]:
            neighbors[seed].append(face)
            neighbors[face].append(seed)
    membership = {}
    count = 0
    for start in neighbors:
        if start in membership:
            continue
        stack = [start]
        membership[start] = count
        for face in stack:
            for neighbor in neighbors[face]:
                if neighbor not in membership:
                    membership[neighbor] = count
                    stack.append(neighbor)
        count += 1
    return membership, count


def localize(mesh: Mesh, intersection_pairs, total_intersections: int) -> dict:
    if not len(mesh.faces):
        return {"regions": [], "total_regions": 0, "fillable_boundary_count": 0,
                "boundary_count": 0, "cgal_fillable_boundary_count": 0,
                "sampled_intersections": 0, "total_intersections": total_intersections,
                "seam_split_count": 0, "face_components": 0, "cross_component_pairs": 0,
                "same_component_pairs": 0}
    points = mesh.normalized()
    degenerate = degenerate_mask(points, mesh.faces)
    incidence = surface_incidence(mesh.faces, points, degenerate=degenerate)
    component, component_count = _face_components(incidence)
    cross = 0
    seams = find_seam_splits(points, incidence)
    seam_starts = defaultdict(int)
    for seam in seams:
        seam_starts[seam.start] += 3
    _, vertex_keys = np.unique(mesh.points, axis=0, return_inverse=True)
    regions, total, fillable, boundary_count, cgal_fillable = [], 0, 0, 0, 0

    def add(kind, face_ids, **evidence):
        nonlocal total
        total += 1
        if len(regions) < 24:
            regions.append(_region(points, mesh, kind, face_ids, region_id=f"R{total}", **evidence))

    for seam in seams:
        add("t_junction_seam", [seam.face, *seam.opposing_faces],
            long_edge=[seam.start, seam.end], split_vertex=seam.split_vertex,
            long_edge_face=seam.face, opposing_faces=seam.opposing_faces,
            normalized_offset=seam.normalized_offset, segment_fraction=seam.segment_fraction)

    for vertices, ids, evidence in boundary_regions(incidence, mesh.points):
        fillable += is_small_hole(evidence)
        cgal_fillable += is_cgal_hole(evidence)
        boundary_count += 1
        add("boundary", ids, t_junction_edge_count=sum(seam_starts[v] for v in vertices), **evidence)

    for kind, match in (
        ("nonmanifold", lambda incident: len(incident) > 2),
        ("winding_conflict", lambda incident: len(incident) == 2 and incident[0][1] == incident[1][1]),
    ):
        for edge, adjacent in incidence.items():
            if match(adjacent):
                add(kind, [face for face, _ in adjacent], edge_vertex_ids=[edge])
    duplicate = defaultdict(list)
    for index, face in enumerate(mesh.faces.tolist()):
        duplicate[tuple(sorted(face))].append(index)
    for ids in duplicate.values():
        if len(ids) > 1:
            add("duplicate_faces", ids)
    for face in np.flatnonzero(degenerate).tolist():
        add("degenerate_face", [face])
    for a, b in intersection_pairs:
        coincident_faces = sorted(vertex_keys[mesh.faces[a]]) == sorted(vertex_keys[mesh.faces[b]])
        different_shell = component[a] != component[b]
        cross += different_shell
        add("intersection", [a, b], exact_coincidence=coincident_faces,
            face_components=[component[a], component[b]], cross_component=different_shell)
    return {
        "regions": regions, "total_regions": total, "fillable_boundary_count": fillable,
        "boundary_count": boundary_count, "cgal_fillable_boundary_count": cgal_fillable,
        "seam_split_count": len(seams),
        "sampled_intersections": len(intersection_pairs), "total_intersections": total_intersections,
        "face_components": component_count, "cross_component_pairs": cross,
        "same_component_pairs": len(intersection_pairs) - cross,
    }
